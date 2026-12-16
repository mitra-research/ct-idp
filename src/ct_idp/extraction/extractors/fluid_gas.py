"""
Copyright [2025] Lavsen Dahal

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Fluid and Gas Feature Extractor

Extracts features for pathological fluids and gas:
- Free Air (Pneumoperitoneum) - air outside GI tract
- Ascites - abdominal free fluid
- Pleural Effusion - thoracic free fluid
- Anasarca - subcutaneous edema

CRITICAL: Assumes RAS+ orientation after nibabel's as_closest_canonical():
    data[x, y, z] where:
    - axis 0 (x): Left → Right
    - axis 1 (y): Posterior → Anterior
    - axis 2 (z): Inferior → Superior (LOW z = feet, HIGH z = head)

Diaphragm separation must use Z axis (axis 2), NOT axis 0!
- THORAX = HIGH Z (above diaphragm, toward head)
- ABDOMEN = LOW Z (below diaphragm, toward feet)
"""

import numpy as np
from scipy import ndimage
from typing import Dict, Any, Tuple, List
from .base import BaseFeatureExtractor


# ============================================================================
# AXIS DEFINITIONS FOR RAS+ ORIENTATION
# ============================================================================
AX_LR = 0   # Left-Right axis (x)
AX_PA = 1   # Posterior-Anterior axis (y)
AX_IS = 2   # Inferior-Superior axis (z): diaphragm splits along THIS axis!


class FluidGasExtractor(BaseFeatureExtractor):
    """
    Extract pathological fluid and gas features.

    Features:
    1. Free air (pneumoperitoneum)
    2. Ascites (abdominal free fluid)
    3. Pleural effusion (thoracic free fluid)
    4. Anasarca (subcutaneous edema)

    Requires:
    - Organ segmentation (for identifying solid organs, lungs, GI tract, bones)
    - Body mask (for cavity detection)
    """

    def __init__(self):
        """Initialize FluidGasExtractor with organ label lists."""
        super().__init__()

        # Will be populated from mapping in extract()
        self.solid_organ_ids = []
        self.gas_organ_ids = []
        self.bone_ids = []
        self.lung_ids = []
        self.muscle_ids = []

    def get_required_organs(self) -> List[str]:
        """
        Return required organs.

        Note: This extractor needs many organs but doesn't fail if some are missing.
        Returns empty list to indicate flexible requirements.
        """
        return []

    def extract(
        self,
        image_data: np.ndarray,
        masks: Dict[str, np.ndarray],
        spacing: Tuple[float, float, float],
        mapping: Dict[int, str]
    ) -> Dict[str, Any]:
        """
        Extract fluid and gas features.

        Args:
            image_data: CT image (HU values) in RAS orientation
            masks: Must contain "organ_seg" and "body"
            spacing: Voxel spacing (sx, sy, sz) in mm, matching RAS axes
            mapping: Label ID to organ name mapping

        Returns:
            Dictionary of features
        """
        self.validate_inputs(image_data, masks, spacing, mapping)
        self.mapping = mapping

        seg = self._check_required_mask(masks, "organ_seg")
        body_mask = self._check_required_mask(masks, "body")

        # Build organ ID lists from mapping
        self._build_organ_id_lists(mapping)

        # Handle body mask - support both 0/1 and 0/255 formats
        body_uint = body_mask.astype(np.uint8, copy=False)
        body = (body_uint > 0)

        features = self._get_empty_features()
        voxel_vol_mm3 = float(spacing[0] * spacing[1] * spacing[2])

        # --- 0. TOTAL BODY VOLUME ---
        body_volume_cc = (np.count_nonzero(body) * voxel_vol_mm3) / 1000.0
        features["total_body_volume_cc"] = float(body_volume_cc)

        if body_volume_cc <= 0:
            return features

        # --- 1. CAVITY MASK ---
        # Cavity = body excluding solid organs, bones, and gas-filled organs
        solid_or_bone = np.isin(seg, self.solid_organ_ids + self.bone_ids)
        gas_org = np.isin(seg, self.gas_organ_ids)

        cavity_mask = body & ~(solid_or_bone | gas_org)

        if not np.any(cavity_mask):
            return features

        # --- 2. FREE AIR (Pneumoperitoneum) ---
        # Dilate gas organs to exclude partial volume effects
        gas_dilated = ndimage.binary_dilation(gas_org, iterations=2)
        free_air_search = body & ~(gas_dilated | solid_or_bone)

        # Air threshold: very low HU
        air_thresh = (image_data <= -600.0)
        free_air_voxels = air_thresh & free_air_search

        free_air_volume_cc = (np.count_nonzero(free_air_voxels) * voxel_vol_mm3) / 1000.0
        features["free_air_volume_cc"] = float(free_air_volume_cc)

        # --- 3. FLUID (Ascites / Effusion) ---
        z_diaphragm = self._find_diaphragm_level(seg)

        # Fluid HU range: -10 to 30
        fluid_hu = (image_data > -10.0) & (image_data < 30.0)

        # --- Body-wall shell exclusion ---
        # Erode body mask by ~15mm to exclude skin, subcutaneous fat, and muscle layer
        avg_spacing_mm = float(spacing[0] + spacing[1] + spacing[2]) / 3.0
        wall_iters = max(1, int(round(15.0 / max(avg_spacing_mm, 1e-3))))
        eroded_body = ndimage.binary_erosion(body, iterations=wall_iters)
        body_wall_shell = body & ~eroded_body

        # --- Free-fluid candidate mask for ascites ---
        # Exclude: solid organs, bones, gas organs, labeled muscles, body-wall shell
        muscle_mask = np.isin(seg, self.muscle_ids)
        free_fluid_candidate = (
            eroded_body
            & ~solid_or_bone
            & ~gas_org
            & ~muscle_mask
            & ~body_wall_shell
        )

        if z_diaphragm > 0:
            # ================================================================
            # RAS-CORRECT: Split along Z axis (axis 2), NOT axis 0!
            # THORAX = HIGH Z (above diaphragm, toward head)
            # ABDOMEN = LOW Z (below diaphragm, toward feet)
            # ================================================================

            # Thorax ROI for effusion: use original cavity_mask (effusion sits near lung base)
            thorax_roi = cavity_mask.copy()
            thorax_roi[:, :, :z_diaphragm] = False  # Zero out INFERIOR (low Z)

            # Abdomen ROI for ascites: use tighter free_fluid_candidate mask
            abdomen_candidate = free_fluid_candidate.copy()
            abdomen_candidate[:, :, z_diaphragm:] = False  # Zero out SUPERIOR (high Z)

            effusion_vox = fluid_hu & thorax_roi
            eff_vol = float(np.count_nonzero(effusion_vox) * voxel_vol_mm3 / 1000.0)
            features["pleural_effusion_volume_cc"] = eff_vol

            # --- Connected-component filtering for ascites ---
            ascites_candidates = fluid_hu & abdomen_candidate
            min_component_voxels = max(1, int(5000.0 / voxel_vol_mm3))  # 5cc minimum

            labeled_array, num_components = ndimage.label(ascites_candidates)
            component_sizes = ndimage.sum(
                ascites_candidates, labeled_array, range(1, num_components + 1)
            )

            # Keep only components above minimum size
            ascites_mask = np.zeros_like(ascites_candidates)
            largest_cc_voxels = 0
            for comp_idx, comp_size in enumerate(component_sizes):
                if comp_size >= min_component_voxels:
                    ascites_mask |= (labeled_array == (comp_idx + 1))
                if comp_size > largest_cc_voxels:
                    largest_cc_voxels = comp_size

            asc_vol = float(np.count_nonzero(ascites_mask) * voxel_vol_mm3 / 1000.0)
            largest_cc_vol = float(largest_cc_voxels * voxel_vol_mm3 / 1000.0)

            features["ascites_volume_cc"] = asc_vol
            features["ascites_largest_component_cc"] = largest_cc_vol

            # Global fluid ratio (coarse proxy — uses broader cavity mask)
            total_fluid = eff_vol + asc_vol
            features["global_fluid_ratio"] = float(total_fluid / body_volume_cc)

        # --- 4. ANASARCA (Subcutaneous Edema) ---
        # Create subcutaneous ROI by eroding body mask
        avg_spacing = (spacing[0] + spacing[1] + spacing[2]) / 3.0
        iters = max(1, int(round(10.0 / max(avg_spacing, 1e-3))))

        try:
            eroded_body = ndimage.binary_erosion(body, iterations=iters)
        except Exception:
            return features

        subcut_roi = body & ~eroded_body

        if np.any(subcut_roi):
            # Look for fat in subcutaneous layer
            fat_candidates = (image_data > -150.0) & (image_data < 0.0)
            subcut_fat = subcut_roi & fat_candidates

            if np.count_nonzero(subcut_fat) > 0:
                vals = image_data[subcut_fat]
                mean_hu = float(np.mean(vals))
                features["subcutaneous_fat_mean_hu"] = mean_hu

                # Note: Edema elevates fat HU toward water
                # Normal subcut fat: -100 to -80 HU
                # Edematous fat: closer to 0
                # ML classifier can learn optimal threshold from subcutaneous_fat_mean_hu

        return features

    def _build_organ_id_lists(self, mapping: Dict[int, str]) -> None:
        """
        Build lists of organ IDs from mapping.

        Args:
            mapping: Label ID to organ name mapping
        """
        # Reverse mapping: organ name to ID
        name_to_id = {name: label_id for label_id, name in mapping.items()}

        # Solid organs
        solid_organ_names = [
            "spleen", "kidney_right", "kidney_left", "gallbladder",
            "liver", "stomach", "pancreas", "urinary_bladder",
            "prostate", "heart", "aorta"
        ]
        self.solid_organ_ids = [
            name_to_id[name] for name in solid_organ_names
            if name in name_to_id
        ]

        # Gas-filled organs
        gas_organ_names = [
            "lung_upper_lobe_left", "lung_lower_lobe_left",
            "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right",
            "esophagus", "trachea",
            "small_bowel", "duodenum", "colon"
        ]
        self.gas_organ_ids = [
            name_to_id[name] for name in gas_organ_names
            if name in name_to_id
        ]

        # Lung IDs (for diaphragm detection)
        lung_names = [
            "lung_upper_lobe_left", "lung_lower_lobe_left",
            "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"
        ]
        self.lung_ids = [
            name_to_id[name] for name in lung_names
            if name in name_to_id
        ]

        # Bones - look for common bone organ names
        bone_names = [
            "vertebrae_L5", "vertebrae_L4", "vertebrae_L3", "vertebrae_L2", "vertebrae_L1",
            "vertebrae_T12", "vertebrae_T11", "vertebrae_T10", "vertebrae_T9", "vertebrae_T8",
            "vertebrae_T7", "vertebrae_T6", "vertebrae_T5", "vertebrae_T4", "vertebrae_T3",
            "vertebrae_T2", "vertebrae_T1",
            "vertebrae_C7", "vertebrae_C6", "vertebrae_C5", "vertebrae_C4", "vertebrae_C3",
            "vertebrae_C2", "vertebrae_C1",
            "vertebrae_S1",
            "hip_left", "hip_right",
            "femur_left", "femur_right",
            "rib_left_1", "rib_left_2", "rib_left_3", "rib_left_4", "rib_left_5",
            "rib_left_6", "rib_left_7", "rib_left_8", "rib_left_9", "rib_left_10",
            "rib_left_11", "rib_left_12",
            "rib_right_1", "rib_right_2", "rib_right_3", "rib_right_4", "rib_right_5",
            "rib_right_6", "rib_right_7", "rib_right_8", "rib_right_9", "rib_right_10",
            "rib_right_11", "rib_right_12",
            "humerus_left", "humerus_right",
            "scapula_left", "scapula_right",
            "clavicula_left", "clavicula_right",
            "sternum",
            "costal_cartilages"
        ]
        self.bone_ids = [
            name_to_id[name] for name in bone_names
            if name in name_to_id
        ]

        # Muscles (body-wall tissue — exclude from ascites candidate mask)
        muscle_names = [
            "gluteus_maximus_left", "gluteus_maximus_right",
            "gluteus_medius_left", "gluteus_medius_right",
            "gluteus_minimus_left", "gluteus_minimus_right",
            "autochthon_left", "autochthon_right",
            "iliopsoas_left", "iliopsoas_right",
        ]
        self.muscle_ids = [
            name_to_id[name] for name in muscle_names
            if name in name_to_id
        ]

    def _find_diaphragm_level(self, seg: np.ndarray) -> int:
        """
        Find approximate diaphragm level (Z index) to separate thorax from abdomen.
        Uses liver top or lung bottom as landmark.

        In RAS+:
        - Z axis (axis 2) = Inferior-Superior
        - Diaphragm is at the SUPERIOR (top) of the liver
        - Liver top = MAXIMUM Z value of liver voxels

        Args:
            seg: Organ segmentation

        Returns:
            Z index of diaphragm, or 0 if cannot be determined
        """
        # Get liver ID from mapping
        liver_coords = None
        for label_id, organ_name in self.mapping.items():
            if organ_name == "liver":
                liver_coords = np.where(seg == label_id)
                break

        lung_coords = None
        if len(self.lung_ids) > 0:
            lung_coords = np.where(np.isin(seg, self.lung_ids))

        # Get Z coordinates
        liver_z = liver_coords[AX_IS] if liver_coords is not None and len(liver_coords[AX_IS]) > 0 else np.array([])
        lung_z = lung_coords[AX_IS] if lung_coords is not None and len(lung_coords[AX_IS]) > 0 else np.array([])

        if liver_z.size > 0 and lung_z.size > 0:
            # Diaphragm is at liver TOP (maximum Z = most superior)
            return int(liver_z.max())
        elif lung_z.size > 0:
            # Use lung BOTTOM (minimum Z = most inferior)
            return int(lung_z.min())
        elif liver_z.size > 0:
            # Use liver TOP (maximum Z = most superior)
            return int(liver_z.max())

        return 0

    def _get_empty_features(self) -> Dict[str, float]:
        """Return default feature values."""
        return {
            "total_body_volume_cc": 0.0,
            "free_air_volume_cc": 0.0,
            "ascites_volume_cc": 0.0,
            "ascites_largest_component_cc": 0.0,
            "pleural_effusion_volume_cc": 0.0,
            "global_fluid_ratio": 0.0,
            "subcutaneous_fat_mean_hu": -100.0,
        }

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

Appendix Feature Extractor - RAS AXIS CORRECTED

Extracts appendicitis-related features by localizing the Right Lower Quadrant (RLQ)
using heuristics, since direct appendix segmentation is unreliable.

Localization Strategy (in priority order):
1. Cecum-based: Find right+inferior colon (cecum region)
2. Triangulation: Use bony/muscular landmarks
3. Colon-only: Use rightmost+inferior colon geometry
4. Body geometry: Last resort geometric estimate

Features extracted from RLQ region:
- Fat stranding (elevated fat HU indicates inflammation)
- Free fluid
- Calcifications (appendicolith)
- Bowel wall thickening

RAS Orientation:
- Axis 0 (X): Left → Right (cecum is RIGHT = high X)
- Axis 1 (Y): Posterior → Anterior
- Axis 2 (Z): Inferior → Superior (cecum is INFERIOR = low Z)
"""

import numpy as np
from typing import Dict, Any, Tuple, List, Optional
from scipy import ndimage

from .base import BaseFeatureExtractor


# RAS orientation axis definitions
AX_LR = 0   # Left-Right axis (x): RIGHT = high values
AX_PA = 1   # Posterior-Anterior axis (y)
AX_IS = 2   # Inferior-Superior axis (z): INFERIOR = low values


class AppendixExtractor(BaseFeatureExtractor):
    """
    Extract appendicitis features using RLQ localization heuristics.

    Since appendix segmentation is unreliable, we localize the cecum/RLQ region
    using anatomical landmarks and extract inflammation-related features.
    """

    def __init__(
        self,
        box_size_mm: Tuple[float, float, float] = (70.0, 70.0, 60.0),
        min_colon_volume_cc: float = 50.0,
        max_colon_volume_cc: float = 1000.0,
    ):
        """
        Initialize appendix extractor.

        Args:
            box_size_mm: ROI box size in mm (X, Y, Z)
            min_colon_volume_cc: Minimum colon volume for cecum-based localization
            max_colon_volume_cc: Maximum colon volume (filter out over-segmentation)
        """
        super().__init__()

        self.box_size_mm = np.array(box_size_mm)
        self.min_colon_volume_cc = min_colon_volume_cc
        self.max_colon_volume_cc = max_colon_volume_cc

        # HU thresholds
        self.HU_FAT_MIN = -150
        self.HU_FAT_MAX = -30
        self.HU_STRANDING_THRESH = -70  # Fat > -70 suggests stranding
        self.HU_FLUID_MIN = -10
        self.HU_FLUID_MAX = 25
        self.HU_CALCIFICATION = 130

    def get_required_organs(self) -> List[str]:
        """Return organs used for localization (optional - will try all available)."""
        return [
            # Colon for cecum localization
            "colon",
            "small_bowel",
            # Bony landmarks
            "hip_right", "hip_left", "sacrum",
            "vertebrae_L5", "vertebrae_L4", "vertebrae_L3", "vertebrae_L2", "vertebrae_L1",
            # Muscular/vascular landmarks
            "iliopsoas_right", "iliopsoas_left",
            "iliac_artery_right", "iliac_vena_right",
            # Other organs (used for exclusion)
            "liver", "kidney_right", "kidney_left", "spleen",
        ]

    def extract(
        self,
        image_data: np.ndarray,
        masks: Dict[str, np.ndarray],
        spacing: Tuple[float, float, float],
        mapping: Dict[int, str]
    ) -> Dict[str, Any]:
        """
        Extract appendicitis features.

        Args:
            image_data: CT image (HU values)
            masks: Must contain "organ_seg" and "body"
            spacing: Voxel spacing (sx, sy, sz) in mm
            mapping: Label ID to organ name mapping

        Returns:
            Dictionary of features
        """
        self.validate_inputs(image_data, masks, spacing, mapping)

        seg = self._check_required_mask(masks, "organ_seg")
        body_mask = self._check_required_mask(masks, "body")

        # Ensure body_mask is boolean
        if body_mask.dtype != bool:
            body_mask = body_mask > 0

        features = self._get_empty_features()
        voxel_volume_cc = float(np.prod(spacing)) / 1000.0
        spacing_np = np.array(spacing)

        # STEP 1: LOCALIZATION
        center_xyz, confidence, method = self._localize_rlq(
            seg, spacing_np, voxel_volume_cc, mapping
        )

        features["appendix_loc_confidence"] = float(confidence)
        features["appendix_loc_method"] = method

        # Save ROI center coordinates
        features["center_x_vox"] = float(center_xyz[0])
        features["center_y_vox"] = float(center_xyz[1])
        features["center_z_vox"] = float(center_xyz[2])
        features["center_x_mm"] = float(center_xyz[0] * spacing_np[0])
        features["center_y_mm"] = float(center_xyz[1] * spacing_np[1])
        features["center_z_mm"] = float(center_xyz[2] * spacing_np[2])

        # Save box size for reference
        features["box_size_x_mm"] = float(self.box_size_mm[0])
        features["box_size_y_mm"] = float(self.box_size_mm[1])
        features["box_size_z_mm"] = float(self.box_size_mm[2])

        if confidence == 0.0:
            return features

        # STEP 2: EXTRACT VOI
        half_size = (self.box_size_mm / spacing_np) / 2
        starts = np.floor(center_xyz - half_size).astype(int)
        ends = np.ceil(center_xyz + half_size).astype(int)

        starts = np.maximum(starts, 0)
        ends = np.minimum(ends, np.array(image_data.shape))

        if np.any(ends <= starts):
            return features

        slices = tuple(slice(s, e) for s, e in zip(starts, ends))

        voi_img = image_data[slices]
        voi_mask = seg[slices]
        voi_body = body_mask[slices].astype(bool, copy=False)

        # STEP 3: FEATURE EXTRACTION
        # Fat stranding features
        is_organ = (voi_mask > 0)
        is_fat_candidate = voi_body & ~is_organ
        in_fat_range = (voi_img >= self.HU_FAT_MIN) & (voi_img <= self.HU_FAT_MAX)
        fat_mask = is_fat_candidate & in_fat_range

        if np.count_nonzero(fat_mask) > 10:
            fat_voxels = voi_img[fat_mask]
            features["rlq_fat_mean_hu"] = float(np.mean(fat_voxels))
            features["rlq_fat_std_hu"] = float(np.std(fat_voxels))
            features["rlq_fat_p10_hu"] = float(np.percentile(fat_voxels, 10))
            features["rlq_fat_p90_hu"] = float(np.percentile(fat_voxels, 90))

            # Stranding = fat with elevated HU (> -70)
            stranding_count = np.sum(fat_voxels > self.HU_STRANDING_THRESH)
            features["rlq_stranding_volume_cc"] = float(stranding_count * voxel_volume_cc)
            features["rlq_stranding_fraction"] = float(stranding_count / fat_voxels.size)

        # Compare to subcutaneous fat
        subcut_fat_hu = self._get_subcutaneous_fat_sample(image_data, body_mask, spacing)
        if subcut_fat_hu > -200:
            features["rlq_to_subcut_fat_ratio"] = features["rlq_fat_mean_hu"] - subcut_fat_hu

        # Free fluid features
        in_fluid_range = (voi_img > self.HU_FLUID_MIN) & (voi_img < self.HU_FLUID_MAX)
        fluid_mask = is_fat_candidate & in_fluid_range
        features["rlq_fluid_volume_cc"] = float(np.count_nonzero(fluid_mask) * voxel_volume_cc)

        # Calcification (appendicolith) features
        colon_label = self._get_organ_id("colon", mapping)
        small_bowel_label = self._get_organ_id("small_bowel", mapping)
        bowel_labels = [l for l in [colon_label, small_bowel_label] if l is not None]

        if len(bowel_labels) > 0:
            is_bowel = np.isin(voi_mask, bowel_labels)
            if np.any(is_bowel):
                bowel_dilated = ndimage.binary_dilation(is_bowel, iterations=1)
                stone_mask = bowel_dilated & (voi_img > self.HU_CALCIFICATION)
                if np.count_nonzero(stone_mask) > 0:
                    features["rlq_calcification_volume_cc"] = float(np.count_nonzero(stone_mask) * voxel_volume_cc)
                    features["rlq_calcification_max_hu"] = float(np.max(voi_img[stone_mask]))

                # Bowel wall features
                try:
                    bowel_eroded = ndimage.binary_erosion(is_bowel, iterations=1)
                    bowel_wall = is_bowel & ~bowel_eroded
                    if np.any(bowel_wall):
                        wall_hu = np.clip(voi_img[bowel_wall], -50, 150)
                        features["rlq_bowel_wall_mean_hu"] = float(np.mean(wall_hu))
                        features["rlq_bowel_wall_std_hu"] = float(np.std(wall_hu))
                except Exception:
                    pass

        return features

    def _get_organ_id(self, organ_name: str, mapping: Dict[int, str]) -> Optional[int]:
        """Get organ label ID from mapping."""
        reverse_map = {v: k for k, v in mapping.items()}
        return reverse_map.get(organ_name)

    # ================================================================
    # LOCALIZATION METHODS
    # ================================================================

    def _localize_rlq(
        self,
        mask_data: np.ndarray,
        spacing: np.ndarray,
        voxel_volume_cc: float,
        mapping: Dict[int, str]
    ) -> Tuple[np.ndarray, float, str]:
        """
        Localize the Right Lower Quadrant (cecum/appendix region).

        Priority order:
        1. Cecum-based (if good colon segmentation)
        2. Triangulation (using bony/muscular landmarks)
        3. Colon-only (rightmost+inferior colon)
        4. Body geometry (last resort)
        """
        colon_id = self._get_organ_id("colon", mapping)
        if colon_id is not None:
            colon_coords = np.where(mask_data == colon_id)
            has_colon = len(colon_coords[0]) > 0
            colon_volume_cc = len(colon_coords[0]) * voxel_volume_cc if has_colon else 0
        else:
            has_colon = False
            colon_volume_cc = 0
            colon_coords = None

        z_bounds = self._get_lower_abdomen_bounds(mask_data, mapping)

        # ATTEMPT 1: Cecum-based
        if has_colon and self.min_colon_volume_cc <= colon_volume_cc <= self.max_colon_volume_cc:
            cecum_center, cecum_conf = self._localize_via_cecum(
                mask_data, colon_coords, spacing, voxel_volume_cc, z_bounds
            )
            if cecum_conf >= 0.6:
                return cecum_center, cecum_conf, "cecum"

        # ATTEMPT 2: Triangulation
        tri_center, tri_conf = self._localize_via_triangulation(
            mask_data, spacing, z_bounds, mapping
        )
        if tri_conf >= 0.5:
            return tri_center, tri_conf, "triangulation"

        # ATTEMPT 3: Colon-only
        if has_colon and colon_volume_cc >= self.min_colon_volume_cc:
            colon_center, colon_conf = self._localize_via_colon_only(
                mask_data, colon_coords, spacing, voxel_volume_cc
            )
            if colon_conf >= 0.4:
                return colon_center, colon_conf, "colon_only"

        # ATTEMPT 4: Body geometry
        body_center, body_conf = self._localize_via_body_geometry(mask_data, spacing)
        if body_conf >= 0.3:
            return body_center, body_conf, "body_geometry"

        return np.zeros(3), 0.0, "failed"

    def _localize_via_cecum(
        self,
        mask_data: np.ndarray,
        colon_coords: Tuple[np.ndarray, ...],
        spacing: np.ndarray,
        voxel_volume_cc: float,
        z_bounds: Optional[Tuple[int, int]],
    ) -> Tuple[np.ndarray, float]:
        """Cecum-based localization with robust fragmentation handling."""
        midline_x = mask_data.shape[AX_LR] / 2

        # Filter for RIGHT side first
        colon_x = colon_coords[AX_LR]
        right_side_mask = colon_x > midline_x

        right_count = np.sum(right_side_mask)
        if right_count < 100:
            return np.zeros(3), 0.0

        # Get RIGHT-side colon coordinates
        right_colon_x = colon_coords[AX_LR][right_side_mask]
        right_colon_y = colon_coords[AX_PA][right_side_mask]
        right_colon_z = colon_coords[AX_IS][right_side_mask]

        # Calculate Z bounds from RIGHT colon only
        if z_bounds is not None:
            z_inf, z_sup = z_bounds
        else:
            z_min_right = np.min(right_colon_z)
            z_max_right = np.max(right_colon_z)
            z_range = z_max_right - z_min_right
            z_inf = z_min_right
            z_sup = int(z_min_right + z_range * 0.30)

        # Find INFERIOR portion of RIGHT colon (cecum)
        in_inferior = right_colon_z <= z_sup

        if np.sum(in_inferior) < 50:
            z_threshold = np.percentile(right_colon_z, 30)
            in_inferior = right_colon_z <= z_threshold

        if np.sum(in_inferior) < 20:
            return np.zeros(3), 0.0

        # Get cecum region coordinates
        cecum_x = right_colon_x[in_inferior]
        cecum_y = right_colon_y[in_inferior]
        cecum_z = right_colon_z[in_inferior]
        cecum_count = len(cecum_x)

        # Connected component analysis
        cecum_mask = np.zeros(mask_data.shape, dtype=bool)
        cecum_mask[cecum_x.astype(int), cecum_y.astype(int), cecum_z.astype(int)] = True

        labeled_array, num_components = ndimage.label(cecum_mask)

        if num_components == 0:
            return np.zeros(3), 0.0

        if num_components == 1:
            largest_coords = np.where(cecum_mask)
        else:
            component_sizes = ndimage.sum(
                cecum_mask, labeled_array, range(1, num_components + 1)
            )
            largest_label = np.argmax(component_sizes) + 1
            largest_mask = (labeled_array == largest_label)
            largest_coords = np.where(largest_mask)

        if len(largest_coords[0]) < 10:
            return np.zeros(3), 0.0

        # Compute centroid of largest component
        center_x = np.mean(largest_coords[AX_LR])
        center_y = np.mean(largest_coords[AX_PA])
        center_z = np.mean(largest_coords[AX_IS])

        # Apply POSTERIOR bias for retrocecal appendix
        posterior_shift_mm = 10.0
        posterior_shift_vox = posterior_shift_mm / spacing[AX_PA]
        center_y = center_y - posterior_shift_vox

        # Clamp to valid range
        center_y = max(10, min(center_y, mask_data.shape[AX_PA] - 10))

        # Calculate confidence
        largest_count = len(largest_coords[0])
        fraction_in_largest = largest_count / cecum_count if cecum_count > 0 else 0

        confidence = min(0.9, 0.6 + (largest_count / 2000) * 0.2 + fraction_in_largest * 0.1)

        return np.array([center_x, center_y, center_z]), confidence

    def _localize_via_triangulation(
        self,
        mask_data: np.ndarray,
        spacing: np.ndarray,
        z_bounds: Optional[Tuple[int, int]],
        mapping: Dict[int, str]
    ) -> Tuple[np.ndarray, float]:
        """Triangulation using bony/muscular landmarks."""
        conf = 0.0
        z_inf, z_sup = None, None
        target_x, target_y = None, None

        # Get Z bounds
        if z_bounds is not None:
            z_inf, z_sup = z_bounds
            conf += 0.3
        else:
            # Find inferior landmark
            for label_name in ["hip_right", "hip_left", "sacrum"]:
                label_id = self._get_organ_id(label_name, mapping)
                if label_id is not None:
                    coords = np.where(mask_data == label_id)
                    if len(coords[0]) > 0:
                        z_inf = int(np.min(coords[AX_IS]))
                        conf += 0.15
                        break

            # Find superior landmark
            for label_name in ["vertebrae_L3", "vertebrae_L4", "vertebrae_L5", "vertebrae_L2", "vertebrae_L1"]:
                label_id = self._get_organ_id(label_name, mapping)
                if label_id is not None:
                    coords = np.where(mask_data == label_id)
                    if len(coords[0]) > 0:
                        z_sup = int(np.max(coords[AX_IS]))
                        conf += 0.15
                        break

        # Find right-side landmark
        for label_name in ["iliopsoas_right", "iliac_artery_right", "kidney_right"]:
            label_id = self._get_organ_id(label_name, mapping)
            if label_id is not None:
                coords = np.where(mask_data == label_id)
                if len(coords[0]) > 0:
                    target_x = np.mean(coords[AX_LR])
                    target_y = np.mean(coords[AX_PA])
                    conf += 0.3
                    break

        # Fallback: mirror from left side
        if target_x is None:
            for label_name in ["iliopsoas_left", "kidney_left"]:
                label_id = self._get_organ_id(label_name, mapping)
                if label_id is not None:
                    coords = np.where(mask_data == label_id)
                    if len(coords[0]) > 0:
                        left_x = np.mean(coords[AX_LR])
                        target_y = np.mean(coords[AX_PA])
                        midline = mask_data.shape[AX_LR] / 2
                        target_x = midline + (midline - left_x)
                        conf += 0.2
                        break

        if target_x is None:
            return np.zeros(3), 0.0

        # Calculate target Z
        if z_inf is not None and z_sup is not None:
            target_z = z_inf + (z_sup - z_inf) * 0.30
        elif z_inf is not None:
            target_z = z_inf + (40.0 / spacing[AX_IS])
        elif z_sup is not None:
            target_z = z_sup - (80.0 / spacing[AX_IS])
        else:
            target_z = mask_data.shape[AX_IS] * 0.25
            conf -= 0.1

        # Shift x laterally (more to the right)
        shift_x_vox = 15.0 / spacing[AX_LR]
        target_x = target_x + shift_x_vox

        # Clamp to valid range
        target_x = min(target_x, mask_data.shape[AX_LR] - 10)
        target_z = max(10, min(target_z, mask_data.shape[AX_IS] - 10))

        return np.array([target_x, target_y, target_z]), max(conf, 0.0)

    def _localize_via_colon_only(
        self,
        mask_data: np.ndarray,
        colon_coords: Tuple[np.ndarray, ...],
        spacing: np.ndarray,
        voxel_volume_cc: float,
    ) -> Tuple[np.ndarray, float]:
        """Fallback using only colon geometry with robust fragmentation handling."""
        midline_x = mask_data.shape[AX_LR] / 2
        colon_x = colon_coords[AX_LR]
        colon_z = colon_coords[AX_IS]

        # Right side = high x
        is_right = colon_x > midline_x

        if np.sum(is_right) < 20:
            x_threshold = np.percentile(colon_x, 70)
            is_right = colon_x >= x_threshold

        if np.sum(is_right) < 10:
            return np.zeros(3), 0.0

        # Among right colon, find most inferior
        right_z = colon_z[is_right]
        right_x = colon_x[is_right]
        right_y = colon_coords[AX_PA][is_right]

        # Bottom 30%
        z_threshold = np.percentile(right_z, 30)
        is_inferior = right_z <= z_threshold

        if np.sum(is_inferior) < 5:
            is_inferior = np.ones(len(right_z), dtype=bool)

        # Build mask of right-inferior colon
        right_inf_mask = np.zeros(mask_data.shape, dtype=bool)
        right_inf_mask[
            right_x[is_inferior].astype(int),
            right_y[is_inferior].astype(int),
            right_z[is_inferior].astype(int),
        ] = True

        # Connected component analysis
        labeled_array, num_components = ndimage.label(right_inf_mask)

        if num_components == 0:
            return np.zeros(3), 0.0

        if num_components == 1:
            largest_coords = np.where(right_inf_mask)
        else:
            component_sizes = ndimage.sum(
                right_inf_mask, labeled_array, range(1, num_components + 1)
            )
            largest_label = np.argmax(component_sizes) + 1
            largest_mask = (labeled_array == largest_label)
            largest_coords = np.where(largest_mask)

        if len(largest_coords[0]) < 5:
            return np.zeros(3), 0.0

        cecum_x = np.mean(largest_coords[AX_LR])
        cecum_y = np.mean(largest_coords[AX_PA])
        cecum_z = np.mean(largest_coords[AX_IS])

        # Apply POSTERIOR bias
        posterior_shift_mm = 10.0
        posterior_shift_vox = posterior_shift_mm / spacing[AX_PA]
        cecum_y = cecum_y - posterior_shift_vox

        cecum_y = max(10, min(cecum_y, mask_data.shape[AX_PA] - 10))

        return np.array([cecum_x, cecum_y, cecum_z]), 0.55

    def _localize_via_body_geometry(
        self,
        mask_data: np.ndarray,
        spacing: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """Last resort using overall body geometry."""
        body_coords = np.where(mask_data > 0)

        if len(body_coords[0]) < 1000:
            return np.zeros(3), 0.0

        x_min, x_max = np.min(body_coords[AX_LR]), np.max(body_coords[AX_LR])
        y_min, y_max = np.min(body_coords[AX_PA]), np.max(body_coords[AX_PA])
        z_min, z_max = np.min(body_coords[AX_IS]), np.max(body_coords[AX_IS])

        # RLQ: right (high x, ~70%), center y, inferior (low z, ~25%)
        target_x = x_min + (x_max - x_min) * 0.70
        target_y = (y_min + y_max) / 2
        target_z = z_min + (z_max - z_min) * 0.25

        return np.array([target_x, target_y, target_z]), 0.35

    def _get_lower_abdomen_bounds(
        self,
        mask_data: np.ndarray,
        mapping: Dict[int, str]
    ) -> Optional[Tuple[int, int]]:
        """Get z-bounds for lower abdomen."""
        # Hip/sacrum are INFERIOR
        z_inf = None
        for label_name in ["hip_right", "hip_left", "sacrum"]:
            label_id = self._get_organ_id(label_name, mapping)
            if label_id is not None:
                coords = np.where(mask_data == label_id)
                if len(coords[0]) > 0:
                    z_inf = int(np.max(coords[AX_IS]))
                    break

        if z_inf is None:
            return None

        # Lumbar vertebrae are SUPERIOR
        z_sup = None
        for label_name in ["vertebrae_L3", "vertebrae_L4", "vertebrae_L5"]:
            label_id = self._get_organ_id(label_name, mapping)
            if label_id is not None:
                coords = np.where(mask_data == label_id)
                if len(coords[0]) > 0:
                    z_sup = int(np.max(coords[AX_IS]))
                    break

        if z_sup is None:
            return None

        if z_sup <= z_inf:
            return None

        return (z_inf, z_sup)

    # ================================================================
    # HELPER METHODS
    # ================================================================

    def _get_subcutaneous_fat_sample(
        self,
        img: np.ndarray,
        body_mask: np.ndarray,
        spacing: Tuple[float, float, float]
    ) -> float:
        """Sample subcutaneous fat for normalization."""
        avg_spacing = (spacing[0] + spacing[1] + spacing[2]) / 3
        iters = max(1, int(10.0 / max(avg_spacing, 1e-3)))

        try:
            eroded = ndimage.binary_erosion(body_mask, iterations=iters)
        except Exception:
            return -200.0

        subcut = body_mask & ~eroded

        if not np.any(subcut):
            return -200.0

        fat_vals = img[subcut]
        valid = (fat_vals > -120) & (fat_vals < -80)
        valid_fat = fat_vals[valid]

        if valid_fat.size > 100:
            return float(np.mean(valid_fat))
        return -200.0

    def _get_empty_features(self) -> Dict[str, float]:
        """Return default feature values."""
        return {
            "appendix_loc_confidence": 0.0,
            "appendix_loc_method": "failed",
            "center_x_vox": 0.0,
            "center_y_vox": 0.0,
            "center_z_vox": 0.0,
            "center_x_mm": 0.0,
            "center_y_mm": 0.0,
            "center_z_mm": 0.0,
            "box_size_x_mm": 70.0,
            "box_size_y_mm": 70.0,
            "box_size_z_mm": 60.0,
            "rlq_fat_mean_hu": -100.0,
            "rlq_fat_std_hu": 0.0,
            "rlq_fat_p10_hu": -100.0,
            "rlq_fat_p90_hu": -100.0,
            "rlq_stranding_volume_cc": 0.0,
            "rlq_stranding_fraction": 0.0,
            "rlq_to_subcut_fat_ratio": 0.0,
            "rlq_fluid_volume_cc": 0.0,
            "rlq_calcification_volume_cc": 0.0,
            "rlq_calcification_max_hu": 0.0,
            "rlq_bowel_wall_mean_hu": 40.0,
            "rlq_bowel_wall_std_hu": 0.0,
        }

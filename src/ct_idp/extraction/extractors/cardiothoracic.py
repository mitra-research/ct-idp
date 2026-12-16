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

Cardiothoracic Feature Extractor

Extracts thoracic and cardiac disease-related features:
- Lung pathology (atelectasis, consolidation)
- Mediastinum analysis
- Pleural abnormalities

Ported from LungFeatureExtractor and OrganMorphologyExtractor mediastinum logic.
"""

import numpy as np
from typing import Dict, Any, Tuple, List
from scipy import ndimage

from .base import BaseFeatureExtractor


# RAS orientation axis definitions
AX_LR = 0   # Left-Right axis (x)
AX_PA = 1   # Posterior-Anterior axis (y)
AX_IS = 2   # Inferior-Superior axis (z): craniocaudal


class CardiothoracicExtractor(BaseFeatureExtractor):
    """
    Extract cardiothoracic disease features.

    Requires:
    - Organ segmentation (for lungs, heart, vessels)
    - Body mask (for mediastinum ROI definition)
    """

    def __init__(self):
        super().__init__()

        # Lung lobe names
        self.lung_lobes = [
            "lung_upper_lobe_left",
            "lung_lower_lobe_left",
            "lung_upper_lobe_right",
            "lung_middle_lobe_right",
            "lung_lower_lobe_right",
        ]

        # Dense lung tissue range (atelectasis/consolidation)
        self.atelectasis_hu_min = -200.0
        self.atelectasis_hu_max = 150.0

    def get_required_organs(self) -> List[str]:
        """Return required organs."""
        return self.lung_lobes + ["heart", "aorta", "esophagus", "trachea"]

    def extract(
        self,
        image_data: np.ndarray,
        masks: Dict[str, np.ndarray],
        spacing: Tuple[float, float, float],
        mapping: Dict[int, str]
    ) -> Dict[str, Any]:
        """
        Extract cardiothoracic features.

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

        features = {}

        # Body volume (for normalization)
        body_volume_cc = self._compute_volume_cc(body_mask, spacing)
        features["total_body_volume_cc"] = body_volume_cc

        # Process each lung lobe
        total_lung_vol = 0.0
        total_atelectasis_vol = 0.0

        for lobe_name in self.lung_lobes:
            lobe_mask = self._get_organ_mask(seg, lobe_name, mapping)

            if not np.any(lobe_mask):
                # Lobe not found
                features[f"{lobe_name}_volume_cc"] = 0.0
                features[f"{lobe_name}_volume_frac_body"] = 0.0
                features[f"{lobe_name}_mean_hu"] = 0.0
                features[f"{lobe_name}_atelectasis_volume_cc"] = 0.0
                features[f"{lobe_name}_atelectasis_frac"] = 0.0
                continue

            # Lobe volume
            lobe_vol = self._compute_volume_cc(lobe_mask, spacing)
            total_lung_vol += lobe_vol

            features[f"{lobe_name}_volume_cc"] = lobe_vol

            if body_volume_cc > 0:
                features[f"{lobe_name}_volume_frac_body"] = float(lobe_vol / body_volume_cc)
            else:
                features[f"{lobe_name}_volume_frac_body"] = 0.0

            # Mean HU
            features[f"{lobe_name}_mean_hu"] = self._compute_mean_hu(image_data, lobe_mask)

            # Atelectasis/consolidation (dense lung tissue)
            dense_mask = (
                (image_data >= self.atelectasis_hu_min) &
                (image_data <= self.atelectasis_hu_max) &
                (lobe_mask > 0)
            )
            dense_vol = self._compute_volume_cc(dense_mask, spacing)
            total_atelectasis_vol += dense_vol

            features[f"{lobe_name}_atelectasis_volume_cc"] = dense_vol

            if lobe_vol > 0:
                features[f"{lobe_name}_atelectasis_frac"] = float(dense_vol / lobe_vol)
            else:
                features[f"{lobe_name}_atelectasis_frac"] = 0.0

        # Combined lung features
        features["total_lung_volume_cc"] = total_lung_vol

        if body_volume_cc > 0:
            features["total_lung_volume_frac_body"] = float(total_lung_vol / body_volume_cc)
        else:
            features["total_lung_volume_frac_body"] = 0.0

        features["total_atelectasis_volume_cc"] = total_atelectasis_vol

        if total_lung_vol > 0:
            features["total_atelectasis_frac"] = float(total_atelectasis_vol / total_lung_vol)
        else:
            features["total_atelectasis_frac"] = 0.0

        # Lower lobe (basal) atelectasis burden
        lower_lobe_atelectasis = (
            features.get("lung_lower_lobe_left_atelectasis_volume_cc", 0.0) +
            features.get("lung_lower_lobe_right_atelectasis_volume_cc", 0.0)
        )
        lower_lobe_total = (
            features.get("lung_lower_lobe_left_volume_cc", 0.0) +
            features.get("lung_lower_lobe_right_volume_cc", 0.0)
        )

        if lower_lobe_total > 0:
            features["lower_lobe_atelectasis_burden"] = float(lower_lobe_atelectasis / lower_lobe_total)
        else:
            features["lower_lobe_atelectasis_burden"] = 0.0

        # Mediastinum features
        mediastinum_features = self._extract_mediastinum_features(
            image_data, seg, body_mask, spacing, mapping
        )
        features.update(mediastinum_features)

        return features

    def _extract_mediastinum_features(
        self,
        image: np.ndarray,
        seg: np.ndarray,
        body_mask: np.ndarray,
        spacing: Tuple[float, float, float],
        mapping: Dict[int, str]
    ) -> Dict[str, float]:
        """
        Extract mediastinum soft tissue features.

        Mediastinum is the central chest compartment between lungs.
        """
        features = {
            "mediastinum_soft_tissue_volume_cc": 0.0,
            "mediastinum_soft_tissue_fraction": 0.0,
            "mediastinum_mean_hu": 0.0,
            "mediastinum_std_hu": 0.0,
        }

        # Get combined lung mask
        lung_mask = self._get_multi_organ_mask(seg, self.lung_lobes, mapping)

        if not np.any(lung_mask):
            return features

        # Get lung bounding box
        lung_coords = np.where(lung_mask)

        x_min, x_max = lung_coords[AX_LR].min(), lung_coords[AX_LR].max()
        y_min, y_max = lung_coords[AX_PA].min(), lung_coords[AX_PA].max()
        z_min, z_max = lung_coords[AX_IS].min(), lung_coords[AX_IS].max()

        # Mediastinum is in the center (between lungs)
        # Narrow down Y (AP) to central portion
        y_center = (y_min + y_max) // 2
        y_width = max(20, (y_max - y_min) // 6)
        y_lo = max(0, y_center - y_width)
        y_hi = min(image.shape[AX_PA], y_center + y_width)

        # Major organs to exclude from mediastinum ROI
        major_organ_names = ["heart", "aorta", "esophagus", "trachea"]
        major_organs_mask = self._get_multi_organ_mask(seg, major_organ_names, mapping)

        # Create mediastinum ROI
        mediastinum_roi = (
            (body_mask > 0) &
            ~major_organs_mask &
            ~lung_mask
        )

        # Apply spatial bounds
        mediastinum_roi[: x_min, :, :] = False
        mediastinum_roi[x_max + 1:, :, :] = False
        mediastinum_roi[:, : y_lo, :] = False
        mediastinum_roi[:, y_hi + 1:, :] = False
        mediastinum_roi[:, :, : z_min] = False
        mediastinum_roi[:, :, z_max + 1:] = False

        # Soft tissue range (exclude air, bone, vessels)
        soft_tissue_mask = mediastinum_roi & (image >= -50) & (image <= 150)

        if not np.any(soft_tissue_mask):
            return features

        # Compute features
        soft_tissue_vol = self._compute_volume_cc(soft_tissue_mask, spacing)
        mean_hu = self._compute_mean_hu(image, soft_tissue_mask)
        std_hu = self._compute_std_hu(image, soft_tissue_mask)

        # Fraction relative to total mediastinum ROI
        total_mediastinum_vox = np.count_nonzero(mediastinum_roi)
        if total_mediastinum_vox > 0:
            soft_tissue_frac = np.count_nonzero(soft_tissue_mask) / total_mediastinum_vox
        else:
            soft_tissue_frac = 0.0

        features["mediastinum_soft_tissue_volume_cc"] = soft_tissue_vol
        features["mediastinum_soft_tissue_fraction"] = float(soft_tissue_frac)
        features["mediastinum_mean_hu"] = mean_hu
        features["mediastinum_std_hu"] = std_hu

        return features

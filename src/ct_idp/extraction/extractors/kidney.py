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

Kidney Feature Extractor

Extracts kidney-specific features:
- Fluid fraction (simple cysts, hydronephrosis)
- Low/High HU fractions
- Kidney cyst analysis (if cyst mask provided)
- Cyst burden metrics

Requires separate cyst segmentation mask with left/right kidney cyst labels.
"""

import numpy as np
from typing import Dict, Any, Tuple, List, Optional
from scipy import ndimage
from .base import BaseFeatureExtractor


class KidneyExtractor(BaseFeatureExtractor):
    """
    Extract kidney-specific features including cyst analysis.

    Requires:
    - Organ segmentation (for kidney_left, kidney_right)
    - Optional: Cyst segmentation mask with configurable left/right labels
    """

    def __init__(
        self,
        cyst_left_label: int = 1,
        cyst_right_label: int = 2
    ):
        """
        Initialize kidney extractor.

        Args:
            cyst_left_label: Label ID for left kidney cysts in cyst mask (default: 1)
            cyst_right_label: Label ID for right kidney cysts in cyst mask (default: 2)
        """
        super().__init__()
        self.cyst_left_label = cyst_left_label
        self.cyst_right_label = cyst_right_label

    def get_required_organs(self) -> List[str]:
        """Return required organs."""
        return ["kidney_left", "kidney_right"]

    def extract(
        self,
        image_data: np.ndarray,
        masks: Dict[str, np.ndarray],
        spacing: Tuple[float, float, float],
        mapping: Dict[int, str]
    ) -> Dict[str, Any]:
        """
        Extract kidney-specific features.

        Args:
            image_data: CT image (HU values)
            masks: Must contain "organ_seg", optionally "cyst"
            spacing: Voxel spacing (sx, sy, sz) in mm
            mapping: Label ID to organ name mapping

        Returns:
            Dictionary of features
        """
        self.validate_inputs(image_data, masks, spacing, mapping)

        seg = self._check_required_mask(masks, "organ_seg")
        cyst_mask = masks.get("cyst")
        if cyst_mask is None:
            cyst_mask = masks.get("cysts")

        features = {}

        # Storage for bilateral asymmetry calculations
        kidney_data = {"left": {}, "right": {}}

        # Process both kidneys
        for side in ["left", "right"]:
            kidney_name = f"kidney_{side}"
            kidney_mask = self._get_organ_mask(seg, kidney_name, mapping)

            if not np.any(kidney_mask):
                # Kidney not found - add defaults
                features.update(self._get_kidney_defaults(side))
                kidney_data[side]["present"] = False
                continue

            kidney_data[side]["present"] = True

            # Extract voxel values
            kidney_voxels = image_data[kidney_mask > 0]

            # Fluid fraction (0-20 HU - simple cysts, hydronephrosis)
            fluid_mask = (kidney_voxels >= 0) & (kidney_voxels <= 20)
            fluid_frac = float(np.sum(fluid_mask) / kidney_voxels.size)
            features[f"kidney_{side}_fluid_fraction"] = fluid_frac
            kidney_data[side]["fluid_fraction"] = fluid_frac

            # Low HU fraction (< 20 HU)
            low_hu_mask = kidney_voxels < 20
            low_hu_frac = float(np.sum(low_hu_mask) / kidney_voxels.size)
            features[f"kidney_{side}_low_hu_fraction"] = low_hu_frac

            # High HU fraction (> 100 HU - calcifications, stones)
            high_hu_mask = kidney_voxels > 100
            high_hu_frac = float(np.sum(high_hu_mask) / kidney_voxels.size)
            features[f"kidney_{side}_high_hu_fraction"] = high_hu_frac

            # ============================================================
            # NEW FEATURES FOR HYDRONEPHROSIS DETECTION
            # ============================================================

            # 1. Sphericity (Morphometry)
            # Healthy kidneys are bean-shaped; hydronephrotic kidneys become spherical
            sphericity = self._compute_sphericity(kidney_mask, spacing)
            features[f"kidney_{side}_sphericity"] = sphericity
            kidney_data[side]["sphericity"] = sphericity

            # 2. Low HU Density (Densitometry - Deep Water Tail)
            # More sensitive than fluid_fraction for detecting small fluid collections
            # Count voxels in the "pure water" range (-10 to 20 HU)
            water_mask = (kidney_voxels >= -10) & (kidney_voxels <= 20)
            low_hu_density = float(np.sum(water_mask) / kidney_voxels.size)
            features[f"kidney_{side}_low_hu_density"] = low_hu_density
            kidney_data[side]["low_hu_density"] = low_hu_density

            # Store p5_hu and p10_hu for asymmetry calculations
            # (These are computed in organ_morphology.py, but we need them here)
            p5_hu = float(np.percentile(kidney_voxels, 5))
            p10_hu = float(np.percentile(kidney_voxels, 10))
            kidney_data[side]["p5_hu"] = p5_hu
            kidney_data[side]["p10_hu"] = p10_hu

            # Store volume for asymmetry calculations
            kidney_volume_cc = self._compute_volume_cc(kidney_mask, spacing)
            kidney_data[side]["volume_cc"] = kidney_volume_cc

            # Cyst analysis (if cyst mask provided)
            if cyst_mask is not None:
                cyst_label = self.cyst_left_label if side == "left" else self.cyst_right_label
                side_cyst_mask = (cyst_mask == cyst_label)

                if np.any(side_cyst_mask):
                    cyst_volume_cc = self._compute_volume_cc(side_cyst_mask, spacing)
                    features[f"cyst_{side}_volume_cc"] = cyst_volume_cc

                    # Cyst burden (cyst volume / total kidney+cyst volume)
                    total_volume_cc = kidney_volume_cc + cyst_volume_cc

                    if total_volume_cc > 0:
                        cyst_burden = float(cyst_volume_cc / total_volume_cc)
                    else:
                        cyst_burden = 0.0

                    features[f"kidney_{side}_cyst_burden"] = cyst_burden
                else:
                    # No cysts for this kidney
                    features[f"cyst_{side}_volume_cc"] = 0.0
                    features[f"kidney_{side}_cyst_burden"] = 0.0
            else:
                # No cyst mask provided
                features[f"cyst_{side}_volume_cc"] = 0.0
                features[f"kidney_{side}_cyst_burden"] = 0.0

        # ============================================================
        # BILATERAL ASYMMETRY INDICES
        # Hydronephrosis is often unilateral - asymmetry is a key diagnostic feature
        # ============================================================
        if kidney_data["left"]["present"] and kidney_data["right"]["present"]:
            # Volume asymmetry
            vol_l = kidney_data["left"]["volume_cc"]
            vol_r = kidney_data["right"]["volume_cc"]
            if (vol_l + vol_r) > 0:
                features["kidney_volume_asymmetry"] = float(abs(vol_l - vol_r) / (vol_l + vol_r))
            else:
                features["kidney_volume_asymmetry"] = 0.0

            # Fluid fraction asymmetry
            fluid_l = kidney_data["left"]["fluid_fraction"]
            fluid_r = kidney_data["right"]["fluid_fraction"]
            if (fluid_l + fluid_r) > 0:
                features["kidney_fluid_fraction_asymmetry"] = float(abs(fluid_l - fluid_r) / (fluid_l + fluid_r))
            else:
                features["kidney_fluid_fraction_asymmetry"] = 0.0

            # Low HU density asymmetry
            lhd_l = kidney_data["left"]["low_hu_density"]
            lhd_r = kidney_data["right"]["low_hu_density"]
            if (lhd_l + lhd_r) > 0:
                features["kidney_low_hu_density_asymmetry"] = float(abs(lhd_l - lhd_r) / (lhd_l + lhd_r))
            else:
                features["kidney_low_hu_density_asymmetry"] = 0.0

            # Sphericity asymmetry
            sph_l = kidney_data["left"]["sphericity"]
            sph_r = kidney_data["right"]["sphericity"]
            if (sph_l + sph_r) > 0:
                features["kidney_sphericity_asymmetry"] = float(abs(sph_l - sph_r) / (sph_l + sph_r))
            else:
                features["kidney_sphericity_asymmetry"] = 0.0

            # p10_hu difference (absolute)
            features["kidney_p10_hu_diff"] = float(abs(
                kidney_data["left"]["p10_hu"] - kidney_data["right"]["p10_hu"]
            ))

            # p5_hu difference (absolute)
            features["kidney_p5_hu_diff"] = float(abs(
                kidney_data["left"]["p5_hu"] - kidney_data["right"]["p5_hu"]
            ))
        else:
            # One or both kidneys missing - set asymmetry features to 0
            features["kidney_volume_asymmetry"] = 0.0
            features["kidney_fluid_fraction_asymmetry"] = 0.0
            features["kidney_low_hu_density_asymmetry"] = 0.0
            features["kidney_sphericity_asymmetry"] = 0.0
            features["kidney_p10_hu_diff"] = 0.0
            features["kidney_p5_hu_diff"] = 0.0

        return features

    def _compute_sphericity(self, mask: np.ndarray, spacing: Tuple[float, float, float]) -> float:
        """
        Computes the sphericity of a kidney mask.

        Sphericity = (pi^(1/3) * (6V)^(2/3)) / A
        where V is volume and A is surface area.

        A value of 1.0 indicates a perfect sphere.
        Healthy kidneys are bean-shaped (ellipsoidal, sphericity ~0.6-0.7).
        Hydronephrotic kidneys become more spherical (sphericity ~0.8-1.0) due to pressure.

        Args:
            mask: Binary mask of the kidney
            spacing: Voxel spacing (sx, sy, sz) in mm

        Returns:
            Sphericity index (0.0 to 1.0)
        """
        vol = self._compute_volume_cc(mask, spacing) * 1000.0  # Convert to mm³
        if vol <= 0:
            return 0.0

        # Approximate Surface Area using binary erosion
        # Surface voxels = Mask - Eroded Mask
        eroded = ndimage.binary_erosion(mask)
        surface_mask = mask ^ eroded

        # Account for anisotropic spacing in surface area calculation
        # Approximate using average of XY plane spacing
        surface_area = np.sum(surface_mask) * (spacing[0] * spacing[1])  # mm²

        if surface_area <= 0:
            return 0.0

        # Sphericity formula: (π^(1/3) * (6V)^(2/3)) / A
        sphericity = (np.pi**(1/3) * (6 * vol)**(2/3)) / surface_area
        return float(np.clip(sphericity, 0.0, 1.0))

    def _get_kidney_defaults(self, side: str) -> Dict[str, float]:
        """Get default features for kidney not found."""
        return {
            f"kidney_{side}_fluid_fraction": 0.0,
            f"kidney_{side}_low_hu_fraction": 0.0,
            f"kidney_{side}_high_hu_fraction": 0.0,
            f"kidney_{side}_sphericity": 0.0,
            f"kidney_{side}_low_hu_density": 0.0,
            f"cyst_{side}_volume_cc": 0.0,
            f"kidney_{side}_cyst_burden": 0.0,
        }

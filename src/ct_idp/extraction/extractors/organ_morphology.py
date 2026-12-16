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

Organ Morphology Feature Extractor

Simple, config-driven extractor for basic organ morphological and intensity features.

Extracts for each organ:
- Presence flag
- Volume (cc)
- HU statistics (mean, std, median, percentiles)
- HU histogram
- Bounding box dimensions
- Centroid position
- Maximum diameter
"""

import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path

from .base import BaseFeatureExtractor
from .utils.morphology import compute_bounding_box, compute_centroid
from .utils.intensity import compute_hu_histogram
from scipy import ndimage


# RAS orientation axis definitions
AX_LR = 0   # Left-Right axis (x)
AX_PA = 1   # Posterior-Anterior axis (y)
AX_IS = 2   # Inferior-Superior axis (z): craniocaudal


class OrganMorphologyExtractor(BaseFeatureExtractor):
    """
    Extract basic morphological and intensity features for organs.

    Config-driven: organs to process are defined in JSON config file.

    Features per organ:
    - {organ}_present: 1.0 if found, 0.0 if not
    - {organ}_volume_cc: Volume in cubic centimeters
    - {organ}_mean_hu, std_hu, median_hu: HU statistics
    - {organ}_p5_hu, p95_hu: HU percentiles
    - {organ}_hu_hist_0, ..., hu_hist_N: HU histogram bins
    - {organ}_bbox_x_mm, bbox_y_mm, bbox_z_mm: Bounding box dimensions
    - {organ}_centroid_x_mm, centroid_y_mm, centroid_z_mm: Center of mass
    - {organ}_max_diameter_mm: Maximum diameter
    """

    def __init__(
        self,
        organs_to_process: Optional[List[str]] = None,
        config_path: Optional[str] = None
    ):
        """
        Initialize extractor.

        Args:
            organs_to_process: Optional list of specific organs to process.
                             If None, loads from config file.
            config_path: Path to custom config JSON file.
                        If None, uses default config.
        """
        super().__init__()

        # Load configuration
        if config_path:
            self.config = self._load_custom_config(config_path)
        else:
            self.config = self._load_default_config()

        # User override takes precedence
        if organs_to_process is not None:
            self.organs_to_process = organs_to_process
        else:
            self.organs_to_process = self.config["organs"]

        # Load settings from config
        self.organ_hu_ranges = self.config.get("organ_hu_ranges", {})
        self.hu_bins = self.config.get("hu_bins", [-1000, -500, -50, 0, 50, 100, 200, 500, 1000])
        self.skip_histogram = set(self.config.get("skip_histogram", []))
        self.default_hu_range = [-150, 4000]

        # Lung lobe names for combined lung features
        self.lung_lobes = [
            "lung_upper_lobe_left",
            "lung_lower_lobe_left",
            "lung_upper_lobe_right",
            "lung_middle_lobe_right",
            "lung_lower_lobe_right",
        ]

        # Organs that get entropy calculation
        self.entropy_organs = {"liver", "kidney_right", "kidney_left", "spleen", "pancreas"}

        # Organs that get body ratio calculation (clinically meaningful ratios)
        self.body_ratio_organs = {
            "liver", "spleen", "pancreas",
            "kidney_right", "kidney_left",
            "stomach", "gallbladder",
            "small_bowel", "colon",
            "urinary_bladder", "prostate",
            "heart",
            "esophagus",
            "iliopsoas_left", "iliopsoas_right",
        }

    def _load_default_config(self) -> Dict[str, Any]:
        """Load default configuration from package."""
        import json

        # Navigate to configs directory
        # Path: extractors/organ_morphology.py -> radiopriors/ -> configs/
        configs_dir = Path(__file__).parent.parent / "configs"
        config_file = configs_dir / "organ_morphology_default.json"

        if not config_file.exists():
            raise FileNotFoundError(f"Default config not found: {config_file}")

        with open(config_file, 'r') as f:
            return json.load(f)

    def _load_custom_config(self, config_path: str) -> Dict[str, Any]:
        """Load custom configuration from file."""
        import json

        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Config file not found: {config_file}")

        with open(config_file, 'r') as f:
            return json.load(f)

    def get_required_organs(self) -> List[str]:
        """Return organs that will be processed."""
        return self.organs_to_process

    def extract(
        self,
        image_data: np.ndarray,
        masks: Dict[str, np.ndarray],
        spacing: Tuple[float, float, float],
        mapping: Dict[int, str]
    ) -> Dict[str, Any]:
        """
        Extract basic morphology features for configured organs.

        Args:
            image_data: CT image (HU values), shape (X, Y, Z)
            masks: Dictionary of masks. Must contain "organ_seg" key.
            spacing: Voxel spacing (sx, sy, sz) in mm
            mapping: Label ID to organ name mapping

        Returns:
            Dictionary of features
        """
        # Validate inputs
        self.validate_inputs(image_data, masks, spacing, mapping)

        # Get organ segmentation
        seg = self._check_required_mask(masks, "organ_seg", "OrganMorphologyExtractor")

        features = {}
        voxel_vol_mm3 = float(np.prod(spacing))

        # Precompute mapping name -> label_id once per case (avoid rebuilding per organ)
        name_to_id = {v: k for k, v in mapping.items()}

        # Precompute per-label bounding boxes once per case (single pass over seg)
        # ndimage.find_objects returns a list indexed by (label_id - 1).
        # Entries are None when a label is absent.
        max_label = int(seg.max()) if seg.size > 0 else 0
        label_objects = ndimage.find_objects(seg, max_label=max_label) if max_label > 0 else []

        # Process each organ
        for organ_name in self.organs_to_process:
            label_id = name_to_id.get(organ_name)
            if label_id is None or label_id <= 0:
                # Organ not found - add default values
                features.update(self._get_organ_defaults(organ_name))
                continue

            obj = None
            if 0 < label_id <= len(label_objects):
                obj = label_objects[label_id - 1]

            # No voxels for this label in this case
            if obj is None:
                features.update(self._get_organ_defaults(organ_name))
                continue

            xsl, ysl, zsl = obj
            seg_sub = seg[xsl, ysl, zsl]
            organ_mask_sub = (seg_sub == label_id)
            if not np.any(organ_mask_sub):
                features.update(self._get_organ_defaults(organ_name))
                continue

            # Organ exists! Extract features
            features[f"{organ_name}_present"] = 1.0

            # Volume
            voxel_count = int(np.count_nonzero(organ_mask_sub))
            volume_cc = float(voxel_count * voxel_vol_mm3 / 1000.0)
            features[f"{organ_name}_volume_cc"] = volume_cc

            # Extract voxel values
            image_sub = image_data[xsl, ysl, zsl]
            voxels = image_sub[organ_mask_sub]

            # Get HU range for this organ
            hu_range = self.organ_hu_ranges.get(organ_name, self.default_hu_range)
            voxels_clipped = np.clip(voxels, hu_range[0], hu_range[1])

            # HU Statistics
            features[f"{organ_name}_mean_hu"] = float(np.mean(voxels_clipped))
            features[f"{organ_name}_std_hu"] = float(np.std(voxels_clipped))
            features[f"{organ_name}_median_hu"] = float(np.median(voxels_clipped))

            # HU Percentiles
            features[f"{organ_name}_p5_hu"] = float(np.percentile(voxels_clipped, 5))
            features[f"{organ_name}_p10_hu"] = float(np.percentile(voxels_clipped, 10))
            features[f"{organ_name}_p25_hu"] = float(np.percentile(voxels_clipped, 25))
            features[f"{organ_name}_p75_hu"] = float(np.percentile(voxels_clipped, 75))
            features[f"{organ_name}_p90_hu"] = float(np.percentile(voxels_clipped, 90))
            features[f"{organ_name}_p95_hu"] = float(np.percentile(voxels_clipped, 95))
            features[f"{organ_name}_p99_hu"] = float(np.percentile(voxels_clipped, 99))
            features[f"{organ_name}_max_hu"] = float(np.max(voxels_clipped))

            # HU Histogram (if not skipped)
            if organ_name not in self.skip_histogram:
                # Compute on cropped subvolume to avoid scanning full volume
                hist_features = compute_hu_histogram(image_sub, organ_mask_sub, self.hu_bins)
                # Rename keys to include organ name
                for key, value in hist_features.items():
                    new_key = f"{organ_name}_{key}"
                    features[new_key] = value

            # Bounding box from precomputed slices
            bbox_x_mm = float((xsl.stop - xsl.start) * spacing[AX_LR])
            bbox_y_mm = float((ysl.stop - ysl.start) * spacing[AX_PA])
            bbox_z_mm = float((zsl.stop - zsl.start) * spacing[AX_IS])
            features[f"{organ_name}_bbox_x_mm"] = bbox_x_mm
            features[f"{organ_name}_bbox_y_mm"] = bbox_y_mm
            features[f"{organ_name}_bbox_z_mm"] = bbox_z_mm

            # Centroid
            com = ndimage.center_of_mass(organ_mask_sub)
            # center_of_mass returns coords in subvolume voxel indices; shift to full volume
            features[f"{organ_name}_centroid_x_mm"] = float((xsl.start + com[AX_LR]) * spacing[AX_LR])
            features[f"{organ_name}_centroid_y_mm"] = float((ysl.start + com[AX_PA]) * spacing[AX_PA])
            features[f"{organ_name}_centroid_z_mm"] = float((zsl.start + com[AX_IS]) * spacing[AX_IS])

            # Maximum diameter (reuse bbox instead of recomputing)
            max_diameter_3d = max(bbox_x_mm, bbox_y_mm, bbox_z_mm)
            features[f"{organ_name}_max_diameter_mm"] = float(max_diameter_3d)

            # Border touch detection
            touches_border = bool(
                (xsl.start == 0) or (xsl.stop == seg.shape[AX_LR]) or
                (ysl.start == 0) or (ysl.stop == seg.shape[AX_PA]) or
                (zsl.start == 0) or (zsl.stop == seg.shape[AX_IS])
            )
            features[f"{organ_name}_touches_border"] = touches_border

            # HU Entropy (for select organs)
            if organ_name in self.entropy_organs:
                entropy = self._compute_hu_entropy(voxels_clipped)
                features[f"{organ_name}_hu_entropy"] = entropy

            # Gallbladder-specific: calcification
            if organ_name == "gallbladder":
                calcif_mask = voxels_clipped > 130
                calcif_frac = float(np.sum(calcif_mask) / voxels_clipped.size)
                calcif_vol_cc = float(np.sum(calcif_mask) * np.prod(spacing) / 1000.0)
                features["gallbladder_calcified_fraction"] = calcif_frac
                features["gallbladder_calcified_volume_cc"] = calcif_vol_cc

            # Liver-specific: HU range
            if organ_name == "liver":
                p10 = features[f"{organ_name}_p10_hu"]
                p99 = features[f"{organ_name}_p99_hu"]
                features["liver_hu_range"] = float(p99 - p10)

        # Combined lung features (if any lung lobes processed)
        lung_features = self._extract_combined_lung_features(image_data, seg, spacing, mapping)
        features.update(lung_features)

        # Body volume and body ratios (if body mask available)
        body_mask = masks.get("body")
        if body_mask is not None:
            self._add_body_ratio_features(features, body_mask, spacing)

        # Derived biomarkers
        self._add_derived_features(features)

        return features

    def _get_organ_defaults(self, organ_name: str) -> Dict[str, float]:
        """
        Get default feature values for organ not found in segmentation.

        Args:
            organ_name: Name of the organ

        Returns:
            Dictionary of default features (all zeros)
        """
        defaults = {
            f"{organ_name}_present": 0.0,
            f"{organ_name}_volume_cc": 0.0,
            f"{organ_name}_mean_hu": 0.0,
            f"{organ_name}_std_hu": 0.0,
            f"{organ_name}_median_hu": 0.0,
            f"{organ_name}_p5_hu": 0.0,
            f"{organ_name}_p10_hu": 0.0,
            f"{organ_name}_p25_hu": 0.0,
            f"{organ_name}_p75_hu": 0.0,
            f"{organ_name}_p90_hu": 0.0,
            f"{organ_name}_p95_hu": 0.0,
            f"{organ_name}_p99_hu": 0.0,
            f"{organ_name}_max_hu": 0.0,
            f"{organ_name}_bbox_x_mm": 0.0,
            f"{organ_name}_bbox_y_mm": 0.0,
            f"{organ_name}_bbox_z_mm": 0.0,
            f"{organ_name}_centroid_x_mm": 0.0,
            f"{organ_name}_centroid_y_mm": 0.0,
            f"{organ_name}_centroid_z_mm": 0.0,
            f"{organ_name}_max_diameter_mm": 0.0,
            f"{organ_name}_touches_border": False,
        }

        # Add histogram bins if not skipped
        if organ_name not in self.skip_histogram:
            num_bins = len(self.hu_bins) - 1
            for i in range(num_bins):
                defaults[f"{organ_name}_hu_hist_{i}"] = 0.0

        # Entropy for select organs
        if organ_name in self.entropy_organs:
            defaults[f"{organ_name}_hu_entropy"] = 0.0

        # Gallbladder-specific
        if organ_name == "gallbladder":
            defaults["gallbladder_calcified_fraction"] = 0.0
            defaults["gallbladder_calcified_volume_cc"] = 0.0

        # Liver-specific
        if organ_name == "liver":
            defaults["liver_hu_range"] = 0.0

        # Body ratio for clinically relevant organs
        if organ_name in self.body_ratio_organs:
            defaults[f"{organ_name}_to_body_ratio"] = 0.0

        return defaults

    def _check_border_touch(self, mask: np.ndarray) -> bool:
        """Check if organ touches any border of the volume."""
        if not np.any(mask):
            return False

        # Check all 6 faces of the volume
        touches = bool(
            mask[0, :, :].any() or mask[-1, :, :].any() or  # Left/Right (X-axis)
            mask[:, 0, :].any() or mask[:, -1, :].any() or  # Posterior/Anterior (Y-axis)
            mask[:, :, 0].any() or mask[:, :, -1].any()     # Inferior/Superior (Z-axis)
        )
        return touches

    def _compute_hu_entropy(self, voxels: np.ndarray, n_bins: int = 50) -> float:
        """Compute Shannon entropy of HU distribution."""
        if voxels.size < 10:
            return 0.0

        hist, _ = np.histogram(voxels, bins=n_bins)
        hist = hist.astype(float)
        hist_sum = hist.sum()
        if hist_sum == 0:
            return 0.0

        hist = hist / hist_sum + 1e-10
        entropy = -np.sum(hist * np.log2(hist))

        return float(entropy)

    def _extract_combined_lung_features(
        self,
        image: np.ndarray,
        seg: np.ndarray,
        spacing: Tuple[float, float, float],
        mapping: Dict[int, str]
    ) -> Dict[str, float]:
        """Extract combined lung features across all lobes."""
        features = {
            "lung_total_volume_cc": 0.0,
            "lung_total_soft_tissue_volume_cc": 0.0,
            "lung_total_soft_tissue_fraction": 0.0,
            "lung_total_hu_entropy": 0.0,
        }

        # Get combined lung mask
        lung_mask = self._get_multi_organ_mask(seg, self.lung_lobes, mapping)

        if not np.any(lung_mask):
            return features

        # Total lung volume
        lung_vol_cc = self._compute_volume_cc(lung_mask, spacing)
        features["lung_total_volume_cc"] = lung_vol_cc

        lung_voxels = image[lung_mask > 0]

        # Soft tissue in lungs (HU > -100)
        soft_tissue_mask = lung_voxels > -100
        soft_tissue_vol_cc = float(np.sum(soft_tissue_mask) * np.prod(spacing) / 1000.0)
        soft_tissue_frac = float(np.sum(soft_tissue_mask) / lung_voxels.size)

        features["lung_total_soft_tissue_volume_cc"] = soft_tissue_vol_cc
        features["lung_total_soft_tissue_fraction"] = soft_tissue_frac

        # HU entropy
        entropy = self._compute_hu_entropy(lung_voxels, n_bins=50)
        features["lung_total_hu_entropy"] = entropy

        return features

    def _add_derived_features(self, features: Dict[str, Any]) -> None:
        """Add derived biomarker features."""
        # Liver-Spleen HU difference
        if "liver_mean_hu" in features and "spleen_mean_hu" in features:
            liver_found = features.get("liver_present", 0.0) > 0
            spleen_found = features.get("spleen_present", 0.0) > 0

            if liver_found and spleen_found:
                features["liver_spleen_hu_diff"] = float(
                    features["liver_mean_hu"] - features["spleen_mean_hu"]
                )
            else:
                features["liver_spleen_hu_diff"] = 0.0
        else:
            features["liver_spleen_hu_diff"] = 0.0

        # Pancreas-Liver volume ratio
        if "pancreas_volume_cc" in features and "liver_volume_cc" in features:
            pancreas_found = features.get("pancreas_present", 0.0) > 0
            liver_found = features.get("liver_present", 0.0) > 0

            if pancreas_found and liver_found and features["liver_volume_cc"] > 0:
                features["pancreas_liver_vol_ratio"] = float(
                    features["pancreas_volume_cc"] / features["liver_volume_cc"]
                )
            else:
                features["pancreas_liver_vol_ratio"] = 0.0
        else:
            features["pancreas_liver_vol_ratio"] = 0.0

        # ============================================================
        # Additional Liver-Specific Derived Features
        # ============================================================
        liver_found = features.get("liver_present", 0.0) > 0

        if liver_found:
            # Get base features
            liver_x = features.get("liver_bbox_x_mm", 0.0)
            liver_y = features.get("liver_bbox_y_mm", 0.0)
            liver_z = features.get("liver_bbox_z_mm", 0.0)
            liver_vol = features.get("liver_volume_cc", 0.0)
            liver_mean_hu = features.get("liver_mean_hu", 0.0)
            liver_std_hu = features.get("liver_std_hu", 0.0)
            body_vol = features.get("total_body_volume_cc", 0.0)
            spleen_mean_hu = features.get("spleen_mean_hu", 0.0)

            # 1. Shape & Lumpiness: Occupancy Extent
            # How much of the bounding box is filled by liver tissue
            if liver_x > 0 and liver_y > 0 and liver_z > 0 and liver_vol > 0:
                bbox_vol = liver_x * liver_y * liver_z
                features["liver_occupancy_extent"] = float(liver_vol / bbox_vol)
            else:
                features["liver_occupancy_extent"] = 0.0

            # 2. Shape & Lumpiness: Surface-to-Volume Proxy
            # Approximation of surface area / volume ratio
            if liver_x > 0 and liver_y > 0 and liver_z > 0 and liver_vol > 0:
                surface_proxy = (liver_x * liver_y) + (liver_y * liver_z) + (liver_x * liver_z)
                features["liver_surface_to_volume_proxy"] = float(surface_proxy / liver_vol)
            else:
                features["liver_surface_to_volume_proxy"] = 0.0

            # 3. Allometric Scaling: Volumetric Ratio
            # Liver volume normalized by body size
            if body_vol > 0 and liver_vol > 0:
                features["liver_volumetric_ratio"] = float(liver_vol / body_vol)
            else:
                features["liver_volumetric_ratio"] = 0.0

            # 4. Allometric Scaling: Z-Height Index
            # Liver craniocaudal extent normalized by body size
            if body_vol > 0 and liver_z > 0:
                features["liver_z_height_index"] = float(liver_z / body_vol)
            else:
                features["liver_z_height_index"] = 0.0

            # 5. Tissue Consistency: Density Coefficient of Variation
            # HU variability as a fraction of mean HU
            if abs(liver_mean_hu) > 1e-6 and liver_std_hu > 0:
                features["liver_density_cv"] = float(liver_std_hu / abs(liver_mean_hu))
            else:
                features["liver_density_cv"] = 0.0

            # 6. Tissue Consistency: Fatty Index (alternative to liver_spleen_hu_diff)
            # Same as liver_spleen_hu_diff but with different name for legacy compatibility
            spleen_found = features.get("spleen_present", 0.0) > 0
            if spleen_found and spleen_mean_hu > 0:
                features["liver_fatty_index"] = float(liver_mean_hu - spleen_mean_hu)
            else:
                features["liver_fatty_index"] = 0.0

            # 7. Directional Growth: Elongation Ratio
            # Craniocaudal vs lateral extent
            if liver_x > 0 and liver_z > 0:
                features["liver_elongation_ratio"] = float(liver_z / liver_x)
            else:
                features["liver_elongation_ratio"] = 0.0

            # 8. Interaction Term: Volume × Mean HU
            # Captures combined effect of size and density
            if liver_vol > 0 and liver_mean_hu != 0:
                features["liver_volume_times_mean_hu"] = float(liver_vol * liver_mean_hu)
            else:
                features["liver_volume_times_mean_hu"] = 0.0
        else:
            # Liver not found - set all derived features to 0
            features["liver_occupancy_extent"] = 0.0
            features["liver_surface_to_volume_proxy"] = 0.0
            features["liver_volumetric_ratio"] = 0.0
            features["liver_z_height_index"] = 0.0
            features["liver_density_cv"] = 0.0
            features["liver_fatty_index"] = 0.0
            features["liver_elongation_ratio"] = 0.0
            features["liver_volume_times_mean_hu"] = 0.0

    def _add_body_ratio_features(
        self,
        features: Dict[str, Any],
        body_mask: np.ndarray,
        spacing: Tuple[float, float, float]
    ) -> None:
        """
        Add organ-to-body volume ratio features.

        Args:
            features: Dictionary of features to update in-place
            body_mask: Binary body segmentation mask
            spacing: Voxel spacing (sx, sy, sz) in mm
        """
        # Compute total body volume
        body_vol_cc = self._compute_volume_cc(body_mask, spacing)
        features["total_body_volume_cc"] = body_vol_cc

        if body_vol_cc <= 0:
            # No valid body mask - set all ratios to 0
            for organ_name in self.body_ratio_organs:
                features[f"{organ_name}_to_body_ratio"] = 0.0
            return

        # Compute ratio for each relevant organ
        for organ_name in self.body_ratio_organs:
            vol_key = f"{organ_name}_volume_cc"
            present_key = f"{organ_name}_present"

            if vol_key in features:
                organ_present = features.get(present_key, 0.0) > 0
                if organ_present and features[vol_key] > 0:
                    features[f"{organ_name}_to_body_ratio"] = float(
                        features[vol_key] / body_vol_cc
                    )
                else:
                    features[f"{organ_name}_to_body_ratio"] = 0.0
            else:
                # Organ not in organs_to_process, skip
                pass

        # Combined lung body ratio
        if "lung_total_volume_cc" in features and features["lung_total_volume_cc"] > 0:
            features["lung_total_to_body_ratio"] = float(
                features["lung_total_volume_cc"] / body_vol_cc
            )
        else:
            features["lung_total_to_body_ratio"] = 0.0

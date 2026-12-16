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

Vascular Feature Extractor

Comprehensive vascular analysis for:
- Aorta
- Portal vein + splenic vein
- Inferior vena cava (IVC)

Features support multiple clinical applications:
- Thrombosis detection (HU, heterogeneity, diameter)
- Aneurysm screening (diameter measurements)
- Vascular calcification (aortic calcification)
- Contrast phase assessment (vessel opacification)

Memory optimization: Uses bounding box cropping before EDT/skeletonization
to reduce memory consumption by 10-100x.

CRITICAL: Assumes RAS+ orientation after nibabel's as_closest_canonical():
    data[x, y, z] where:
    - axis 0 (x): Left → Right
    - axis 1 (y): Posterior → Anterior
    - axis 2 (z): Inferior → Superior (LOW z = feet, HIGH z = head)
"""

import numpy as np
from scipy.ndimage import distance_transform_edt
from typing import Dict, Any, Tuple, List
from .base import BaseFeatureExtractor


# ============================================================================
# AXIS DEFINITIONS FOR RAS+ ORIENTATION
# ============================================================================
AX_LR = 0   # Left-Right axis (x)
AX_PA = 1   # Posterior-Anterior axis (y)
AX_IS = 2   # Inferior-Superior axis (z): craniocaudal direction


class VascularExtractor(BaseFeatureExtractor):
    """
    Extract comprehensive vascular features with memory optimization.

    Features include:
    - Volume, length, diameter statistics
    - HU statistics and histograms
    - Segment-wise heterogeneity (for detecting focal pathology like thrombus)
    - Spatial extent (bounding box)
    - Aortic calcification
    - Cross-vessel ratios (for thrombosis/opacification assessment)

    Requires:
    - Organ segmentation (aorta, portal_vein_and_splenic_vein, inferior_vena_cava)
    """

    def __init__(self, fast_mode: bool = False):
        """
        Initialize VascularExtractor.

        Args:
            fast_mode: If True, use slice-wise EDT for diameter estimation (50-100x faster).
                      If False, use full 3D skeletonization (more accurate but slow).
                      Default is False for backward compatibility.
        """
        super().__init__()

        self.fast_mode = fast_mode

        # HU histogram bins for vessel opacification analysis
        self.hu_bins = [-1000, -500, -50, 0, 50, 100, 200, 500, 1000]

        # Vessels to analyze
        self.vessels = [
            "aorta",
            "portal_vein_and_splenic_vein",
            "inferior_vena_cava",
        ]

    def get_required_organs(self) -> List[str]:
        """Return required organs."""
        return self.vessels

    def extract(
        self,
        image_data: np.ndarray,
        masks: Dict[str, np.ndarray],
        spacing: Tuple[float, float, float],
        mapping: Dict[int, str]
    ) -> Dict[str, Any]:
        """
        Extract vascular features with memory optimization.

        Args:
            image_data: CT image (HU values) in RAS orientation
            masks: Must contain "organ_seg"
            spacing: Voxel spacing (sx, sy, sz) in mm, matching RAS axes
            mapping: Label ID to organ name mapping

        Returns:
            Dictionary of vascular features
        """
        self.validate_inputs(image_data, masks, spacing, mapping)

        seg = self._check_required_mask(masks, "organ_seg")

        voxel_vol_ml = float(np.prod(spacing) / 1000.0)

        features = {}
        vessel_data = {}  # Store per-vessel features for cross-vessel analysis

        # Process ONE vessel at a time, cleanup before next
        for vessel_name in self.vessels:
            vessel_mask = self._get_organ_mask(seg, vessel_name, mapping)
            nvoxels = int(np.sum(vessel_mask))

            if nvoxels < 10:
                # Vessel not found or too small - skip
                vessel_data[vessel_name] = {}
                continue

            # Extract features for this vessel (bbox-optimized)
            vessel_features = self._extract_vessel_features(
                image_data,
                vessel_mask,
                nvoxels,
                voxel_vol_ml,
                spacing,
                vessel_name
            )

            vessel_data[vessel_name] = vessel_features

            # Add to flat features with vessel prefix
            for key, val in vessel_features.items():
                features[f"{vessel_name}_{key}"] = val

            # Cleanup before next vessel
            del vessel_mask

        # --- AORTIC CALCIFICATION ---
        aorta_mask = self._get_organ_mask(seg, "aorta", mapping)
        aorta_count = np.sum(aorta_mask)

        if aorta_count > 0:
            # Calcification threshold: HU > 130
            calc_mask = (image_data > 130) & aorta_mask
            calc_count = np.sum(calc_mask)
            features["aorta_calc_volume_ml"] = float(calc_count * voxel_vol_ml)
            features["aorta_calc_fraction"] = float(calc_count / (aorta_count + 1e-8))
            del calc_mask
        else:
            features["aorta_calc_volume_ml"] = 0.0
            features["aorta_calc_fraction"] = 0.0

        del aorta_mask

        # --- CROSS-VESSEL FEATURES ---
        cross_features = self._compute_cross_vessel_features(vessel_data)
        features.update(cross_features)

        return features

    def _extract_vessel_features(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        nvoxels: int,
        voxel_vol_ml: float,
        spacing: Tuple[float, float, float],
        vessel_name: str,
    ) -> Dict[str, float]:
        """
        Extract features for a single vessel with BOUNDING BOX optimization.

        RAS axis handling:
        - coords[0] = X (Left-Right)
        - coords[1] = Y (Posterior-Anterior)
        - coords[2] = Z (Inferior-Superior) - craniocaudal!

        Args:
            image: CT image
            mask: Binary mask of vessel
            nvoxels: Number of voxels in mask
            voxel_vol_ml: Volume per voxel in ml
            spacing: Voxel spacing in mm
            vessel_name: Name of vessel (for specific features)

        Returns:
            Dictionary of vessel features
        """
        features = {}

        # --- 1. VOLUME ---
        features["volume_ml"] = float(nvoxels * voxel_vol_ml)

        # --- 2. HU STATISTICS ---
        voxel_values = image[mask]
        if voxel_values.size > 0:
            features["hu_mean"] = float(np.mean(voxel_values))
            features["hu_std"] = float(np.std(voxel_values))
            features["hu_median"] = float(np.median(voxel_values))
            features["hu_min"] = float(np.min(voxel_values))
            features["hu_max"] = float(np.max(voxel_values))

            # Percentiles
            p10, p25, p75, p90 = np.percentile(voxel_values, [10, 25, 75, 90])
            features["hu_p10"] = float(p10)
            features["hu_p25"] = float(p25)
            features["hu_p75"] = float(p75)
            features["hu_p90"] = float(p90)

            # Coefficient of variation
            if features["hu_mean"] > 0:
                features["hu_cv"] = float(features["hu_std"] / features["hu_mean"])
            else:
                features["hu_cv"] = 0.0

            # HU histogram (for opacification pattern analysis)
            hist, _ = np.histogram(voxel_values, bins=self.hu_bins)
            hist = hist.astype(float)
            if hist.sum() > 0:
                hist = hist / hist.sum()
            for i, val in enumerate(hist):
                features[f"hu_hist_{i}"] = float(val)

        else:
            # No voxels - return defaults
            features.update(self._get_default_hu_features())

        # --- 3. BOUNDING BOX (Spatial Extent) ---
        coords = np.where(mask)
        if coords[0].size > 0:
            # RAS-CORRECT: Use proper axis constants
            xmin, xmax = coords[AX_LR].min(), coords[AX_LR].max()  # Left-Right
            ymin, ymax = coords[AX_PA].min(), coords[AX_PA].max()  # Posterior-Anterior
            zmin, zmax = coords[AX_IS].min(), coords[AX_IS].max()  # Inferior-Superior

            # Feature names use x/y/z for consistency with organ_morphology.py
            # x = LR (left-right), y = AP (anterior-posterior), z = IS (inferior-superior)
            features["bbox_x_mm"] = float((xmax - xmin + 1) * spacing[AX_LR])
            features["bbox_y_mm"] = float((ymax - ymin + 1) * spacing[AX_PA])
            features["bbox_z_mm"] = float((zmax - zmin + 1) * spacing[AX_IS])

            # --- 4. DIAMETER, LENGTH, and HETEROGENEITY ---
            # Crop to bounding box for memory efficiency
            submask = mask[xmin:xmax+1, ymin:ymax+1, zmin:zmax+1]
            subimage = image[xmin:xmax+1, ymin:ymax+1, zmin:zmax+1]

            if self.fast_mode:
                # Fast mode: slice-wise EDT (50-100x faster)
                skeleton_features = self._compute_skeleton_features_fast(
                    subimage,
                    submask,
                    spacing,
                    vessel_name,
                    zmin
                )
            else:
                # Accurate mode: full 3D skeletonization
                skeleton_features = self._compute_skeleton_features(
                    subimage,
                    submask,
                    spacing,
                    vessel_name,
                    zmin  # Offset for global Z coordinate
                )
            features.update(skeleton_features)

            del submask, subimage

        else:
            # No valid coordinates
            features["bbox_x_mm"] = 0.0
            features["bbox_y_mm"] = 0.0
            features["bbox_z_mm"] = 0.0

        del coords, voxel_values
        return features

    def _compute_skeleton_features(
        self,
        subimage: np.ndarray,
        submask: np.ndarray,
        spacing: Tuple[float, float, float],
        vessel_name: str,
        z_offset: int
    ) -> Dict[str, float]:
        """
        Compute skeleton-based features: diameter, length, and heterogeneity.

        Uses cropped (sub)mask for memory efficiency.

        Args:
            subimage: Cropped CT image
            submask: Cropped vessel mask
            spacing: Voxel spacing
            vessel_name: Vessel name
            z_offset: Z offset for global coordinates

        Returns:
            Dictionary with diameter, length, and heterogeneity features
        """
        features = {}

        try:
            from skimage.morphology import skeletonize

            # Skeletonize CROPPED mask (much smaller!)
            skeleton = skeletonize(submask)

            if skeleton.sum() > 0:
                # --- A. VESSEL LENGTH ---
                # Approximate as skeleton voxel count × average spacing
                features["vessel_length_mm"] = float(skeleton.sum() * float(np.mean(spacing)))

                # --- B. DIAMETER (via EDT) ---
                # EDT on CROPPED mask
                # Ensure spacing is tuple and submask is 3D
                if submask.ndim != 3:
                    raise ValueError(f"Expected 3D submask, got {submask.ndim}D with shape {submask.shape}")
                if not isinstance(spacing, tuple):
                    spacing = tuple(spacing)  # Convert to tuple if needed
                if len(spacing) != 3:
                    raise ValueError(f"Expected 3 spacing values, got {len(spacing)}: {spacing}")

                dist_map = distance_transform_edt(submask, sampling=spacing)
                dist_map = dist_map.astype(np.float32, copy=False)  # Save memory

                skeleton_coords = np.where(skeleton)
                diameters = 2.0 * dist_map[skeleton_coords]
                diameters = diameters[diameters > 0]

                if diameters.size > 0:
                    features["vessel_diam_mean"] = float(np.mean(diameters))
                    features["vessel_diam_std"] = float(np.std(diameters))
                    features["vessel_diam_p50"] = float(np.percentile(diameters, 50))
                    features["vessel_diam_p75"] = float(np.percentile(diameters, 75))
                    features["vessel_diam_p90"] = float(np.percentile(diameters, 90))
                    features["vessel_diam_max"] = float(np.max(diameters))

                    # Diameter variation (for detecting focal dilation/stenosis)
                    if features["vessel_diam_mean"] > 0:
                        features["vessel_diam_cv"] = float(
                            features["vessel_diam_std"] / features["vessel_diam_mean"]
                        )
                    else:
                        features["vessel_diam_cv"] = 0.0

                    # Aorta-specific: location of maximum diameter (for aneurysm)
                    if vessel_name == "aorta":
                        max_idx = int(np.argmax(diameters))
                        z_position_vox = skeleton_coords[AX_IS][max_idx] + z_offset
                        features["max_diam_location_z_mm"] = float(z_position_vox * spacing[AX_IS])

                else:
                    features.update(self._get_default_diameter_features(vessel_name))

                # --- C. HETEROGENEITY (segment-wise HU variation) ---
                # Sample HU values along skeleton
                skeleton_hu_values = subimage[skeleton_coords]

                if skeleton_hu_values.size > 10:
                    features["hu_heterogeneity_std"] = float(np.std(skeleton_hu_values))
                    features["hu_heterogeneity_range"] = float(
                        np.max(skeleton_hu_values) - np.min(skeleton_hu_values)
                    )

                    # Coefficient of variation
                    mean_hu = np.mean(skeleton_hu_values)
                    if mean_hu > 0:
                        features["hu_heterogeneity_cv"] = float(
                            features["hu_heterogeneity_std"] / mean_hu
                        )
                    else:
                        features["hu_heterogeneity_cv"] = 0.0

                    # Shannon entropy (detects mixed HU patterns)
                    features["hu_heterogeneity_entropy"] = self._compute_entropy(skeleton_hu_values)

                else:
                    features.update(self._get_default_heterogeneity_features())

                del skeleton_coords, diameters, skeleton_hu_values, dist_map

            else:
                # Skeleton empty
                features["vessel_length_mm"] = 0.0
                features.update(self._get_default_diameter_features(vessel_name))
                features.update(self._get_default_heterogeneity_features())

            del skeleton

        except Exception:
            # Skeletonize failed - return defaults
            features["vessel_length_mm"] = 0.0
            features.update(self._get_default_diameter_features(vessel_name))
            features.update(self._get_default_heterogeneity_features())

        return features

    def _compute_skeleton_features_fast(
        self,
        subimage: np.ndarray,
        submask: np.ndarray,
        spacing: Tuple[float, float, float],
        vessel_name: str,
        z_offset: int
    ) -> Dict[str, float]:
        """
        Fast computation of vessel features using slice-wise 2D EDT.

        Instead of 3D skeletonization (slow), estimates diameter per axial slice
        using 2D distance transform. This is 50-100x faster with minimal accuracy loss.

        Args:
            subimage: Cropped CT image
            submask: Cropped vessel mask
            spacing: Voxel spacing
            vessel_name: Vessel name
            z_offset: Z offset for global coordinates

        Returns:
            Dictionary with diameter, length, and heterogeneity features
        """
        from scipy.ndimage import distance_transform_edt as edt_2d

        features = {}
        diameters = []
        hu_values_centerline = []
        max_diam = 0.0
        max_diam_z = 0

        n_slices = submask.shape[AX_IS]
        n_valid_slices = 0

        # Process each axial slice
        for z in range(n_slices):
            slice_mask = submask[:, :, z]

            if not np.any(slice_mask):
                continue

            n_valid_slices += 1

            # 2D EDT for this slice
            dist_2d = edt_2d(slice_mask, sampling=(spacing[AX_LR], spacing[AX_PA]))

            # Max inscribed circle diameter for this slice
            max_dist = dist_2d.max()
            diam = 2.0 * max_dist
            diameters.append(diam)

            # Track location of maximum diameter (for aorta aneurysm)
            if diam > max_diam:
                max_diam = diam
                max_diam_z = z

            # Sample HU at the point of maximum distance (approximate centerline)
            if max_dist > 0:
                max_loc = np.unravel_index(np.argmax(dist_2d), dist_2d.shape)
                hu_val = subimage[max_loc[0], max_loc[1], z]
                hu_values_centerline.append(hu_val)

        # Compute diameter statistics
        if diameters:
            diameters = np.array(diameters)
            diameters = diameters[diameters > 0]

            if diameters.size > 0:
                features["vessel_diam_mean"] = float(np.mean(diameters))
                features["vessel_diam_std"] = float(np.std(diameters))
                features["vessel_diam_p50"] = float(np.percentile(diameters, 50))
                features["vessel_diam_p75"] = float(np.percentile(diameters, 75))
                features["vessel_diam_p90"] = float(np.percentile(diameters, 90))
                features["vessel_diam_max"] = float(np.max(diameters))

                if features["vessel_diam_mean"] > 0:
                    features["vessel_diam_cv"] = float(
                        features["vessel_diam_std"] / features["vessel_diam_mean"]
                    )
                else:
                    features["vessel_diam_cv"] = 0.0

                # Aorta-specific: location of maximum diameter
                if vessel_name == "aorta":
                    z_position_vox = max_diam_z + z_offset
                    features["max_diam_location_z_mm"] = float(z_position_vox * spacing[AX_IS])
            else:
                features.update(self._get_default_diameter_features(vessel_name))
        else:
            features.update(self._get_default_diameter_features(vessel_name))

        # Approximate vessel length: number of valid slices × slice thickness
        # Apply correction factor ~1.2 to account for vessel tortuosity
        features["vessel_length_mm"] = float(n_valid_slices * spacing[AX_IS] * 1.2)

        # Compute heterogeneity from centerline HU values
        if len(hu_values_centerline) > 10:
            hu_arr = np.array(hu_values_centerline)
            features["hu_heterogeneity_std"] = float(np.std(hu_arr))
            features["hu_heterogeneity_range"] = float(np.max(hu_arr) - np.min(hu_arr))

            mean_hu = np.mean(hu_arr)
            if mean_hu > 0:
                features["hu_heterogeneity_cv"] = float(np.std(hu_arr) / mean_hu)
            else:
                features["hu_heterogeneity_cv"] = 0.0

            features["hu_heterogeneity_entropy"] = self._compute_entropy(hu_arr)
        else:
            features.update(self._get_default_heterogeneity_features())

        return features

    def _compute_entropy(self, values: np.ndarray, n_bins: int = 50) -> float:
        """
        Compute Shannon entropy of value distribution.

        Args:
            values: Array of values
            n_bins: Number of histogram bins

        Returns:
            Shannon entropy
        """
        if values.size < 10:
            return 0.0

        hist, _ = np.histogram(values, bins=n_bins)
        hist = hist.astype(float)
        hist = hist / (hist.sum() + 1e-10)
        # Remove zeros to avoid log(0)
        hist = hist[hist > 0]
        entropy = -np.sum(hist * np.log2(hist))

        return float(entropy)

    def _compute_cross_vessel_features(
        self,
        vessel_data: Dict[str, Dict[str, float]]
    ) -> Dict[str, float]:
        """
        Compute cross-vessel features (ratios, comparisons).

        These features help assess:
        - Contrast phase quality
        - Thrombosis (low opacification ratio)
        - Vascular opacification patterns

        Args:
            vessel_data: Dictionary of per-vessel features

        Returns:
            Dictionary of cross-vessel features
        """
        features = {}

        # Get vessel HU means
        aorta_hu = vessel_data.get("aorta", {}).get("hu_mean", 0.0)
        pv_hu = vessel_data.get("portal_vein_and_splenic_vein", {}).get("hu_mean", 0.0)
        ivc_hu = vessel_data.get("inferior_vena_cava", {}).get("hu_mean", 0.0)

        # --- 1. AORTA ENHANCEMENT ---
        # Enhancement above soft tissue baseline (~50 HU)
        if aorta_hu > 0:
            features["aorta_enhancement"] = float(max(0.0, aorta_hu - 50.0))
        else:
            features["aorta_enhancement"] = 0.0

        # --- 2. VENOUS OPACIFICATION RATIOS ---
        # Low ratio suggests poor opacification or thrombosis
        if aorta_hu > 0:
            if pv_hu > 0:
                features["pv_aorta_hu_ratio"] = float(pv_hu / aorta_hu)
            else:
                features["pv_aorta_hu_ratio"] = 0.0

            if ivc_hu > 0:
                features["ivc_aorta_hu_ratio"] = float(ivc_hu / aorta_hu)
            else:
                features["ivc_aorta_hu_ratio"] = 0.0
        else:
            features["pv_aorta_hu_ratio"] = 0.0
            features["ivc_aorta_hu_ratio"] = 0.0

        # --- 3. VEIN OPACIFICATION GATE ---
        # Sigmoid function of (aorta_hu - pv_hu)
        # High when PV well-opacified relative to aorta
        if aorta_hu > 0 and pv_hu > 0:
            diff = aorta_hu - pv_hu
            features["vein_opac_gate"] = float(1.0 / (1.0 + np.exp(diff / 20.0)))
        else:
            features["vein_opac_gate"] = 0.0

        return features

    def _get_default_hu_features(self) -> Dict[str, float]:
        """Default HU features when no voxels."""
        features = {
            "hu_mean": 0.0,
            "hu_std": 0.0,
            "hu_median": 0.0,
            "hu_min": 0.0,
            "hu_max": 0.0,
            "hu_p10": 0.0,
            "hu_p25": 0.0,
            "hu_p75": 0.0,
            "hu_p90": 0.0,
            "hu_cv": 0.0,
        }
        # Add histogram bins
        for i in range(len(self.hu_bins) - 1):
            features[f"hu_hist_{i}"] = 0.0
        return features

    def _get_default_diameter_features(self, vessel_name: str) -> Dict[str, float]:
        """Default diameter features when skeletonization fails."""
        features = {
            "vessel_diam_mean": 0.0,
            "vessel_diam_std": 0.0,
            "vessel_diam_p50": 0.0,
            "vessel_diam_p75": 0.0,
            "vessel_diam_p90": 0.0,
            "vessel_diam_max": 0.0,
            "vessel_diam_cv": 0.0,
        }
        if vessel_name == "aorta":
            features["max_diam_location_z_mm"] = 0.0
        return features

    def _get_default_heterogeneity_features(self) -> Dict[str, float]:
        """Default heterogeneity features when skeleton is empty."""
        return {
            "hu_heterogeneity_std": 0.0,
            "hu_heterogeneity_cv": 0.0,
            "hu_heterogeneity_range": 0.0,
            "hu_heterogeneity_entropy": 0.0,
        }
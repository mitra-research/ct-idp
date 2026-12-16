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

Hepatobiliary Feature Extractor

Extracts features for liver, gallbladder, pancreas, and biliary system:
- Gallbladder volume and distension
- CBD (common bile duct) diameter and dilation
- Intrahepatic duct dilation
- Liver and pancreas basic features

Full implementation ported from CBDFeatureExtractor.
Includes complete CBD tracing, diameter measurement, and IHD dilation detection.
"""

import numpy as np
from typing import Dict, Any, Tuple, List, Optional
from scipy import ndimage, stats
from skimage.morphology import skeletonize
from skimage.segmentation import watershed

from .base import BaseFeatureExtractor


# RAS orientation axis definitions
AX_LR = 0   # Left-Right axis (x): RIGHT = high values
AX_PA = 1   # Posterior-Anterior axis (y)
AX_IS = 2   # Inferior-Superior axis (z): INFERIOR = low values


class HepatobiliaryExtractor(BaseFeatureExtractor):
    """
    Extract hepatobiliary system features.

    Focuses on:
    - Gallbladder (volume, distension)
    - Common bile duct (diameter, dilation)
    - Liver features
    - Pancreas features
    """

    def __init__(self, fast_mode: bool = False, crop_margin_mm: float = 40.0):
        super().__init__()

        # Performance options:
        # - Cropping: run expensive 3D ops on a tight subvolume around relevant organs
        # - fast_mode: use slice-wise approximations for skeleton/EDT where acceptable
        self.fast_mode = bool(fast_mode)
        self.crop_margin_mm = float(crop_margin_mm)

        # CBD normal limits (mm)
        self.cbd_normal_limit_young = 6.0
        self.cbd_normal_limit_elderly = 8.0

        # Gallbladder distension threshold (cc)
        self.gb_distended_threshold = 70.0

        # Post-cholecystectomy CBD limit (mm)
        self.cbd_post_chole_limit = 10.0

    def get_required_organs(self) -> List[str]:
        """Return required organs."""
        return [
            "liver",
            "gallbladder",
            "pancreas",
            "portal_vein_and_splenic_vein"
        ]

    def extract(
        self,
        image_data: np.ndarray,
        masks: Dict[str, np.ndarray],
        spacing: Tuple[float, float, float],
        mapping: Dict[int, str],
        age: Optional[int] = None,
        post_cholecystectomy: bool = False
    ) -> Dict[str, Any]:
        """
        Extract hepatobiliary features.

        Args:
            image_data: CT image (HU values)
            masks: Must contain "organ_seg"
            spacing: Voxel spacing (sx, sy, sz) in mm
            mapping: Label ID to organ name mapping
            age: Optional patient age (affects CBD diameter threshold)
            post_cholecystectomy: Whether patient had gallbladder removed

        Returns:
            Dictionary of features
        """
        # print(f"DEBUG HepatobiliaryExtractor.extract() START")
        self.validate_inputs(image_data, masks, spacing, mapping)

        seg = self._check_required_mask(masks, "organ_seg")
        # print(f"DEBUG: seg.shape = {seg.shape}, seg.dtype = {seg.dtype}")

        features = self._get_empty_features()

        # -------------------- 1. Gallbladder Specialized Features -------------------- #
        # Note: Basic gallbladder features (volume, HU stats) are computed by OrganMorphologyExtractor
        # Here we only compute specialized biliary-specific features
        gb_mask = self._get_organ_mask(seg, "gallbladder", mapping)
        if np.any(gb_mask):
            # Gallbladder sphericity (Morphometry)
            # Normal GB is "pear-shaped"; spherical GB indicates obstruction/distension
            features["gallbladder_sphericity"] = self._compute_sphericity(gb_mask, spacing)

            # Perigallbladder fat stranding (Topology)
            # Measures inflammation in surrounding fat tissue
            features["perigallbladder_fat_stranding"] = self._compute_fat_stranding(
                image_data, gb_mask, spacing
            )
        else:
            # No GB segmentation → treat as post-chole
            post_cholecystectomy = True

        # -------------------- 2. Basic Organ Masks -------------------- #
        liver_mask = self._get_organ_mask(seg, "liver", mapping)
        pancreas_mask = self._get_organ_mask(seg, "pancreas", mapping)
        pv_mask = self._get_organ_mask(seg, "portal_vein_and_splenic_vein", mapping)

        has_liver = np.any(liver_mask)
        has_pancreas = np.any(pancreas_mask)
        has_pv = np.any(pv_mask)

        # Liver features
        if has_liver:
            features["liver_volume_cc"] = self._compute_volume_cc(liver_mask, spacing)
            features["liver_present"] = 1.0
            features["liver_mean_hu"] = self._compute_mean_hu(image_data, liver_mask)
            features["liver_std_hu"] = self._compute_std_hu(image_data, liver_mask)

            # Liver "Water Fraction" - Macro-Radiomic proxy for IHD dilation (Densitometry)
            # Dilated intrahepatic ducts appear as water-density voxels in liver parenchyma
            # Exclude portal vein to avoid false positives
            liver_roi = liver_mask & ~pv_mask if has_pv else liver_mask
            liver_hu_vals = image_data[liver_roi]
            if liver_hu_vals.size > 0:
                # Count voxels in the "Bile/Water" range (0-25 HU)
                bile_range_voxels = np.sum((liver_hu_vals >= 0) & (liver_hu_vals <= 25))
                features["liver_water_fraction"] = float(bile_range_voxels / liver_hu_vals.size)

                # Advanced Densitometry: HU distribution skewness
                # (Note: liver_p10_hu and other percentiles are computed in OrganMorphology)
                features["liver_hu_skewness"] = float(stats.skew(liver_hu_vals))

        # Pancreas features
        if has_pancreas:
            features["pancreas_volume_cc"] = self._compute_volume_cc(pancreas_mask, spacing)
            features["pancreas_present"] = 1.0
            features["pancreas_mean_hu"] = self._compute_mean_hu(image_data, pancreas_mask)
            features["pancreas_std_hu"] = self._compute_std_hu(image_data, pancreas_mask)

            # Peripancreatic fat stranding (Topology)
            # Measures inflammation in surrounding fat tissue
            features["peripancreatic_fat_stranding"] = self._compute_fat_stranding(
                image_data, pancreas_mask, spacing
            )

        # Portal vein diameter features (for biliary-to-vascular ratio)
        # Note: Portal vein volume is computed by VascularExtractor as portal_vein_and_splenic_vein_volume_ml
        if has_pv:
            # Compute diameter using duct metrics (different from VascularExtractor's vessel diameter)
            pv_diameters, _ = self._measure_duct_metrics(pv_mask, spacing)
            if pv_diameters.size > 0:
                features["portal_vein_diam_mean_mm"] = float(np.mean(pv_diameters))
                features["portal_vein_diam_max_mm"] = float(np.max(pv_diameters))

        # -------------------- 3. CBD Tracing (if organs available) -------------------- #
        if not (has_liver and has_pancreas and has_pv):
            # Cannot attempt CBD tracing
            features["cbd_failure_mode"] = "missing_core_organs"
            return features

        # ROIs for porta hepatis & pancreas head (computed on full masks, then cropped)
        porta_roi_full = self._get_porta_hepatis_roi(liver_mask, spacing)
        pancreas_roi_full = self._get_pancreas_head_roi(pancreas_mask, spacing)

        if porta_roi_full is None or pancreas_roi_full is None:
            features["cbd_failure_mode"] = "roi_none"
            return features

        if not np.any(porta_roi_full) or not np.any(pancreas_roi_full):
            features["cbd_failure_mode"] = "roi_empty"
            return features

        # Crop to hepatobiliary region before expensive ops (EDT, watershed, skeletonize).
        union = liver_mask | pancreas_mask | pv_mask | gb_mask
        xsl, ysl, zsl = self._compute_bounding_box_mm(union, spacing, margin_mm=self.crop_margin_mm)
        if (xsl.stop - xsl.start) == 0 or (ysl.stop - ysl.start) == 0 or (zsl.stop - zsl.start) == 0:
            features["cbd_failure_mode"] = "crop_empty"
            return features

        image_sub = image_data[xsl, ysl, zsl]
        liver_sub = liver_mask[xsl, ysl, zsl]
        pancreas_sub = pancreas_mask[xsl, ysl, zsl]
        pv_sub = pv_mask[xsl, ysl, zsl]
        gb_sub = gb_mask[xsl, ysl, zsl]
        porta_roi = porta_roi_full[xsl, ysl, zsl]
        pancreas_roi = pancreas_roi_full[xsl, ysl, zsl]

        # Biliary corridor & CBD tracing (on cropped subvolume)
        corridor_iters = 3 if self.fast_mode else 5
        biliary_corridor = ndimage.binary_dilation(
            liver_sub | pancreas_sub | pv_sub | gb_sub,
            iterations=corridor_iters,
        )

        pv_excl_iters = 1 if self.fast_mode else 3
        pv_dilated = ndimage.binary_dilation(pv_sub, iterations=pv_excl_iters)

        cbd_mask = self._trace_cbd_path(
            image=image_sub,
            porta_roi=porta_roi,
            pancreas_roi=pancreas_roi,
            exclusion_mask=pv_dilated,
            spacing=spacing,
            corridor=biliary_corridor,
        )

        # Store CBD mask for visualization (back in full-volume coordinates)
        if cbd_mask is None:
            self._cbd_mask = None
        else:
            cbd_full = np.zeros_like(image_data, dtype=bool)
            cbd_full[xsl, ysl, zsl] = cbd_mask
            self._cbd_mask = cbd_full

        # -------------------- 4. CBD Measurements -------------------- #
        if cbd_mask is None or np.count_nonzero(cbd_mask) <= 5:
            features["cbd_failure_mode"] = "no_cbd_mask"
        else:
            diameters, csa = self._measure_duct_metrics(cbd_mask, spacing)

            if diameters.size == 0:
                features["cbd_failure_mode"] = "diameters_empty"
            else:
                # SUCCESS PATH: diameters available
                features["cbd_failure_mode"] = "none"
                features["cbd_diam_mean_mm"] = float(np.mean(diameters))
                features["cbd_diam_max_mm"] = float(np.max(diameters))
                features["cbd_diam_p90_mm"] = float(np.percentile(diameters, 90))
                features["cbd_max_csa_mm2"] = float(np.max(csa))

                # Note: CBD dilation threshold varies by age and post-cholecystectomy status
                # Typical limits: 6mm (young), 8mm (elderly), 10mm (post-chole)
                # ML classifier can learn optimal thresholds from cbd_diam_p90_mm

                # Contrast (HU difference from liver)
                # print(f"DEBUG: About to index - image_data.shape={image_data.shape}, liver_mask.shape={liver_mask.shape}, liver_mask.dtype={liver_mask.dtype}")
                liver_vals = image_sub[liver_sub]
                cbd_vals = image_sub[cbd_mask]
                if liver_vals.size > 0 and cbd_vals.size > 0:
                    liver_hu = float(np.mean(liver_vals))
                    cbd_hu = float(np.mean(cbd_vals))
                    features["cbd_hu_contrast_to_liver"] = float(liver_hu - cbd_hu)

                # Confidence Score: penalize overlap with PV
                cbd_voxels = int(np.count_nonzero(cbd_mask))
                if cbd_voxels > 0:
                    overlap = np.count_nonzero(np.logical_and(cbd_mask, pv_sub)) / float(cbd_voxels)
                    features["cbd_trace_confidence"] = float(max(0.0, 1.0 - overlap))

        # -------------------- 5. Intrahepatic Duct (IHD) -------------------- #
        # Get IHD diameter measurement (raw value for ML classifier)
        ihd_max_diam_mm = self._measure_intrahepatic_dilation(image_sub, liver_sub, pv_sub, spacing)
        features["ihd_max_diam_mm"] = ihd_max_diam_mm
        # Note: IHD dilation typically when diameter > 3mm and > 40% of portal vein diameter
        # ML classifier can learn optimal thresholds

        # -------------------- 6. Morphometric Ratios & Contextual Topology -------------------- #
        # These features use anatomy as a "biological ruler" for robust normalization

        # CBD-to-Liver Volume Ratio: Scale CBD diameter to body size
        cbd_diam_max = features.get("cbd_diam_max_mm", 0.0)
        liver_vol = features.get("liver_volume_cc", 0.0)
        if cbd_diam_max > 0 and liver_vol > 0:
            features["cbd_to_liver_volume_ratio"] = float(cbd_diam_max / liver_vol)

        # CBD-to-Porta Ratio: Scale CBD to its anatomical gateway
        if porta_roi_full is not None and np.any(porta_roi_full):
            porta_width_mm = self._compute_roi_width(porta_roi_full, spacing)
            if cbd_diam_max > 0 and porta_width_mm > 0:
                features["cbd_to_porta_ratio"] = float(cbd_diam_max / porta_width_mm)
            features["porta_hepatis_width_mm"] = porta_width_mm

        # Biliary-to-Vascular Ratio: Use portal vein as stable reference
        pv_diam_mean = features.get("portal_vein_diam_mean_mm", 0.0)
        if cbd_diam_max > 0 and pv_diam_mean > 0:
            features["cbd_to_pv_ratio"] = float(cbd_diam_max / pv_diam_mean)

        # Pancreas-Head-to-Porta Distance: Quantify spatial displacement
        if porta_roi_full is not None and pancreas_roi_full is not None:
            if np.any(porta_roi_full) and np.any(pancreas_roi_full):
                distance_mm = self._compute_roi_centroid_distance(
                    porta_roi_full, pancreas_roi_full, spacing
                )
                features["pancreas_head_to_porta_distance_mm"] = distance_mm

        return features

    # ------------------------------------------------------------------ #
    # CBD tracing (anatomically restricted)
    # ------------------------------------------------------------------ #
    def _compute_bounding_box(self, mask: np.ndarray, margin_voxels: int = 10) -> Tuple[slice, slice, slice]:
        """
        Compute bounding box around a binary mask with margin.

        Args:
            mask: Binary mask
            margin_voxels: Margin to add around bounding box

        Returns:
            Tuple of slices (x_slice, y_slice, z_slice)
        """
        coords = np.where(mask)
        if coords[0].size == 0:
            # Return empty slices
            return slice(0, 0), slice(0, 0), slice(0, 0)

        x_min, x_max = coords[0].min(), coords[0].max()
        y_min, y_max = coords[1].min(), coords[1].max()
        z_min, z_max = coords[2].min(), coords[2].max()

        # Add margin and clip to image bounds
        x_slice = slice(max(0, x_min - margin_voxels), min(mask.shape[0], x_max + margin_voxels + 1))
        y_slice = slice(max(0, y_min - margin_voxels), min(mask.shape[1], y_max + margin_voxels + 1))
        z_slice = slice(max(0, z_min - margin_voxels), min(mask.shape[2], z_max + margin_voxels + 1))

        return x_slice, y_slice, z_slice

    def _compute_bounding_box_mm(
        self,
        mask: np.ndarray,
        spacing: Tuple[float, float, float],
        margin_mm: float = 40.0,
    ) -> Tuple[slice, slice, slice]:
        """Compute bounding box with an isotropic physical margin (mm)."""
        coords = np.where(mask)
        if coords[0].size == 0:
            return slice(0, 0), slice(0, 0), slice(0, 0)

        x_min, x_max = int(coords[AX_LR].min()), int(coords[AX_LR].max())
        y_min, y_max = int(coords[AX_PA].min()), int(coords[AX_PA].max())
        z_min, z_max = int(coords[AX_IS].min()), int(coords[AX_IS].max())

        mx = max(1, int(np.ceil(margin_mm / float(spacing[AX_LR]))))
        my = max(1, int(np.ceil(margin_mm / float(spacing[AX_PA]))))
        mz = max(1, int(np.ceil(margin_mm / float(spacing[AX_IS]))))

        x_slice = slice(max(0, x_min - mx), min(mask.shape[AX_LR], x_max + mx + 1))
        y_slice = slice(max(0, y_min - my), min(mask.shape[AX_PA], y_max + my + 1))
        z_slice = slice(max(0, z_min - mz), min(mask.shape[AX_IS], z_max + mz + 1))
        return x_slice, y_slice, z_slice

    def _skeletonize_stack(self, mask: np.ndarray) -> np.ndarray:
        """
        Slice-wise skeletonization for 3D masks.

        `skimage.morphology.skeletonize` is most reliable/fast in 2D; applying it
        per-slice is typically faster than treating the input as a 3D object.
        """
        skel = np.zeros_like(mask, dtype=bool)
        if mask.ndim != 3:
            return skel
        for z in range(mask.shape[AX_IS]):
            sl = mask[:, :, z]
            if np.any(sl):
                skel[:, :, z] = skeletonize(sl)
        return skel

    def _trace_cbd_path(
        self,
        image: np.ndarray,
        porta_roi: np.ndarray,
        pancreas_roi: np.ndarray,
        exclusion_mask: np.ndarray,
        spacing: Tuple[float, float, float],
        corridor: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """
        Trace CBD path between porta hepatis and pancreas head.

        Loose but anatomically restricted:
          - Only search in a biliary corridor around liver/pancreas/PV/GB.
          - Exclude portal vein.
          - Use skeletonized watershed boundary as proxy for CBD centerline.
        """
        if corridor is None:
            corridor = np.ones_like(image, dtype=bool)

        # 1) HU-based candidate within biliary corridor, excluding PV
        hu_valid = (image > -30.0) & (image < 120.0)
        candidate_mask = corridor & hu_valid & (~exclusion_mask)

        if not np.any(candidate_mask):
            return None

        # 2) Seed markers for watershed: dilate ROIs so they intersect candidate
        porta_seed = ndimage.binary_dilation(porta_roi, iterations=2) & candidate_mask
        pancreas_seed = ndimage.binary_dilation(pancreas_roi, iterations=2) & candidate_mask

        if porta_seed.sum() == 0 or pancreas_seed.sum() == 0:
            return None

        markers = np.zeros_like(image, dtype=np.int32)
        markers[porta_seed] = 1
        markers[pancreas_seed] = 2

        # 3) Watershed segmentation on candidate region
        dist = ndimage.distance_transform_edt(candidate_mask, sampling=spacing)
        ws_labels = watershed(-dist, markers, mask=candidate_mask)

        # 4) Find interface region between porta (1) and pancreas (2) basins
        porta_region = (ws_labels == 1)
        pancreas_region = (ws_labels == 2)

        if not porta_region.any() or not pancreas_region.any():
            return None

        dilated_porta = ndimage.binary_dilation(porta_region, iterations=4)
        dilated_pancreas = ndimage.binary_dilation(pancreas_region, iterations=4)

        connection = dilated_porta & dilated_pancreas & candidate_mask
        if np.count_nonzero(connection) == 0:
            return None

        # 5) skeletonize to get centerline
        skel = self._skeletonize_stack(connection) if self.fast_mode else skeletonize(connection)
        if skel.sum() == 0:
            return None

        # 6) Re-dilate skeleton slightly to get tubular structure, still restricted
        cbd_mask = ndimage.binary_dilation(skel, iterations=2) & candidate_mask
        if cbd_mask.sum() < 5:
            return None

        return cbd_mask

    # ------------------------------------------------------------------ #
    # CBD diameter & IHD checks
    # ------------------------------------------------------------------ #
    def _measure_duct_metrics(
        self,
        mask: np.ndarray,
        spacing: Tuple[float, float, float],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Measure duct diameter along its length using skeletonize + distance transform.
        """
        if self.fast_mode:
            # Slice-wise 2D EDT + skeleton sampling (much faster than full 3D EDT).
            diam_parts: List[np.ndarray] = []
            for z in range(mask.shape[AX_IS]):
                sl = mask[:, :, z]
                if not np.any(sl):
                    continue
                dist2d = ndimage.distance_transform_edt(sl, sampling=spacing[:2])
                sk2d = skeletonize(sl)
                coords = np.where(sk2d)
                if coords[0].size == 0:
                    continue
                diam_parts.append((dist2d[coords] * 2.0).astype(np.float64))
            if not diam_parts:
                return np.array([]), np.array([])
            diameters = np.concatenate(diam_parts, axis=0)
        else:
            dist_map = ndimage.distance_transform_edt(mask, sampling=spacing)

            # Use skeleton for sampling
            skel = skeletonize(mask)
            skel_coords = np.where(skel > 0)
            if len(skel_coords[0]) == 0:
                return np.array([]), np.array([])

            radii = dist_map[skel_coords]
            diameters = radii * 2.0

        # Filter obviously bogus values, but keep it fairly loose
        valid = (diameters > 0.5) & (diameters < 20.0)
        diameters = diameters[valid]

        if diameters.size == 0:
            return np.array([]), np.array([])

        csa = np.pi * (diameters / 2.0) ** 2
        return diameters, csa

    def _measure_intrahepatic_dilation(
        self,
        image: np.ndarray,
        liver_mask: np.ndarray,
        pv_mask: np.ndarray,
        spacing: Tuple[float, float, float],
    ) -> float:
        """
        Measure intrahepatic biliary duct diameter.

        RAS-CORRECT: Use Z axis (axis 2) for superior/inferior.
        Upper liver = HIGH Z values (superior, toward head).

        Returns:
            Maximum IHD diameter in mm (0.0 if not measurable)
        """
        roi = liver_mask.copy()

        # RAS-CORRECT: Get coordinates with proper axis interpretation
        liver_coords = np.where(roi)
        if liver_coords[0].size == 0:
            return 0.0

        # Z coordinates (axis 2 = Inferior-Superior)
        z_coords = liver_coords[AX_IS]
        z_min = z_coords.min()
        z_max = z_coords.max()
        z_mid = (z_min + z_max) // 2

        # RAS-CORRECT: Use upper half of liver (HIGH Z = superior)
        # Zero out inferior portion (low Z)
        roi[:, :, :z_mid] = False

        duct_candidates = (image > -10.0) & (image < 30.0) & roi & (~pv_mask)
        pv_roi = pv_mask & roi

        if not np.any(duct_candidates) or not np.any(pv_roi):
            return 0.0

        if self.fast_mode:
            # Slice-wise EDT is a decent approximation and substantially faster.
            pv_vals_all: List[np.ndarray] = []
            duct_vals_all: List[np.ndarray] = []
            for z in range(roi.shape[AX_IS]):
                pv_sl = pv_roi[:, :, z]
                duct_sl = duct_candidates[:, :, z]
                if np.any(pv_sl):
                    pv_dist2d = ndimage.distance_transform_edt(pv_sl, sampling=spacing[:2])
                    pv_vals_all.append(pv_dist2d[pv_sl])
                if np.any(duct_sl):
                    duct_dist2d = ndimage.distance_transform_edt(duct_sl, sampling=spacing[:2])
                    duct_vals_all.append(duct_dist2d[duct_sl])
            if not pv_vals_all or not duct_vals_all:
                return 0.0
            pv_vals = np.concatenate(pv_vals_all, axis=0)
            duct_vals = np.concatenate(duct_vals_all, axis=0)
        else:
            pv_dist = ndimage.distance_transform_edt(pv_roi, sampling=spacing)
            duct_dist = ndimage.distance_transform_edt(duct_candidates, sampling=spacing)

            pv_vals = pv_dist[pv_roi]
            duct_vals = duct_dist[duct_candidates]
        if pv_vals.size == 0 or duct_vals.size == 0:
            return 0.0

        pv_diam = np.percentile(pv_vals, 95) * 2.0
        duct_diam = np.percentile(duct_vals, 98) * 2.0

        # Return the raw diameter measurement
        return float(duct_diam)

    # ------------------------------------------------------------------ #
    # ROIs for porta hepatis & pancreas head - RAS CORRECTED
    # ------------------------------------------------------------------ #
    def _get_porta_hepatis_roi(
        self,
        liver_mask: np.ndarray,
        spacing: Tuple[float, float, float],
    ) -> Optional[np.ndarray]:
        """
        Get a rough ROI for porta hepatis.

        RAS-CORRECT:
        - Porta hepatis is at the INFERIOR portion of the liver (LOW Z)
        - Centered in X (left-right) and Y (anterior-posterior)

        In RAS:
        - axis 0 = X (Left-Right)
        - axis 1 = Y (Posterior-Anterior)
        - axis 2 = Z (Inferior-Superior) - porta is at LOW Z
        """
        coords = np.where(liver_mask)
        if coords[0].size == 0:
            return None

        # RAS-CORRECT axis interpretation
        x_coords = coords[AX_LR]  # Left-Right
        y_coords = coords[AX_PA]  # Posterior-Anterior
        z_coords = coords[AX_IS]  # Inferior-Superior

        center_x = int(np.mean(x_coords))
        center_y = int(np.mean(y_coords))
        z_min = int(z_coords.min())
        z_max = int(z_coords.max())
        z_range = z_max - z_min

        # 25 mm window in X and Y directions
        roi_size_x_vox = max(1, int(25.0 / spacing[AX_LR]))
        roi_size_y_vox = max(1, int(25.0 / spacing[AX_PA]))

        roi = np.zeros_like(liver_mask, dtype=bool)

        # RAS-CORRECT: Porta hepatis is INFERIOR (low Z)
        # Take lower 10-40% of liver in Z
        z_start = z_min + int(z_range * 0.1)
        z_end = z_min + int(z_range * 0.4)

        x_slice = slice(
            max(0, center_x - roi_size_x_vox),
            min(liver_mask.shape[AX_LR], center_x + roi_size_x_vox),
        )
        y_slice = slice(
            max(0, center_y - roi_size_y_vox),
            min(liver_mask.shape[AX_PA], center_y + roi_size_y_vox),
        )
        z_slice = slice(z_start, z_end)

        # RAS-CORRECT: Apply slices in correct axis order (X, Y, Z)
        roi[x_slice, y_slice, z_slice] = True
        return roi & liver_mask

    def _get_pancreas_head_roi(
        self,
        pancreas_mask: np.ndarray,
        spacing: Tuple[float, float, float],
    ) -> Optional[np.ndarray]:
        """
        Get ROI for pancreas head.

        RAS-CORRECT:
        - Pancreas head is on the RIGHT side (HIGH X in RAS)
        - Use rightmost 25% of pancreas in X direction

        In RAS:
        - axis 0 = X (Left-Right) - pancreas head is at HIGH X (right)
        """
        coords = np.where(pancreas_mask)
        if coords[0].size == 0:
            return None

        # RAS-CORRECT: X coordinates (axis 0 = Left-Right)
        x_coords = coords[AX_LR]

        # Pancreas head is on the RIGHT (high X values)
        # Keep rightmost 25% (i.e., X > 75th percentile)
        x_75 = np.percentile(x_coords, 75)

        roi = np.zeros_like(pancreas_mask, dtype=bool)
        roi[pancreas_mask > 0] = True

        # RAS-CORRECT: Zero out LEFT side (low X), keep RIGHT (high X)
        roi[:int(x_75), :, :] = False

        return roi

    # ------------------------------------------------------------------ #
    # Morphometry & Topology Helpers
    # ------------------------------------------------------------------ #
    def _compute_sphericity(self, mask: np.ndarray, spacing: Tuple[float, float, float]) -> float:
        """
        Computes the sphericity of an organ mask.

        Sphericity = (pi^(1/3) * (6V)^(2/3)) / A
        where V is volume and A is surface area.

        A value of 1.0 indicates a perfect sphere.
        Lower values indicate deviation from spherical shape (e.g., pear-shaped).

        Args:
            mask: Binary mask of the organ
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

    def _compute_fat_stranding(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        spacing: Tuple[float, float, float]
    ) -> float:
        """
        Measures HU of the fat in a 10mm 'halo' around the organ.

        Fat stranding indicates inflammation/pathology. Normal fat is ~-100 HU,
        but stranded fat (edema, inflammation) is in the -50 to 0 HU range.

        Args:
            image: CT image (HU values)
            mask: Binary mask of the organ
            spacing: Voxel spacing (sx, sy, sz) in mm

        Returns:
            Fraction of halo voxels showing stranding (0.0 to 1.0)
        """
        # Dilate mask to create a 10mm 'halo'
        iters = max(1, int(10.0 / np.mean(spacing)))
        dilated = ndimage.binary_dilation(mask, iterations=iters)

        # Halo = dilated region excluding the organ itself
        halo = dilated & ~mask

        halo_vals = image[halo]
        if halo_vals.size == 0:
            return 0.0

        # Look for 'stranding' range (-50 to 0 HU) vs pure fat (~-100 HU)
        stranding_voxels = np.sum((halo_vals > -50) & (halo_vals < 0))
        return float(stranding_voxels / halo_vals.size)

    def _compute_roi_width(self, mask: np.ndarray, spacing: Tuple[float, float, float]) -> float:
        """
        Compute the width (lateral extent) of an ROI in the left-right axis.

        This measures the anatomical "gateway" size (e.g., porta hepatis width).

        Args:
            mask: Binary ROI mask
            spacing: Voxel spacing (sx, sy, sz) in mm

        Returns:
            Width in mm along the left-right axis (0.0 if empty)
        """
        if not np.any(mask):
            return 0.0

        coords = np.where(mask)
        x_coords = coords[AX_LR]  # Left-Right axis

        x_min = x_coords.min()
        x_max = x_coords.max()

        width_mm = float((x_max - x_min + 1) * spacing[AX_LR])
        return width_mm

    def _compute_roi_centroid_distance(
        self,
        mask1: np.ndarray,
        mask2: np.ndarray,
        spacing: Tuple[float, float, float]
    ) -> float:
        """
        Compute Euclidean distance between centroids of two ROIs.

        Args:
            mask1: First binary ROI mask
            mask2: Second binary ROI mask
            spacing: Voxel spacing (sx, sy, sz) in mm

        Returns:
            Distance in mm (0.0 if either mask is empty)
        """
        if not np.any(mask1) or not np.any(mask2):
            return 0.0

        # Compute centroids in voxel coordinates
        com1 = ndimage.center_of_mass(mask1)
        com2 = ndimage.center_of_mass(mask2)

        # Convert to physical coordinates (mm)
        com1_mm = np.array([com1[i] * spacing[i] for i in range(3)])
        com2_mm = np.array([com2[i] * spacing[i] for i in range(3)])

        # Euclidean distance
        distance_mm = float(np.linalg.norm(com1_mm - com2_mm))
        return distance_mm

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _get_diameter_limit(
        self,
        age: Optional[int],
        post_chole: bool,
    ) -> float:
        """Get normal CBD diameter upper limit."""
        if post_chole:
            return self.cbd_post_chole_limit
        if age is None:
            return 7.0
        return self.cbd_normal_limit_elderly if age > 60 else self.cbd_normal_limit_young

    def _get_empty_features(self) -> Dict[str, Any]:
        """Return default feature values."""
        return {
            "cbd_diam_mean_mm": 0.0,
            "cbd_diam_max_mm": 0.0,
            "cbd_diam_p90_mm": 0.0,
            "cbd_max_csa_mm2": 0.0,
            "cbd_trace_confidence": 0.0,
            "cbd_hu_contrast_to_liver": 0.0,
            "ihd_max_diam_mm": 0.0,
            "gallbladder_sphericity": 0.0,
            "perigallbladder_fat_stranding": 0.0,
            "cbd_failure_mode": "none",
            "liver_volume_cc": 0.0,
            "liver_present": 0.0,
            "liver_mean_hu": 0.0,
            "liver_std_hu": 0.0,
            "liver_water_fraction": 0.0,
            "liver_hu_skewness": 0.0,
            "pancreas_volume_cc": 0.0,
            "pancreas_present": 0.0,
            "pancreas_mean_hu": 0.0,
            "pancreas_std_hu": 0.0,
            "peripancreatic_fat_stranding": 0.0,
            "portal_vein_diam_mean_mm": 0.0,
            "portal_vein_diam_max_mm": 0.0,
            "cbd_to_liver_volume_ratio": 0.0,
            "cbd_to_porta_ratio": 0.0,
            "porta_hepatis_width_mm": 0.0,
            "cbd_to_pv_ratio": 0.0,
            "pancreas_head_to_porta_distance_mm": 0.0,
        }

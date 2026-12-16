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

Bowel Feature Extractor

Extracts features for gastrointestinal pathologies:
- Small Bowel Obstruction (SBO) - diameter measurements and ratios
- Hiatal Hernia - stomach herniation above liver dome
- Colitis/Diverticulitis - pericolonic fat stranding
- Bowel wall features - HU statistics for detecting submucosal edema

CRITICAL: Assumes RAS+ orientation after nibabel's as_closest_canonical():
    data[x, y, z] where:
    - axis 0 (x): Left → Right
    - axis 1 (y): Posterior → Anterior
    - axis 2 (z): Inferior → Superior (LOW z = feet, HIGH z = head)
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
AX_IS = 2   # Inferior-Superior axis (z): LOW = feet, HIGH = head


class BowelExtractor(BaseFeatureExtractor):
    """
    Extract bowel-specific pathology features.

    Features:
    1. Small bowel obstruction (diameter measurements)
    2. Hiatal hernia (stomach above liver dome)
    3. Colitis/diverticulitis (pericolonic fat stranding)
    4. Bowel wall HU (submucosal edema detection)

    Requires:
    - Organ segmentation (stomach, small_bowel, duodenum, colon, liver)
    """

    def __init__(self, fast_mode: bool = False):
        """
        Initialize BowelExtractor.

        Args:
            fast_mode: If True, use faster approximations for the most expensive steps:
              - slice-wise (2D) EDT for diameter estimation instead of 3D EDT
              - slice-wise erosion for wall HU sampling
              - bbox-cropped dilation for pericolonic fat shell
        """
        super().__init__()
        self.fast_mode = bool(fast_mode)

    def get_required_organs(self) -> List[str]:
        """Return required organs."""
        return ["stomach", "small_bowel", "duodenum", "colon", "liver"]

    def extract(
        self,
        image_data: np.ndarray,
        masks: Dict[str, np.ndarray],
        spacing: Tuple[float, float, float],
        mapping: Dict[int, str]
    ) -> Dict[str, Any]:
        """
        Extract bowel-specific features.

        Args:
            image_data: CT image (HU values) in RAS orientation
            masks: Must contain "organ_seg"
            spacing: Voxel spacing (sx, sy, sz) in mm, matching RAS axes
            mapping: Label ID to organ name mapping

        Returns:
            Dictionary of features
        """
        self.validate_inputs(image_data, masks, spacing, mapping)

        seg = self._check_required_mask(masks, "organ_seg")

        features = {}
        voxel_volume_cc = float(np.prod(spacing)) / 1000.0

        # --- 1. SMALL BOWEL OBSTRUCTION (SBO) ---
        # Get small bowel mask (small_bowel + duodenum)
        sb_organs = ["small_bowel", "duodenum"]
        sb_mask = self._get_multi_organ_mask(seg, sb_organs, mapping)

        # Get colon mask
        colon_mask = self._get_organ_mask(seg, "colon", mapping)

        # Measure maximum diameters using bbox-cropped EDT
        features["sb_max_diam_mm"] = self._get_max_diameter_bbox_cropped(sb_mask, spacing)
        features["colon_max_diam_mm"] = self._get_max_diameter_bbox_cropped(colon_mask, spacing)

        # Diameter ratio (SBO indicator: dilated SB vs normal colon)
        if features["colon_max_diam_mm"] > 5.0:
            features["sb_to_colon_diam_ratio"] = features["sb_max_diam_mm"] / features["colon_max_diam_mm"]
        else:
            features["sb_to_colon_diam_ratio"] = 0.0

        # --- 2. HIATAL HERNIA ---
        features.update(self._extract_hiatal_hernia_features(seg, mapping, voxel_volume_cc))

        # --- 3. COLITIS / DIVERTICULITIS (Pericolonic Fat Stranding) ---
        features["colon_surr_fat_mean_hu"] = -100.0
        features["colon_surr_fat_p90_hu"] = -100.0

        if np.any(colon_mask):
            # Create 5mm shell around colon
            avg_spacing = (spacing[0] + spacing[1] + spacing[2]) / 3.0
            iterations = max(1, int(5.0 / max(avg_spacing, 1e-3)))
            if self.fast_mode:
                # Crop to colon bbox + margin before dilation to reduce work
                xsl, ysl, zsl = self._bbox_with_margin(colon_mask, margin_voxels=iterations + 2)
                if (xsl.stop - xsl.start) > 0:
                    colon_sub = colon_mask[xsl, ysl, zsl]
                    seg_sub = seg[xsl, ysl, zsl]
                    dilated_colon = ndimage.binary_dilation(colon_sub, iterations=iterations)
                    is_background = (seg_sub == 0)
                    shell_mask = dilated_colon & ~colon_sub & is_background
                    shell_vals = image_data[xsl, ysl, zsl][shell_mask] if np.any(shell_mask) else np.array([])
                else:
                    shell_vals = np.array([])
            else:
                dilated_colon = ndimage.binary_dilation(colon_mask, iterations=iterations)

                # Get background voxels in shell (not other organs)
                is_background = (seg == 0)
                shell_mask = dilated_colon & ~colon_mask & is_background
                shell_vals = image_data[shell_mask] if np.any(shell_mask) else np.array([])

            if shell_vals.size > 100:
                # Filter for fat HU range (-150 to -30)
                valid_fat_mask = (shell_vals > -150) & (shell_vals < -30)
                valid_fat = shell_vals[valid_fat_mask]

                if valid_fat.size > 50:
                    features["colon_surr_fat_mean_hu"] = float(np.mean(valid_fat))
                    features["colon_surr_fat_p90_hu"] = float(np.percentile(valid_fat, 90))

        # --- 4. BOWEL WALL HU (Submucosal Edema) ---
        bowel_wall_features = self._extract_bowel_wall_features(image_data, seg, mapping, spacing)
        features.update(bowel_wall_features)

        return features

    def _extract_hiatal_hernia_features(
        self,
        seg: np.ndarray,
        mapping: Dict[int, str],
        voxel_volume_cc: float
    ) -> Dict[str, float]:
        """
        Extract hiatal hernia features with CORRECT RAS axis handling.

        Hiatal hernia = stomach portion that is SUPERIOR (above) the liver dome.
        In RAS+: SUPERIOR = HIGH Z values (axis 2)

        We find the TOP of the liver (max Z of liver) and count stomach
        voxels that are ABOVE that level (stomach Z > liver top Z).

        Args:
            seg: Organ segmentation
            mapping: Label to organ name mapping
            voxel_volume_cc: Voxel volume in cc

        Returns:
            Dictionary with hiatal hernia features
        """
        features = {
            "hiatal_hernia_volume_cc": 0.0,
            "hiatal_hernia_percent": 0.0,
            "stomach_total_volume_cc": 0.0,
        }

        stomach_mask = self._get_organ_mask(seg, "stomach", mapping)
        liver_mask = self._get_organ_mask(seg, "liver", mapping)

        if not np.any(stomach_mask) or not np.any(liver_mask):
            return features

        # Get Z coordinates (axis 2 = Inferior-Superior in RAS)
        liver_coords = np.where(liver_mask)
        liver_z = liver_coords[AX_IS]  # Z coordinates of liver (axis 2)

        if liver_z.size == 0:
            return features

        # TOP of liver = MAXIMUM Z value (most superior/toward head)
        z_liver_top = liver_z.max()

        # Get stomach Z coordinates
        stomach_coords = np.where(stomach_mask)
        stomach_z = stomach_coords[AX_IS]  # Z coordinates of stomach (axis 2)
        total_stomach_voxels = len(stomach_z)

        # Count stomach voxels ABOVE (superior to) the liver dome
        # In RAS: above = higher Z value
        herniated_count = np.count_nonzero(stomach_z > z_liver_top)

        features["hiatal_hernia_volume_cc"] = float(herniated_count * voxel_volume_cc)
        if total_stomach_voxels > 0:
            features["hiatal_hernia_percent"] = float(herniated_count / total_stomach_voxels)
        features["stomach_total_volume_cc"] = float(total_stomach_voxels * voxel_volume_cc)

        return features

    def _extract_bowel_wall_features(
        self,
        image: np.ndarray,
        seg: np.ndarray,
        mapping: Dict[int, str],
        spacing: Tuple[float, float, float]
    ) -> Dict[str, float]:
        """
        Extract bowel wall HU features.

        Samples the wall (via erosion) to get HU statistics.
        Elevated wall HU indicates submucosal edema.

        Args:
            image: CT image
            seg: Organ segmentation
            mapping: Label to organ name mapping
            spacing: Voxel spacing

        Returns:
            Dictionary with bowel wall features
        """
        features = {}

        # Small bowel (small_bowel + duodenum)
        sb_organs = ["small_bowel", "duodenum"]
        sb_mask = self._get_multi_organ_mask(seg, sb_organs, mapping)
        sb_wall_hu = self._sample_wall_hu(image, sb_mask)
        features["small_bowel_wall_mean_hu"] = float(sb_wall_hu["mean"])
        features["small_bowel_wall_std_hu"] = float(sb_wall_hu["std"])
        features["small_bowel_wall_p10_hu"] = float(sb_wall_hu["p10"])
        features["small_bowel_wall_p90_hu"] = float(sb_wall_hu["p90"])

        # Colon
        colon_mask = self._get_organ_mask(seg, "colon", mapping)
        colon_wall_hu = self._sample_wall_hu(image, colon_mask)
        features["colon_wall_mean_hu"] = float(colon_wall_hu["mean"])
        features["colon_wall_std_hu"] = float(colon_wall_hu["std"])
        features["colon_wall_p10_hu"] = float(colon_wall_hu["p10"])
        features["colon_wall_p90_hu"] = float(colon_wall_hu["p90"])

        return features

    def _sample_wall_hu(self, image: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        """
        Sample HU values at the wall of a structure.

        Uses binary erosion to get the outer shell of the structure.

        Args:
            image: CT image
            mask: Binary mask of structure

        Returns:
            Dictionary with mean, std, p10, p90 of wall HU
        """
        default_result = {"mean": 0.0, "std": 0.0, "p10": 0.0, "p90": 0.0}

        if not np.any(mask):
            return default_result

        try:
            if self.fast_mode:
                # Slice-wise erosion is much faster than 3D erosion for long tubular masks
                eroded = np.zeros_like(mask, dtype=bool)
                for z in range(mask.shape[AX_IS]):
                    sl = mask[:, :, z]
                    if np.any(sl):
                        eroded[:, :, z] = ndimage.binary_erosion(sl, iterations=1)
            else:
                eroded = ndimage.binary_erosion(mask, iterations=1)
        except Exception:
            return default_result

        wall = mask & ~eroded

        if not np.any(wall):
            # If erosion removed everything, use original mask
            wall = mask

        if np.count_nonzero(wall) < 10:
            return default_result

        # Ensure wall is bool (not uint8) to avoid fancy indexing issues
        if wall.dtype != bool:
            wall = wall.astype(bool)

        wall_voxels = image[wall]
        # Clip to reasonable bowel wall HU range
        wall_voxels_clipped = np.clip(wall_voxels, -50, 150)

        result = {
            "mean": np.mean(wall_voxels_clipped),
            "std": np.std(wall_voxels_clipped),
            "p10": np.percentile(wall_voxels_clipped, 10),
            "p90": np.percentile(wall_voxels_clipped, 90),
        }

        return result

    def _get_max_diameter_bbox_cropped(
        self,
        mask: np.ndarray,
        spacing: Tuple[float, float, float]
    ) -> float:
        """
        Estimate maximum diameter using BOUNDING BOX CROPPED EDT.

        Memory optimization: Instead of EDT on full volume,
        crop to mask bounding box first.

        Args:
            mask: Binary mask of structure
            spacing: Voxel spacing in mm (sx, sy, sz)

        Returns:
            Maximum diameter in mm (2 * 99th percentile radius)
        """
        if not np.any(mask):
            return 0.0

        # Get bounding box - using RAS axis order
        coords = np.where(mask)
        if coords[0].size == 0:
            return 0.0

        # axis 0 = X (Left-Right)
        # axis 1 = Y (Posterior-Anterior)
        # axis 2 = Z (Inferior-Superior)
        xmin, xmax = coords[AX_LR].min(), coords[AX_LR].max()
        ymin, ymax = coords[AX_PA].min(), coords[AX_PA].max()
        zmin, zmax = coords[AX_IS].min(), coords[AX_IS].max()

        # Crop mask to bbox
        submask = mask[xmin:xmax+1, ymin:ymax+1, zmin:zmax+1]

        # Ensure submask is bool (not uint8) to avoid fancy indexing issues
        if submask.dtype != bool:
            submask = submask.astype(bool)

        if self.fast_mode:
            # Slice-wise 2D EDT over the cropped region. Much faster than 3D EDT.
            # Uses in-plane spacing only (x,y); this is typically sufficient for diameter.
            radii_parts: List[np.ndarray] = []
            for z in range(submask.shape[AX_IS]):
                sl = submask[:, :, z]
                if not np.any(sl):
                    continue
                dist2d = ndimage.distance_transform_edt(sl, sampling=spacing[:2])
                radii_parts.append(dist2d[sl].astype(np.float64))
            if radii_parts:
                valid_dists = np.concatenate(radii_parts, axis=0)
                if valid_dists.size > 0:
                    robust_radius = np.percentile(valid_dists, 99)
                    return float(robust_radius * 2.0)
        else:
            # EDT on cropped volume (MUCH smaller!)
            # spacing order matches array axis order (RAS)
            dist_map = ndimage.distance_transform_edt(submask, sampling=spacing)

            if dist_map.max() > 0:
                valid_dists = dist_map[submask]
                # 99th percentile for robustness
                robust_radius = np.percentile(valid_dists, 99)

                return float(robust_radius * 2.0)

        return 0.0

    def _bbox_with_margin(self, mask: np.ndarray, margin_voxels: int = 5) -> Tuple[slice, slice, slice]:
        """Compute bounding box slices around a mask with voxel margin."""
        if not np.any(mask):
            return slice(0, 0), slice(0, 0), slice(0, 0)

        coords = np.where(mask)
        if coords[0].size == 0:
            return slice(0, 0), slice(0, 0), slice(0, 0)

        xmin, xmax = int(coords[AX_LR].min()), int(coords[AX_LR].max())
        ymin, ymax = int(coords[AX_PA].min()), int(coords[AX_PA].max())
        zmin, zmax = int(coords[AX_IS].min()), int(coords[AX_IS].max())

        m = int(max(0, margin_voxels))
        xsl = slice(max(0, xmin - m), min(mask.shape[AX_LR], xmax + m + 1))
        ysl = slice(max(0, ymin - m), min(mask.shape[AX_PA], ymax + m + 1))
        zsl = slice(max(0, zmin - m), min(mask.shape[AX_IS], zmax + m + 1))
        return xsl, ysl, zsl

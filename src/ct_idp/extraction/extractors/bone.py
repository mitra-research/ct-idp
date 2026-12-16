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

Bone Feature Extractor

Extracts bone health features:
- Osteopenia/Osteoporosis - Trabecular HU analysis in lumbar vertebrae
- Vertebral compression fractures - Height ratio analysis

Features support:
- Opportunistic osteoporosis screening
- Vertebral fracture detection
- Bone quality assessment

CRITICAL: Assumes RAS+ orientation after nibabel's as_closest_canonical():
    data[x, y, z] where:
    - axis 0 (x): Left → Right
    - axis 1 (y): Posterior → Anterior
    - axis 2 (z): Inferior → Superior (LOW z = feet, HIGH z = head)

Vertebral HEIGHT = extent along Z axis (axis 2), NOT axis 0!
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
AX_IS = 2   # Inferior-Superior axis (z): vertebral HEIGHT is along this axis!


class BoneExtractor(BaseFeatureExtractor):
    """
    Extract bone features for health assessment.

    Features:
    1. Trabecular bone HU (BMD proxy) - per vertebra and lumbar average
    2. Vertebral heights - geometric measurements
    3. Compression ratios - height relative to neighbors

    Requires:
    - Organ segmentation (vertebrae T1-L5)
    """

    def __init__(self, fast_mode: bool = False, crop_margin_mm: float = 10.0):
        """Initialize BoneExtractor.

        Args:
            fast_mode: If True, use bbox-cropped processing per vertebra (much faster).
                      Default False preserves legacy behavior.
            crop_margin_mm: Physical padding (mm) added around each vertebra bbox
                            when fast_mode=True, to avoid boundary artifacts for erosion.
        """
        super().__init__()
        self.fast_mode = bool(fast_mode)
        self.crop_margin_mm = float(crop_margin_mm)

        # Vertebrae in craniocaudal order (T1 to L5)
        # T1 is most SUPERIOR (high Z), L5 is most INFERIOR (low Z)
        self.spine_order = [
            "vertebrae_T1",
            "vertebrae_T2",
            "vertebrae_T3",
            "vertebrae_T4",
            "vertebrae_T5",
            "vertebrae_T6",
            "vertebrae_T7",
            "vertebrae_T8",
            "vertebrae_T9",
            "vertebrae_T10",
            "vertebrae_T11",
            "vertebrae_T12",
            "vertebrae_L1",
            "vertebrae_L2",
            "vertebrae_L3",
            "vertebrae_L4",
            "vertebrae_L5",
        ]

        # BMD is typically measured at L1-L4
        self.bmd_targets = ["vertebrae_L1", "vertebrae_L2", "vertebrae_L3", "vertebrae_L4"]

    def get_required_organs(self) -> List[str]:
        """Return required organs."""
        return self.spine_order

    def extract(
        self,
        image_data: np.ndarray,
        masks: Dict[str, np.ndarray],
        spacing: Tuple[float, float, float],
        mapping: Dict[int, str]
    ) -> Dict[str, Any]:
        """
        Extract bone features.

        Args:
            image_data: CT image (HU values) in RAS orientation
            masks: Must contain "organ_seg"
            spacing: Voxel spacing (sx, sy, sz) in mm, matching RAS axes
            mapping: Label ID to organ name mapping

        Returns:
            Dictionary of bone features
        """
        self.validate_inputs(image_data, masks, spacing, mapping)

        seg = self._check_required_mask(masks, "organ_seg")

        features = {}
        vertebra_data = {}  # Store per-vertebra data for compression analysis
        all_lumbar_voxels = []

        # Average spacing for erosion (isotropic approximation)
        avg_spacing = (spacing[0] + spacing[1] + spacing[2]) / 3.0

        # Precompute mapping name -> label_id once per case
        name_to_id = {v: k for k, v in mapping.items()}

        # Precompute per-label bounding boxes once per case (single pass over seg)
        max_label = int(seg.max()) if seg.size > 0 else 0
        label_objects = ndimage.find_objects(seg, max_label=max_label) if max_label > 0 else []

        # --- 1. Iterate through all Vertebrae ---
        for vertebra_name in self.spine_order:
            if not self.fast_mode:
                vertebra_mask = self._get_organ_mask(seg, vertebra_name, mapping)
            else:
                vertebra_mask = None  # type: ignore[assignment]
                label_id = name_to_id.get(vertebra_name)
                obj = None
                if label_id is not None and label_id > 0 and label_id <= len(label_objects):
                    obj = label_objects[label_id - 1]

            if (not self.fast_mode and not np.any(vertebra_mask)) or (self.fast_mode and obj is None):
                # Vertebra not found - add defaults
                features[f"{vertebra_name}_mean_hu"] = 0.0
                features[f"{vertebra_name}_std_hu"] = 0.0
                features[f"{vertebra_name}_height_mm"] = 0.0
                vertebra_data[vertebra_name] = {"found": False}
                continue

            erosion_iter = max(1, int(3.0 / max(avg_spacing, 1e-3)))

            # A. TRABECULAR HU EXTRACTION
            # Erode to focus on trabecular bone, excluding cortex
            if not self.fast_mode:
                trabecular_mask = ndimage.binary_erosion(vertebra_mask, iterations=erosion_iter)

                # If erosion removes too much, use full mask
                if np.count_nonzero(trabecular_mask) < 50:
                    trabecular_mask = vertebra_mask.copy()

                trabecular_voxels = image_data[trabecular_mask]

                # MUST use Z axis (axis 2) in RAS!
                vertebra_coords = np.where(vertebra_mask)
                z_indices = vertebra_coords[AX_IS]  # Z coordinates (axis 2!)
                height_mm = float((z_indices.max() - z_indices.min()) * spacing[AX_IS])
            else:
                xsl0, ysl0, zsl0 = obj

                # Pad bbox to avoid erosion boundary effects
                pad_vox = self._margin_voxels_from_mm(spacing, self.crop_margin_mm)
                # Ensure at least erosion support is included
                pad_vox = (
                    max(pad_vox[0], erosion_iter + 2),
                    max(pad_vox[1], erosion_iter + 2),
                    max(pad_vox[2], erosion_iter + 2),
                )
                xsl, ysl, zsl = self._pad_slices((xsl0, ysl0, zsl0), seg.shape, pad_vox)

                seg_sub = seg[xsl, ysl, zsl]
                vertebra_mask_sub = (seg_sub == label_id)

                trabecular_mask_sub = ndimage.binary_erosion(vertebra_mask_sub, iterations=erosion_iter)
                if np.count_nonzero(trabecular_mask_sub) < 50:
                    trabecular_mask_sub = vertebra_mask_sub

                image_sub = image_data[xsl, ysl, zsl]
                trabecular_voxels = image_sub[trabecular_mask_sub]

                # Height uses the tight bbox (un-padded) to match legacy semantics
                height_mm = float(((zsl0.stop - 1) - zsl0.start) * spacing[AX_IS])

            # Clip to reasonable bone HU range
            trabecular_voxels = np.clip(trabecular_voxels, -200, 1500)

            mean_hu = float(np.mean(trabecular_voxels))
            std_hu = float(np.std(trabecular_voxels))

            features[f"{vertebra_name}_mean_hu"] = mean_hu
            features[f"{vertebra_name}_std_hu"] = std_hu

            # Collect lumbar values for BMD calculation
            if vertebra_name in self.bmd_targets:
                all_lumbar_voxels.append(trabecular_voxels)

            # B. GEOMETRIC HEIGHT (computed above)
            features[f"{vertebra_name}_height_mm"] = height_mm

            # Store for compression ratio analysis
            vertebra_data[vertebra_name] = {
                "found": True,
                "mean_hu": mean_hu,
                "height_mm": height_mm,
            }

            # Cleanup
            del trabecular_voxels

        # --- 2. Compute Global Lumbar BMD Features ---
        if all_lumbar_voxels:
            lumbar_arr = np.concatenate(all_lumbar_voxels)
            features["lumbar_hu_mean"] = float(np.mean(lumbar_arr))
            features["lumbar_hu_std"] = float(np.std(lumbar_arr))
            features["lumbar_hu_p10"] = float(np.percentile(lumbar_arr, 10))
            features["lumbar_hu_p25"] = float(np.percentile(lumbar_arr, 25))
            features["lumbar_hu_p50"] = float(np.percentile(lumbar_arr, 50))
            features["lumbar_hu_p75"] = float(np.percentile(lumbar_arr, 75))
            features["lumbar_hu_p90"] = float(np.percentile(lumbar_arr, 90))
            del lumbar_arr
        else:
            features["lumbar_hu_mean"] = 0.0
            features["lumbar_hu_std"] = 0.0
            features["lumbar_hu_p10"] = 0.0
            features["lumbar_hu_p25"] = 0.0
            features["lumbar_hu_p50"] = 0.0
            features["lumbar_hu_p75"] = 0.0
            features["lumbar_hu_p90"] = 0.0

        # --- 3. Compute Compression Ratios ---
        # Compare each vertebra to average of its neighbors
        for i in range(1, len(self.spine_order) - 1):
            curr_name = self.spine_order[i]
            prev_name = self.spine_order[i - 1]
            next_name = self.spine_order[i + 1]

            curr = vertebra_data.get(curr_name, {"found": False})
            prev = vertebra_data.get(prev_name, {"found": False})
            next_vert = vertebra_data.get(next_name, {"found": False})

            if curr.get("found") and prev.get("found") and next_vert.get("found"):
                avg_neighbor_height = (prev["height_mm"] + next_vert["height_mm"]) / 2.0

                # Avoid division by zero
                if avg_neighbor_height > 1.0:
                    compression_ratio = curr["height_mm"] / avg_neighbor_height
                else:
                    compression_ratio = 1.0

                features[f"{curr_name}_compression_ratio"] = float(compression_ratio)
            else:
                # Missing data - default to 1.0 (no compression)
                features[f"{curr_name}_compression_ratio"] = 1.0

        # --- 4. Global Compression Statistics ---
        # Collect all valid compression ratios
        compression_ratios = []
        for i in range(1, len(self.spine_order) - 1):
            vertebra_name = self.spine_order[i]
            ratio = features.get(f"{vertebra_name}_compression_ratio", 1.0)
            if ratio > 0 and ratio < 10.0:  # Sanity check
                compression_ratios.append(ratio)

        if compression_ratios:
            features["min_compression_ratio"] = float(np.min(compression_ratios))
            features["mean_compression_ratio"] = float(np.mean(compression_ratios))
            features["std_compression_ratio"] = float(np.std(compression_ratios))
        else:
            features["min_compression_ratio"] = 1.0
            features["mean_compression_ratio"] = 1.0
            features["std_compression_ratio"] = 0.0

        return features

    def _margin_voxels_from_mm(
        self,
        spacing: Tuple[float, float, float],
        margin_mm: float,
    ) -> Tuple[int, int, int]:
        """Convert a physical margin (mm) into voxel padding per axis."""
        mx = max(0, int(np.ceil(margin_mm / float(spacing[AX_LR]))))
        my = max(0, int(np.ceil(margin_mm / float(spacing[AX_PA]))))
        mz = max(0, int(np.ceil(margin_mm / float(spacing[AX_IS]))))
        return mx, my, mz

    def _pad_slices(
        self,
        obj: Tuple[slice, slice, slice],
        shape: Tuple[int, int, int],
        pad: Tuple[int, int, int],
    ) -> Tuple[slice, slice, slice]:
        """Pad bbox slices by pad voxels, clipped to volume bounds."""
        xsl, ysl, zsl = obj
        px, py, pz = pad
        x0 = max(0, int(xsl.start) - px)
        x1 = min(int(shape[AX_LR]), int(xsl.stop) + px)
        y0 = max(0, int(ysl.start) - py)
        y1 = min(int(shape[AX_PA]), int(ysl.stop) + py)
        z0 = max(0, int(zsl.start) - pz)
        z1 = min(int(shape[AX_IS]), int(zsl.stop) + pz)
        return slice(x0, x1), slice(y0, y1), slice(z0, z1)

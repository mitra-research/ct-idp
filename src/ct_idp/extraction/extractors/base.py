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

Base Feature Extractor Module

This module defines the abstract base class that all feature extractors inherit from.

Design Principles:
- Extractors are organ-system focused, not disease-focused
- Each extractor declares what organs it needs via get_required_organs()
- Mapping is passed in so extractors work with any segmentation model
- Simple extract() interface: image_data, masks, spacing, mapping
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Tuple, Optional
import numpy as np


class BaseFeatureExtractor(ABC):
    """
    Abstract base class for all feature extractors.

    All extractors must implement:
    - get_required_organs(): Declare which organs this extractor needs
    - extract(): Extract features from image and masks

    Common utility methods are provided for:
    - Volume computation
    - HU statistics
    - Organ mask extraction
    """

    def __init__(self):
        """Initialize the extractor."""
        pass

    @abstractmethod
    def get_required_organs(self) -> List[str]:
        """
        Return list of organ names this extractor needs from the segmentation.

        This helps with:
        - Documentation (what organs does this extractor use?)
        - Validation (are all required organs present?)
        - Error messages (which organs are missing?)

        Returns:
            List of organ names as they appear in the mapping.
            Example: ["liver", "gallbladder", "pancreas"]

        Note:
            Return empty list [] if extractor doesn't need specific organs
            (e.g., it works on whole body or uses masks differently)
        """
        pass

    @abstractmethod
    def extract(
        self,
        image_data: np.ndarray,
        masks: Dict[str, np.ndarray],
        spacing: Tuple[float, float, float],
        mapping: Dict[int, str]
    ) -> Dict[str, Any]:
        """
        Extract features from image and masks.

        Args:
            image_data: CT image array (float32, HU values), shape (X, Y, Z)
                       in RAS orientation (Right-Anterior-Superior)
            masks: Dictionary of available masks.
                  Example: {"organ_seg": array, "body": array, "cysts": array}
                  Extractors should handle missing optional masks gracefully.
            spacing: Voxel spacing (sx, sy, sz) in mm, matching RAS axes
            mapping: Label ID to organ name mapping.
                    Example: {1: "spleen", 2: "kidney_right", ...}

        Returns:
            Dictionary of extracted features.
            Example: {"liver_volume_cc": 1500.0, "liver_mean_hu": 55.0, ...}

        Raises:
            ValueError: If required masks or organs are missing
            RuntimeError: If feature extraction fails
        """
        pass

    # ========================================================================
    # Utility Methods (Available to all extractors)
    # ========================================================================

    def _compute_volume_mm3(self, mask: np.ndarray, spacing: Tuple[float, float, float]) -> float:
        """
        Compute volume in mm³.

        Args:
            mask: Binary mask (bool or int)
            spacing: Voxel spacing (sx, sy, sz) in mm

        Returns:
            Volume in mm³
        """
        voxel_count = np.count_nonzero(mask)
        voxel_volume = np.prod(spacing)
        return float(voxel_count * voxel_volume)

    def _compute_volume_cc(self, mask: np.ndarray, spacing: Tuple[float, float, float]) -> float:
        """
        Compute volume in cc (ml).

        Args:
            mask: Binary mask (bool or int)
            spacing: Voxel spacing (sx, sy, sz) in mm

        Returns:
            Volume in cc (ml)
        """
        return self._compute_volume_mm3(mask, spacing) / 1000.0

    def _compute_mean_hu(self, image: np.ndarray, mask: np.ndarray) -> float:
        """
        Compute mean HU value within mask.

        Args:
            image: CT image array (HU values)
            mask: Binary mask

        Returns:
            Mean HU value, or 0.0 if mask is empty
        """
        voxels = image[mask > 0]
        return float(voxels.mean()) if len(voxels) > 0 else 0.0

    def _compute_std_hu(self, image: np.ndarray, mask: np.ndarray) -> float:
        """
        Compute standard deviation of HU values within mask.

        Args:
            image: CT image array (HU values)
            mask: Binary mask

        Returns:
            Standard deviation of HU, or 0.0 if mask is empty
        """
        voxels = image[mask > 0]
        return float(voxels.std()) if len(voxels) > 0 else 0.0

    def _compute_median_hu(self, image: np.ndarray, mask: np.ndarray) -> float:
        """
        Compute median HU value within mask.

        Args:
            image: CT image array (HU values)
            mask: Binary mask

        Returns:
            Median HU value, or 0.0 if mask is empty
        """
        voxels = image[mask > 0]
        return float(np.median(voxels)) if len(voxels) > 0 else 0.0

    def _get_organ_mask(
        self,
        seg: np.ndarray,
        organ_name: str,
        mapping: Dict[int, str]
    ) -> np.ndarray:
        """
        Extract binary mask for a specific organ from segmentation.

        Args:
            seg: Segmentation array with label IDs
            organ_name: Name of organ to extract
            mapping: Label ID to organ name mapping

        Returns:
            Binary mask (uint8) for the organ, or empty mask if organ not found

        Example:
            >>> liver_mask = self._get_organ_mask(seg, "liver", mapping)
            >>> liver_voxels = image[liver_mask > 0]
        """
        # Create reverse mapping: name -> ID
        reverse_map = {v: k for k, v in mapping.items()}

        # Get organ ID
        organ_id = reverse_map.get(organ_name)

        # Return empty mask if organ not in mapping
        if organ_id is None:
            return np.zeros_like(seg, dtype=bool)

        # Create binary mask (return bool, not uint8, to avoid fancy indexing issues)
        return (seg == organ_id)

    def _get_multi_organ_mask(
        self,
        seg: np.ndarray,
        organ_names: List[str],
        mapping: Dict[int, str]
    ) -> np.ndarray:
        """
        Extract combined binary mask for multiple organs.

        Useful for organ groups like lungs (all lobes), kidneys (both), etc.

        Args:
            seg: Segmentation array with label IDs
            organ_names: List of organ names to combine
            mapping: Label ID to organ name mapping

        Returns:
            Binary mask (uint8) combining all specified organs

        Example:
            >>> lung_mask = self._get_multi_organ_mask(
            ...     seg,
            ...     ["lung_upper_lobe_left", "lung_lower_lobe_left", ...],
            ...     mapping
            ... )
        """
        # Create reverse mapping
        reverse_map = {v: k for k, v in mapping.items()}

        # Collect organ IDs
        organ_ids = []
        for organ_name in organ_names:
            organ_id = reverse_map.get(organ_name)
            if organ_id is not None:
                organ_ids.append(organ_id)

        # Return empty mask if no organs found
        if not organ_ids:
            return np.zeros_like(seg, dtype=bool)

        # Create combined mask using np.isin (efficient for multiple labels)
        # Return bool, not uint8, to avoid fancy indexing issues
        return np.isin(seg, organ_ids)

    def _check_required_mask(
        self,
        masks: Dict[str, np.ndarray],
        mask_name: str,
        extractor_name: Optional[str] = None
    ) -> np.ndarray:
        """
        Check if a required mask is present and return it.

        Args:
            masks: Dictionary of available masks
            mask_name: Name of required mask
            extractor_name: Optional extractor name for error message

        Returns:
            The requested mask array

        Raises:
            ValueError: If required mask is not present
        """
        if mask_name not in masks:
            extractor = extractor_name or self.__class__.__name__
            raise ValueError(
                f"{extractor} requires '{mask_name}' mask, but it was not provided. "
                f"Available masks: {list(masks.keys())}"
            )
        return masks[mask_name]

    def _check_required_organs(
        self,
        seg: np.ndarray,
        organ_names: List[str],
        mapping: Dict[int, str],
        extractor_name: Optional[str] = None
    ) -> None:
        """
        Check if all required organs are present in the segmentation.

        Args:
            seg: Segmentation array
            organ_names: List of required organ names
            mapping: Label ID to organ name mapping
            extractor_name: Optional extractor name for error message

        Raises:
            ValueError: If any required organ is missing from mapping

        Note:
            This only checks if organs are in the MAPPING, not if they
            actually exist in the segmentation array. Some organs may be
            legitimately absent (e.g., post-surgery).
        """
        reverse_map = {v: k for k, v in mapping.items()}

        missing_organs = []
        for organ_name in organ_names:
            if organ_name not in reverse_map:
                missing_organs.append(organ_name)

        if missing_organs:
            extractor = extractor_name or self.__class__.__name__
            raise ValueError(
                f"{extractor} requires organs {missing_organs}, "
                f"but they are not in the provided mapping. "
                f"Available organs: {sorted(reverse_map.keys())}"
            )

    def validate_inputs(
        self,
        image_data: np.ndarray,
        masks: Dict[str, np.ndarray],
        spacing: Tuple[float, float, float],
        mapping: Dict[int, str]
    ) -> None:
        """
        Validate inputs before extraction.

        Can be overridden by subclasses for custom validation.

        Args:
            image_data: CT image array
            masks: Dictionary of masks
            spacing: Voxel spacing
            mapping: Label mapping

        Raises:
            ValueError: If inputs are invalid
        """
        # Check image is 3D
        if image_data.ndim != 3:
            raise ValueError(f"Image must be 3D, got shape {image_data.shape}")

        # Check spacing is valid
        if len(spacing) != 3:
            raise ValueError(f"Spacing must have 3 elements, got {len(spacing)}")

        if any(s <= 0 for s in spacing):
            raise ValueError(f"Spacing must be positive, got {spacing}")

        # Check mask shapes match image
        for mask_name, mask_data in masks.items():
            if mask_data.shape != image_data.shape:
                raise ValueError(
                    f"Mask '{mask_name}' shape {mask_data.shape} "
                    f"does not match image shape {image_data.shape}"
                )

        # Check mapping is not empty
        if not mapping:
            raise ValueError("Mapping is empty")

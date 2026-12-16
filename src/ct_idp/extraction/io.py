"""
NIfTI I/O Module for RadioPriors

This module provides memory-optimized functions for loading NIfTI medical images
and segmentation masks, with proper validation and RAS orientation handling.
"""

import numpy as np
import nibabel as nib
import gc
from typing import Tuple, Optional
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


# ============================================================================
# Core Loading Functions
# ============================================================================

def load_nifti_as_ras(
    filepath: str,
    dtype: type = np.float32,
    case_id: Optional[str] = None
) -> Tuple[np.ndarray, Tuple[float, float, float], np.ndarray]:
    """
    Load NIfTI file and convert to RAS canonical orientation.

    MEMORY OPTIMIZED: Clears nibabel references immediately after loading.

    Args:
        filepath: Path to NIfTI file (.nii or .nii.gz)
        dtype: Target numpy dtype (default: np.float32)
        case_id: Optional case identifier for logging

    Returns:
        Tuple of (data, spacing, affine):
            - data: 3D numpy array in RAS orientation
            - spacing: Voxel spacing in mm (sx, sy, sz)
            - affine: 4x4 affine transformation matrix

    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If spacing is invalid or data dimensions are wrong
    """
    filepath = Path(filepath)
    case_str = f"Case {case_id}: " if case_id else ""

    if not filepath.exists():
        raise FileNotFoundError(f"{case_str}NIfTI file not found: {filepath}")

    # Load and convert to RAS canonical orientation
    nii_raw = nib.load(str(filepath))
    nii_ras = nib.as_closest_canonical(nii_raw)

    # Get spacing BEFORE extracting data (header is small)
    zooms = nii_ras.header.get_zooms()[:3]
    spacing = tuple(float(z) for z in zooms)

    # Validate spacing
    if any(s <= 0 for s in spacing):
        raise ValueError(f"{case_str}Invalid spacing: {spacing}")

    # Get affine (small, keep it)
    affine = nii_ras.affine.copy()  # Copy to detach from nii object

    # Extract data - this is the memory-heavy part
    # Use asarray with dtype to avoid intermediate copies
    if dtype == np.float32:
        data = np.asarray(nii_ras.dataobj, dtype=np.float32)
    elif dtype == np.uint8:
        data = np.asarray(nii_ras.dataobj, dtype=np.uint8)
    else:
        data = np.asarray(nii_ras.dataobj, dtype=dtype)

    # Remove singleton dimensions
    data = np.squeeze(data)

    # Validate dimensions
    if data.ndim != 3:
        raise ValueError(
            f"{case_str}Expected 3D data, got shape {data.shape} "
            f"(after squeeze from {nii_ras.shape})"
        )

    # CRITICAL: Clear nibabel references to free mmap'd memory
    del nii_ras
    del nii_raw

    # Force garbage collection
    gc.collect()

    logger.debug(
        f"{case_str}Loaded {filepath.name}: "
        f"shape={data.shape}, spacing={spacing}, dtype={data.dtype}"
    )

    return data, spacing, affine



# ============================================================================
# Validation Functions
# ============================================================================

def validate_segmentation_mask(
    seg_data: np.ndarray,
    expected_labels: Optional[set] = None,
    case_id: Optional[str] = None
) -> bool:
    """
    Validate segmentation mask.

    Args:
        seg_data: Segmentation mask array
        expected_labels: Optional set of expected label IDs
        case_id: Optional case identifier for logging

    Returns:
        True if valid

    Raises:
        ValueError: If mask is invalid
    """
    case_str = f"Case {case_id}: " if case_id else ""

    unique_labels = np.unique(seg_data)

    # Check for background
    if 0 not in unique_labels:
        logger.warning(f"{case_str}Segmentation has no background (no 0 values)")

    # Check if any non-background labels exist
    non_background = unique_labels[unique_labels > 0]
    if len(non_background) == 0:
        raise ValueError(f"{case_str}Segmentation contains only background")

    # Check against expected labels if provided
    if expected_labels is not None:
        missing = expected_labels - set(unique_labels)
        extra = set(unique_labels) - expected_labels - {0}

        if missing:
            logger.warning(f"{case_str}Missing expected labels: {missing}")

        if extra:
            logger.warning(f"{case_str}Unexpected labels found: {extra}")

    logger.debug(
        f"{case_str}Segmentation validation passed. "
        f"Found {len(non_background)} organ labels."
    )
    return True


# ============================================================================
# Save Functions
# ============================================================================

def save_nifti(
    data: np.ndarray,
    output_path: str,
    affine: np.ndarray,
    dtype: Optional[type] = None
) -> None:
    """
    Save numpy array as NIfTI file.

    Args:
        data: 3D numpy array to save
        output_path: Output file path (.nii or .nii.gz)
        affine: 4x4 affine transformation matrix
        dtype: Optional target dtype (if None, uses data's dtype)

    Raises:
        ValueError: If data is not 3D
    """
    if data.ndim != 3:
        raise ValueError(f"Data must be 3D, got shape {data.shape}")

    if dtype is not None:
        data = data.astype(dtype)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    nii = nib.Nifti1Image(data, affine)
    nib.save(nii, str(output_path))

    logger.debug(f"Saved {output_path.name}: shape={data.shape}, dtype={data.dtype}")

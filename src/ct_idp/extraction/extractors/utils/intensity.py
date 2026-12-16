"""
Intensity/HU Feature Extraction Utilities

Functions for computing intensity-based features from CT images.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional


def compute_hu_histogram(
    image: np.ndarray,
    mask: np.ndarray,
    bins: List[float]
) -> Dict[str, float]:
    """
    Compute HU histogram within a mask.

    Args:
        image: CT image array (HU values)
        mask: Binary mask
        bins: HU bin edges (e.g., [-1000, -500, -50, 0, 50, 100, 200, 500, 1000])

    Returns:
        Dictionary with histogram counts for each bin.
        Example: {"hu_hist_bin_0": 100, "hu_hist_bin_1": 250, ...}
        where bin_0 is count of voxels in range [bins[0], bins[1])
    """
    if not np.any(mask):
        # Return zeros for all bins
        num_bins = len(bins) - 1
        return {f"hu_hist_bin_{i}": 0.0 for i in range(num_bins)}

    # Extract voxel values within mask
    voxels = image[mask > 0]

    # Compute histogram
    counts, _ = np.histogram(voxels, bins=bins)

    # Return as dictionary
    result = {}
    for i, count in enumerate(counts):
        result[f"hu_hist_{i}"] = float(count)

    return result


def compute_hu_percentiles(
    image: np.ndarray,
    mask: np.ndarray,
    percentiles: Optional[List[float]] = None
) -> Dict[str, float]:
    """
    Compute HU percentiles within a mask.

    Args:
        image: CT image array (HU values)
        mask: Binary mask
        percentiles: List of percentiles to compute (default: [5, 25, 50, 75, 95])

    Returns:
        Dictionary with percentile values.
        Example: {"hu_p5": -50.0, "hu_p25": 10.0, "hu_p50": 30.0, ...}
    """
    if percentiles is None:
        percentiles = [5, 25, 50, 75, 95]

    if not np.any(mask):
        # Return zeros for all percentiles
        return {f"hu_p{int(p)}": 0.0 for p in percentiles}

    # Extract voxel values within mask
    voxels = image[mask > 0]

    # Compute percentiles
    result = {}
    for p in percentiles:
        value = np.percentile(voxels, p)
        result[f"hu_p{int(p)}"] = float(value)

    return result


def clip_hu_values(
    image: np.ndarray,
    mask: np.ndarray,
    hu_min: float,
    hu_max: float
) -> np.ndarray:
    """
    Clip HU values within a mask to a specified range.

    This is useful for:
    - Removing outliers
    - Organ-specific HU ranges (e.g., lungs: -1000 to 500)
    - Robust statistics

    Args:
        image: CT image array (HU values)
        mask: Binary mask
        hu_min: Minimum HU value
        hu_max: Maximum HU value

    Returns:
        Clipped voxel values within the mask (1D array)
    """
    voxels = image[mask > 0]
    return np.clip(voxels, hu_min, hu_max)


def compute_hu_range(
    image: np.ndarray,
    mask: np.ndarray
) -> Dict[str, float]:
    """
    Compute min and max HU values within mask.

    Args:
        image: CT image array (HU values)
        mask: Binary mask

    Returns:
        Dictionary with:
            - hu_min: Minimum HU value
            - hu_max: Maximum HU value
            - hu_range: Range (max - min)
    """
    if not np.any(mask):
        return {
            "hu_min": 0.0,
            "hu_max": 0.0,
            "hu_range": 0.0,
        }

    voxels = image[mask > 0]

    hu_min = float(voxels.min())
    hu_max = float(voxels.max())
    hu_range = hu_max - hu_min

    return {
        "hu_min": hu_min,
        "hu_max": hu_max,
        "hu_range": hu_range,
    }


def compute_hu_statistics(
    image: np.ndarray,
    mask: np.ndarray,
    prefix: str = ""
) -> Dict[str, float]:
    """
    Compute comprehensive HU statistics within a mask.

    Args:
        image: CT image array (HU values)
        mask: Binary mask
        prefix: Optional prefix for feature names (e.g., "liver_")

    Returns:
        Dictionary with:
            - mean_hu: Mean HU value
            - std_hu: Standard deviation
            - median_hu: Median HU value
            - min_hu: Minimum HU value
            - max_hu: Maximum HU value
            - q25_hu: 25th percentile
            - q75_hu: 75th percentile
            - iqr_hu: Interquartile range (q75 - q25)
    """
    if not np.any(mask):
        return {
            f"{prefix}mean_hu": 0.0,
            f"{prefix}std_hu": 0.0,
            f"{prefix}median_hu": 0.0,
            f"{prefix}min_hu": 0.0,
            f"{prefix}max_hu": 0.0,
            f"{prefix}q25_hu": 0.0,
            f"{prefix}q75_hu": 0.0,
            f"{prefix}iqr_hu": 0.0,
        }

    voxels = image[mask > 0]

    mean_hu = float(np.mean(voxels))
    std_hu = float(np.std(voxels))
    median_hu = float(np.median(voxels))
    min_hu = float(np.min(voxels))
    max_hu = float(np.max(voxels))
    q25_hu = float(np.percentile(voxels, 25))
    q75_hu = float(np.percentile(voxels, 75))
    iqr_hu = q75_hu - q25_hu

    return {
        f"{prefix}mean_hu": mean_hu,
        f"{prefix}std_hu": std_hu,
        f"{prefix}median_hu": median_hu,
        f"{prefix}min_hu": min_hu,
        f"{prefix}max_hu": max_hu,
        f"{prefix}q25_hu": q25_hu,
        f"{prefix}q75_hu": q75_hu,
        f"{prefix}iqr_hu": iqr_hu,
    }


def compute_density_volume(
    image: np.ndarray,
    mask: np.ndarray,
    spacing: Tuple[float, float, float],
    hu_min: float,
    hu_max: float,
    prefix: str = ""
) -> Dict[str, float]:
    """
    Compute volume of voxels within a specific HU range.

    Useful for:
    - Atelectasis detection (dense lung tissue)
    - Free air detection (very low HU)
    - Fat quantification (negative HU range)

    Args:
        image: CT image array (HU values)
        mask: Binary mask defining region of interest
        spacing: Voxel spacing (sx, sy, sz) in mm
        hu_min: Minimum HU threshold
        hu_max: Maximum HU threshold
        prefix: Optional prefix for feature names

    Returns:
        Dictionary with:
            - volume_mm3: Volume in mm³ within HU range
            - volume_cc: Volume in cc within HU range
            - fraction: Fraction of total mask volume
    """
    if not np.any(mask):
        return {
            f"{prefix}volume_mm3": 0.0,
            f"{prefix}volume_cc": 0.0,
            f"{prefix}fraction": 0.0,
        }

    # Create mask for voxels in HU range
    in_range = (image >= hu_min) & (image <= hu_max) & (mask > 0)

    # Compute volumes
    voxel_volume = np.prod(spacing)
    range_voxels = np.count_nonzero(in_range)
    total_voxels = np.count_nonzero(mask)

    volume_mm3 = range_voxels * voxel_volume
    volume_cc = volume_mm3 / 1000.0

    fraction = range_voxels / total_voxels if total_voxels > 0 else 0.0

    return {
        f"{prefix}volume_mm3": float(volume_mm3),
        f"{prefix}volume_cc": float(volume_cc),
        f"{prefix}fraction": float(fraction),
    }

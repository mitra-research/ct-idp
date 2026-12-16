"""
Missing value imputation utilities.

Handles missing features without using 0 (which has clinical meaning).
Current strategy: mean imputation in z-score space (NaN -> 0 after z-score).
"""

from __future__ import annotations

import numpy as np


def impute_missing(
    values: np.ndarray,
    impute_value: float = 0.0,
) -> np.ndarray:
    """
    Impute missing values in a normalized array.

    After z-score normalization, imputing with 0.0 is equivalent to
    mean imputation (the feature is at its population mean).

    This avoids using the raw value 0 which may have clinical meaning
    (e.g., volume of 0 means absence of structure).

    Args:
        values: Array with possible NaN values (should be z-score normalized).
        impute_value: Value to replace NaN with (default 0.0 = mean in z-space).

    Returns:
        Array with NaN values replaced.
    """
    return np.nan_to_num(values, nan=impute_value)


def get_valid_sample_mask(
    feature_matrix: np.ndarray,
    original_values: np.ndarray,
) -> np.ndarray:
    """
    Create a mask indicating samples with at least one valid (non-NaN) feature.

    Used to filter out samples that have no usable features for a disease.

    Args:
        feature_matrix: The imputed feature matrix (after z-score + imputation).
        original_values: The original values before imputation (to check for NaN).

    Returns:
        Boolean mask (True = sample has at least one valid feature).
    """
    # Check which values were originally NaN (before imputation)
    # A sample is valid if it has at least one non-NaN original value
    valid_mask = ~np.all(np.isnan(original_values), axis=1)
    return valid_mask

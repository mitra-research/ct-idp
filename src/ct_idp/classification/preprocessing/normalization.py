"""
Feature normalization utilities.

Implements z-score normalization using pre-computed statistics.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from ..data.stats import FeatureStatsManager


def zscore_normalize(
    values: np.ndarray,
    mean: float,
    std: float,
) -> np.ndarray:
    """
    Apply z-score normalization to values.

    Formula: (x - mean) / std

    Args:
        values: Array of values to normalize.
        mean: Mean value for normalization.
        std: Standard deviation for normalization (must be > 0).

    Returns:
        Normalized values (NaN values remain NaN).
    """
    if std <= 0:
        std = 1.0
    return (values - mean) / std


def normalize_features(
    df: pd.DataFrame,
    stats_manager: FeatureStatsManager,
    feature_names: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Normalize features using z-score normalization.

    This applies z-score normalization to each feature using pre-computed
    statistics. NaN values are preserved (not imputed here).

    Args:
        df: DataFrame with features (samples x features).
        stats_manager: FeatureStatsManager with pre-computed mean/std.
        feature_names: Optional list of features to normalize.
                      If None, normalizes all columns in df.

    Returns:
        DataFrame with normalized features.
    """
    if feature_names is None:
        feature_names = df.columns.tolist()

    result = pd.DataFrame(index=df.index)

    for col in feature_names:
        if col not in df.columns:
            # Feature not in dataframe - fill with NaN
            result[col] = np.nan
            continue

        # Get raw values
        raw = pd.to_numeric(df[col], errors="coerce").values

        # Get stats
        mean = stats_manager.get_mean(col)
        std = stats_manager.get_std(col)

        # Apply z-score normalization
        normalized = zscore_normalize(raw, mean, std)
        result[col] = normalized

    return result


def build_feature_matrix(
    df: pd.DataFrame,
    feature_names: List[str],
    stats_manager: FeatureStatsManager,
    impute_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a normalized feature matrix for model training/inference.

    This is the main function used in the pipeline to prepare features:
    1. Extract requested features from dataframe
    2. Apply z-score normalization
    3. Impute missing values (NaN -> impute_value in z-space)
    4. Track which samples have at least one valid feature

    Args:
        df: DataFrame with features indexed by case_id.
        feature_names: List of feature names to include.
        stats_manager: FeatureStatsManager with pre-computed statistics.
        impute_value: Value to use for imputation (default 0.0 = mean in z-space).

    Returns:
        Tuple of:
        - Feature matrix as numpy array (n_samples, n_features)
        - Valid mask indicating samples with at least one non-NaN feature
    """
    n_rows = len(df)
    n_features = len(feature_names)
    columns = df.columns

    # Initialize output
    matrix = np.zeros((n_rows, n_features), dtype=np.float64)
    valid_any = np.zeros(n_rows, dtype=bool)

    for i, feature in enumerate(feature_names):
        if feature in columns:
            # Get raw values
            raw = pd.to_numeric(df[feature].values, errors="coerce")
            is_valid = ~np.isnan(raw)
            valid_any |= is_valid

            # Z-score normalize
            mean = stats_manager.get_mean(feature)
            std = stats_manager.get_std(feature)
            values = zscore_normalize(raw, mean, std)

            # Impute NaN with impute_value (0.0 = mean in z-space)
            values = np.nan_to_num(values, nan=impute_value)
            matrix[:, i] = values
        else:
            # Feature not available - fill with impute_value
            matrix[:, i] = impute_value

    return matrix, valid_any

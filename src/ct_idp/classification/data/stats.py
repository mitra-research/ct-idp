"""
Feature statistics management.

Computes and stores mean/std/median/etc. for z-score normalization.
Statistics are computed from the TRAIN set only to avoid data leakage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np
import pandas as pd


class FeatureStatsManager:
    """
    Manages feature statistics for normalization.

    Statistics are computed from the training set only to avoid data leakage.
    For cross-dataset evaluation, the development dataset's stats are used.
    """

    def __init__(self, stats: Optional[Dict[str, Dict[str, float]]] = None):
        """
        Initialize the stats manager.

        Args:
            stats: Optional pre-computed statistics dictionary.
        """
        self._stats = stats or {}

    @property
    def stats(self) -> Dict[str, Dict[str, float]]:
        """Get the statistics dictionary."""
        return self._stats

    def compute_from_dataframe(
        self,
        df: pd.DataFrame,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute statistics from a DataFrame.

        Args:
            df: DataFrame with features (samples x features).
            feature_names: Optional list of features to compute stats for.
                          If None, computes for all numeric columns.

        Returns:
            Dictionary mapping feature names to their statistics.
        """
        if feature_names is None:
            feature_names = df.select_dtypes(include=[np.number]).columns.tolist()

        stats = {}
        for col in feature_names:
            if col not in df.columns:
                continue

            values = pd.to_numeric(df[col], errors="coerce")
            non_nan = values.dropna()

            stats[col] = {
                "mean": float(non_nan.mean()) if len(non_nan) > 0 else 0.0,
                "std": float(non_nan.std()) if len(non_nan) > 1 else 1.0,
                "median": float(non_nan.median()) if len(non_nan) > 0 else 0.0,
                "min": float(non_nan.min()) if len(non_nan) > 0 else 0.0,
                "max": float(non_nan.max()) if len(non_nan) > 0 else 0.0,
                "count": len(values),
                "count_non_nan": len(non_nan),
            }

            # Handle zero std (constant feature)
            if stats[col]["std"] == 0 or np.isnan(stats[col]["std"]):
                stats[col]["std"] = 1.0

        self._stats = stats
        return stats

    def get_stat(self, feature: str, stat_name: str, default: float = 0.0) -> float:
        """
        Get a specific statistic for a feature.

        Args:
            feature: Feature name.
            stat_name: Statistic name ('mean', 'std', 'median', 'min', 'max').
            default: Default value if not found.

        Returns:
            The statistic value.
        """
        if feature not in self._stats:
            return default
        return self._stats[feature].get(stat_name, default)

    def get_mean(self, feature: str) -> float:
        """Get the mean for a feature."""
        return self.get_stat(feature, "mean", 0.0)

    def get_std(self, feature: str) -> float:
        """Get the std for a feature (returns 1.0 if not found or zero)."""
        std = self.get_stat(feature, "std", 1.0)
        return std if std > 0 else 1.0

    def save(self, path: str | Path) -> None:
        """
        Save statistics to JSON file.

        Args:
            path: Output file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as f:
            json.dump(self._stats, f, indent=2)

        print(f"Saved feature stats for {len(self._stats)} features to {path}")

    @classmethod
    def load(cls, path: str | Path) -> "FeatureStatsManager":
        """
        Load statistics from JSON file.

        Args:
            path: Input file path.

        Returns:
            FeatureStatsManager instance with loaded statistics.
        """
        path = Path(path)
        with open(path) as f:
            stats = json.load(f)

        print(f"Loaded feature stats for {len(stats)} features from {path}")
        return cls(stats=stats)

    def has_stats(self) -> bool:
        """Check if any statistics have been computed/loaded."""
        return len(self._stats) > 0

    def get_features_with_stats(self) -> List[str]:
        """Get list of features that have statistics."""
        return list(self._stats.keys())

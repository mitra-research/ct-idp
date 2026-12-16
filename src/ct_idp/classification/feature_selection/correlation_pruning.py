"""
Correlation-based feature pruning (Stage 0).

Removes redundant features that are highly correlated with each other.
This is an unsupervised step that runs before CV feature selection.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd


def compute_correlation_matrix(
    df: pd.DataFrame,
    feature_names: List[str],
) -> pd.DataFrame:
    """
    Compute pairwise Pearson correlation matrix for features.

    Args:
        df: DataFrame with features.
        feature_names: List of feature names to include.

    Returns:
        Correlation matrix as DataFrame.
    """
    # Get available features
    available = [f for f in feature_names if f in df.columns]
    if not available:
        return pd.DataFrame()

    # Extract feature values
    data = df[available].apply(pd.to_numeric, errors="coerce")

    # Compute correlation matrix
    corr = data.corr(method="pearson")

    return corr


def prune_correlated_features(
    feature_names: List[str],
    correlation_matrix: pd.DataFrame,
    threshold: float = 0.95,
) -> Tuple[List[str], List[Tuple[str, str, float]]]:
    """
    Prune features that are highly correlated.

    When two features have abs(correlation) > threshold, the later feature
    (in the original list order) is dropped.

    Args:
        feature_names: Original list of feature names (order matters).
        correlation_matrix: Correlation matrix from compute_correlation_matrix.
        threshold: Correlation threshold (default 0.95).

    Returns:
        Tuple of:
        - List of kept feature names (in original order)
        - List of dropped pairs: (kept_feature, dropped_feature, correlation)
    """
    if correlation_matrix.empty:
        return feature_names, []

    kept = []
    dropped_pairs = []

    for feature in feature_names:
        if feature not in correlation_matrix.index:
            # Feature not in correlation matrix (possibly all NaN) - keep it
            kept.append(feature)
            continue

        # Check if this feature is highly correlated with any already-kept feature
        should_drop = False
        for kept_feature in kept:
            if kept_feature not in correlation_matrix.columns:
                continue

            corr_value = correlation_matrix.loc[feature, kept_feature]
            if pd.notna(corr_value) and abs(corr_value) > threshold:
                # This feature is highly correlated with an earlier one - drop it
                dropped_pairs.append((kept_feature, feature, float(corr_value)))
                should_drop = True
                break

        if not should_drop:
            kept.append(feature)

    return kept, dropped_pairs


class CorrelationPruner:
    """
    Manages correlation-based feature pruning for all diseases.

    This is the main class used by the pipeline for Stage 0.
    """

    def __init__(self, threshold: float = 0.95):
        """
        Initialize the pruner.

        Args:
            threshold: Correlation threshold for pruning.
        """
        self.threshold = threshold
        self.results: Dict[str, Dict[str, Any]] = {}

    def prune_disease(
        self,
        disease: str,
        feature_names: List[str],
        features_df: pd.DataFrame,
    ) -> List[str]:
        """
        Prune features for a single disease.

        Args:
            disease: Disease name.
            feature_names: List of feature names for this disease.
            features_df: DataFrame with feature values.

        Returns:
            List of kept feature names.
        """
        # Compute correlation matrix
        corr_matrix = compute_correlation_matrix(features_df, feature_names)

        # Prune correlated features
        kept, dropped_pairs = prune_correlated_features(
            feature_names, corr_matrix, self.threshold
        )

        # Store results
        self.results[disease] = {
            "n_original": len(feature_names),
            "n_kept": len(kept),
            "n_dropped": len(feature_names) - len(kept),
            "dropped_pairs": [
                {"kept": k, "dropped": d, "correlation": c}
                for k, d, c in dropped_pairs
            ],
            "kept_features": kept,
        }

        return kept

    def get_pruned_config(
        self,
        disease_configs: Dict[str, Any],
        features_df: pd.DataFrame,
    ) -> Dict[str, Any]:
        """
        Generate pruned disease config for all diseases.

        Args:
            disease_configs: Original DISEASE_CONFIGS dictionary.
            features_df: DataFrame with feature values.

        Returns:
            New DISEASE_CONFIGS dictionary with pruned features.
        """
        pruned_configs = {}

        for disease, config in disease_configs.items():
            # Get all features for this disease
            all_features = list(config.scalar_features) + list(config.derived_features)

            # Prune
            kept = self.prune_disease(disease, all_features, features_df)

            # Separate back into scalar and derived
            scalar_kept = [f for f in kept if f in config.scalar_features]
            derived_kept = [f for f in kept if f in config.derived_features]

            pruned_configs[disease] = {
                "scalar_features": scalar_kept,
                "derived_features": derived_kept,
            }

        return pruned_configs

    def save_report(self, path: str | Path) -> None:
        """
        Save pruning report to JSON.

        Args:
            path: Output file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        report = {
            "threshold": self.threshold,
            "diseases": self.results,
        }

        with open(path, "w") as f:
            json.dump(report, f, indent=2)

        print(f"Saved correlation pruning report to {path}")

    def print_summary(self) -> None:
        """Print a summary of pruning results."""
        print("\n" + "=" * 60)
        print("Correlation Pruning Summary")
        print("=" * 60)
        print(f"Threshold: {self.threshold}")
        print("-" * 60)

        total_original = 0
        total_kept = 0

        for disease, result in self.results.items():
            total_original += result["n_original"]
            total_kept += result["n_kept"]
            if result["n_dropped"] > 0:
                print(
                    f"{disease}: {result['n_original']} -> {result['n_kept']} "
                    f"(-{result['n_dropped']})"
                )

        print("-" * 60)
        print(f"Total: {total_original} -> {total_kept} (-{total_original - total_kept})")
        print("=" * 60 + "\n")


def write_pruned_config_file(
    pruned_configs: Dict[str, Any],
    output_path: str | Path,
    header_comment: str = "",
) -> None:
    """
    Write pruned disease config to a Python file.

    Args:
        pruned_configs: Dictionary of disease -> {scalar_features, derived_features}.
        output_path: Output file path.
        header_comment: Optional comment to add at the top of the file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        '"""',
        header_comment or "Auto-generated pruned disease configuration.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "from dataclasses import dataclass, field",
        "from typing import Dict, List",
        "",
        "",
        "@dataclass(frozen=True)",
        "class DiseaseConfig:",
        '    """Scalar feature names used for prediction."""',
        "",
        "    scalar_features: List[str] = field(default_factory=list)",
        "    derived_features: List[str] = field(default_factory=list)",
        "",
        "",
        "DISEASE_CONFIGS: Dict[str, DiseaseConfig] = {",
    ]

    for disease, config in pruned_configs.items():
        scalar = config["scalar_features"]
        derived = config["derived_features"]

        lines.append(f'    "{disease}": DiseaseConfig(')
        lines.append("        scalar_features=[")
        for feat in scalar:
            lines.append(f'            "{feat}",')
        lines.append("        ],")
        lines.append("        derived_features=[")
        for feat in derived:
            lines.append(f'            "{feat}",')
        lines.append("        ],")
        lines.append("    ),")

    lines.append("}")
    lines.append("")
    lines.append("ALL_DISEASES = list(DISEASE_CONFIGS.keys())")
    lines.append("")

    with open(output_path, "w") as f:
        f.write("\n".join(lines))

    print(f"Wrote pruned config to {output_path}")

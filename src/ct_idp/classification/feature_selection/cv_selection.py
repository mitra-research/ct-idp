"""
Cross-validation based feature selection (Stage 1).

Uses elastic-net logistic regression with stratified K-fold CV to select
features that are consistently predictive across folds.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score

from ..preprocessing.normalization import build_feature_matrix
from ..data.stats import FeatureStatsManager


class CVFeatureSelector:
    """
    Cross-validation based feature selection using elastic-net.

    For each fold:
    1. Train elastic-net LR with grid search over C and l1_ratio
    2. Select hyperparams by validation AP (or AUC)
    3. Record features with non-zero coefficients

    Features selected in >= selection_freq_threshold folds are kept.
    """

    def __init__(
        self,
        n_splits: int = 5,
        selection_freq_threshold: float = 0.6,
        min_features: int = 3,
        C_grid: List[float] = None,
        l1_ratio_grid: List[float] = None,
        selection_metric: str = "val_ap",
        max_iter: int = 100000,
        tol: float = 1e-3,
        random_state: int = 25,
    ):
        """
        Initialize the CV feature selector.

        Args:
            n_splits: Number of CV folds.
            selection_freq_threshold: Minimum fraction of folds where feature must be selected.
            min_features: Minimum number of features to keep per disease.
            C_grid: Grid of regularization strengths to search.
            l1_ratio_grid: Grid of L1/L2 mix ratios to search.
            selection_metric: Metric for hyperparameter selection ('val_ap' or 'val_auc').
            max_iter: Maximum iterations for solver.
            tol: Convergence tolerance.
            random_state: Random seed for reproducibility.
        """
        self.n_splits = n_splits
        self.selection_freq_threshold = selection_freq_threshold
        self.min_features = min_features
        self.C_grid = C_grid or [0.001, 0.01, 0.1, 1.0]
        self.l1_ratio_grid = l1_ratio_grid or [0.1, 0.5, 0.9]
        self.selection_metric = selection_metric
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        # Results storage
        self.results: Dict[str, Dict[str, Any]] = {}

    def _train_and_evaluate(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        C: float,
        l1_ratio: float,
    ) -> Tuple[LogisticRegression, float, float]:
        """
        Train elastic-net LR and evaluate.

        Returns:
            Tuple of (model, val_ap, val_auc).
        """
        model = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            C=C,
            l1_ratio=l1_ratio,
            max_iter=self.max_iter,
            tol=self.tol,
            class_weight="balanced",
            random_state=self.random_state,
        )

        model.fit(X_train, y_train)

        # Get predictions
        y_prob = model.predict_proba(X_val)[:, 1]

        # Compute metrics
        val_ap = average_precision_score(y_val, y_prob)
        val_auc = roc_auc_score(y_val, y_prob)

        return model, val_ap, val_auc

    def _grid_search_fold(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> Tuple[LogisticRegression, Dict[str, Any]]:
        """
        Perform grid search for one fold.

        Returns:
            Tuple of (best_model, fold_results).
        """
        best_model = None
        best_score = -1
        best_params = {}
        all_results = []

        for C in self.C_grid:
            for l1_ratio in self.l1_ratio_grid:
                try:
                    model, val_ap, val_auc = self._train_and_evaluate(
                        X_train, y_train, X_val, y_val, C, l1_ratio
                    )

                    score = val_ap if self.selection_metric == "val_ap" else val_auc

                    all_results.append({
                        "C": C,
                        "l1_ratio": l1_ratio,
                        "val_ap": val_ap,
                        "val_auc": val_auc,
                    })

                    if score > best_score:
                        best_score = score
                        best_model = model
                        best_params = {"C": C, "l1_ratio": l1_ratio}

                except Exception as e:
                    # Skip failed configurations
                    continue

        fold_results = {
            "best_params": best_params,
            "best_score": best_score,
            "all_results": all_results,
        }

        return best_model, fold_results

    def select_features_for_disease(
        self,
        disease: str,
        feature_names: List[str],
        X: np.ndarray,
        y: np.ndarray,
        valid_mask: np.ndarray,
    ) -> List[str]:
        """
        Select features for a single disease using CV.

        Args:
            disease: Disease name.
            feature_names: List of feature names.
            X: Feature matrix (n_samples, n_features).
            y: Labels (n_samples,).
            valid_mask: Boolean mask for valid samples.

        Returns:
            List of selected feature names.
        """
        # Filter to valid samples with known labels
        keep_mask = valid_mask & (y != -1)
        X_valid = X[keep_mask]
        y_valid = y[keep_mask]

        # Check if we have enough samples
        n_pos = np.sum(y_valid == 1)
        n_neg = np.sum(y_valid == 0)

        if n_pos < self.n_splits or n_neg < self.n_splits:
            print(f"  {disease}: Insufficient samples (pos={n_pos}, neg={n_neg}), keeping all features")
            self.results[disease] = {
                "status": "insufficient_samples",
                "n_pos": int(n_pos),
                "n_neg": int(n_neg),
                "selected_features": feature_names,
            }
            return feature_names

        # Track feature selection across folds
        feature_selection_counts = Counter()
        fold_results = []

        # Stratified K-fold CV
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_valid, y_valid)):
            X_train, X_val = X_valid[train_idx], X_valid[val_idx]
            y_train, y_val = y_valid[train_idx], y_valid[val_idx]

            # Grid search for this fold
            best_model, fold_result = self._grid_search_fold(X_train, y_train, X_val, y_val)

            if best_model is None:
                continue

            # Get selected features (non-zero coefficients)
            coef = best_model.coef_[0]
            selected_idx = np.where(np.abs(coef) > 1e-10)[0]
            selected = [feature_names[i] for i in selected_idx]

            for feat in selected:
                feature_selection_counts[feat] += 1

            fold_result["n_selected"] = len(selected)
            fold_result["selected_features"] = selected
            fold_results.append(fold_result)

        # Select features based on frequency threshold
        freq_threshold = int(np.ceil(self.selection_freq_threshold * self.n_splits))

        # Sort by frequency (descending) and keep those above threshold
        feature_freqs = {
            feat: count / self.n_splits
            for feat, count in feature_selection_counts.items()
        }

        selected_features = [
            feat for feat in feature_names
            if feature_freqs.get(feat, 0) >= self.selection_freq_threshold
        ]

        # Ensure minimum number of features
        if len(selected_features) < self.min_features:
            # Take top features by frequency
            sorted_features = sorted(
                feature_names,
                key=lambda f: feature_freqs.get(f, 0),
                reverse=True
            )
            selected_features = sorted_features[:self.min_features]

        # Store results
        self.results[disease] = {
            "status": "success",
            "n_original": len(feature_names),
            "n_selected": len(selected_features),
            "n_pos": int(n_pos),
            "n_neg": int(n_neg),
            "feature_frequencies": feature_freqs,
            "selected_features": selected_features,
            "fold_results": fold_results,
        }

        return selected_features

    def save_report(self, path: str | Path) -> None:
        """Save selection report to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        report = {
            "config": {
                "n_splits": self.n_splits,
                "selection_freq_threshold": self.selection_freq_threshold,
                "min_features": self.min_features,
                "C_grid": self.C_grid,
                "l1_ratio_grid": self.l1_ratio_grid,
                "selection_metric": self.selection_metric,
            },
            "diseases": self.results,
        }

        with open(path, "w") as f:
            json.dump(report, f, indent=2)

        print(f"Saved CV selection report to {path}")

    def print_summary(self) -> None:
        """Print a summary of selection results."""
        print("\n" + "=" * 60)
        print("CV Feature Selection Summary")
        print("=" * 60)
        print(f"Folds: {self.n_splits}")
        print(f"Selection threshold: {self.selection_freq_threshold}")
        print("-" * 60)

        total_original = 0
        total_selected = 0

        for disease, result in self.results.items():
            if result["status"] == "success":
                total_original += result["n_original"]
                total_selected += result["n_selected"]
                print(
                    f"{disease}: {result['n_original']} -> {result['n_selected']} "
                    f"(pos={result['n_pos']}, neg={result['n_neg']})"
                )
            else:
                print(f"{disease}: {result['status']}")

        print("-" * 60)
        print(f"Total: {total_original} -> {total_selected}")
        print("=" * 60 + "\n")

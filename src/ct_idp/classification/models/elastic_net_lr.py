"""
Elastic-net logistic regression model training and evaluation (Stage 2).

Trains the final model on the full dev set and evaluates on test set.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    roc_curve,
)


class ElasticNetTrainer:
    """
    Trains elastic-net logistic regression models for disease prediction.

    This is the final training stage (Stage 2) that:
    1. Trains on the full dev set (train + val)
    2. Evaluates on the held-out test set
    3. Saves model weights for inference
    """

    def __init__(
        self,
        C: float = 0.1,
        l1_ratio: float = 0.5,
        max_iter: int = 100000,
        tol: float = 1e-3,
        random_state: int = 25,
    ):
        """
        Initialize the trainer.

        Args:
            C: Regularization strength (inverse).
            l1_ratio: L1/L2 mix ratio (0=Ridge, 1=Lasso).
            max_iter: Maximum iterations for solver.
            tol: Convergence tolerance.
            random_state: Random seed for reproducibility.
        """
        self.C = C
        self.l1_ratio = l1_ratio
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        # Results storage
        self.models: Dict[str, LogisticRegression] = {}
        self.results: Dict[str, Dict[str, Any]] = {}

    def train_disease(
        self,
        disease: str,
        feature_names: List[str],
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Train model for a single disease and evaluate.

        Args:
            disease: Disease name.
            feature_names: List of feature names.
            X_train: Training feature matrix.
            y_train: Training labels.
            X_test: Optional test feature matrix.
            y_test: Optional test labels.

        Returns:
            Dictionary with training and evaluation results.
        """
        # Filter to valid samples (label != -1)
        train_mask = y_train != -1
        X_train_valid = X_train[train_mask]
        y_train_valid = y_train[train_mask]

        n_pos = np.sum(y_train_valid == 1)
        n_neg = np.sum(y_train_valid == 0)

        if n_pos < 2 or n_neg < 2:
            result = {
                "status": "insufficient_samples",
                "n_train_pos": int(n_pos),
                "n_train_neg": int(n_neg),
            }
            self.results[disease] = result
            return result

        # Train model
        model = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            C=self.C,
            l1_ratio=self.l1_ratio,
            max_iter=self.max_iter,
            tol=self.tol,
            class_weight="balanced",
            random_state=self.random_state,
        )

        model.fit(X_train_valid, y_train_valid)
        self.models[disease] = model

        # Get model info
        coef = model.coef_[0]
        bias = model.intercept_[0]
        n_nonzero = np.sum(np.abs(coef) > 1e-10)

        result = {
            "status": "success",
            "n_train_pos": int(n_pos),
            "n_train_neg": int(n_neg),
            "n_features": len(feature_names),
            "n_nonzero_coef": int(n_nonzero),
            "feature_names": feature_names,
            "weights": coef.tolist(),
            "bias": float(bias),
            "hyperparams": {
                "C": self.C,
                "l1_ratio": self.l1_ratio,
            },
        }

        # Evaluate on training set
        y_train_prob = model.predict_proba(X_train_valid)[:, 1]
        result["train_ap"] = float(average_precision_score(y_train_valid, y_train_prob))
        result["train_auc"] = float(roc_auc_score(y_train_valid, y_train_prob))

        # Evaluate on test set if provided
        if X_test is not None and y_test is not None:
            test_mask = y_test != -1
            X_test_valid = X_test[test_mask]
            y_test_valid = y_test[test_mask]

            n_test_pos = np.sum(y_test_valid == 1)
            n_test_neg = np.sum(y_test_valid == 0)

            result["n_test_pos"] = int(n_test_pos)
            result["n_test_neg"] = int(n_test_neg)

            if n_test_pos > 0 and n_test_neg > 0:
                y_test_prob = model.predict_proba(X_test_valid)[:, 1]
                result["test_ap"] = float(average_precision_score(y_test_valid, y_test_prob))
                result["test_auc"] = float(roc_auc_score(y_test_valid, y_test_prob))
            else:
                result["test_ap"] = None
                result["test_auc"] = None

        self.results[disease] = result
        return result

    def predict(
        self,
        disease: str,
        X: np.ndarray,
    ) -> np.ndarray:
        """
        Get predictions for a disease.

        Args:
            disease: Disease name.
            X: Feature matrix.

        Returns:
            Predicted probabilities.
        """
        if disease not in self.models:
            raise ValueError(f"No trained model for disease: {disease}")

        return self.models[disease].predict_proba(X)[:, 1]

    def save_weights(self, path: str | Path) -> None:
        """
        Save model weights to JSON.

        Args:
            path: Output file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        weights = {}
        for disease, result in self.results.items():
            if result.get("status") == "success":
                weights[disease] = {
                    "feature_names": result["feature_names"],
                    "weights": result["weights"],
                    "bias": result["bias"],
                }

        with open(path, "w") as f:
            json.dump(weights, f, indent=2)

        print(f"Saved model weights to {path}")

    def save_results(self, path: str | Path) -> None:
        """
        Save full results to JSON.

        Args:
            path: Output file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as f:
            json.dump(self.results, f, indent=2)

        print(f"Saved results to {path}")

    def print_summary(self) -> None:
        """Print a summary of training results."""
        print("\n" + "=" * 70)
        print("Final Model Training Summary")
        print("=" * 70)
        print(f"{'Disease':<30} {'Train AP':<10} {'Test AP':<10} {'Test AUC':<10} {'#Feat':<6}")
        print("-" * 70)

        for disease, result in self.results.items():
            if result.get("status") == "success":
                train_ap = f"{result['train_ap']:.3f}"
                test_ap = f"{result.get('test_ap', 0):.3f}" if result.get('test_ap') else "N/A"
                test_auc = f"{result.get('test_auc', 0):.3f}" if result.get('test_auc') else "N/A"
                n_feat = result['n_nonzero_coef']
                print(f"{disease:<30} {train_ap:<10} {test_ap:<10} {test_auc:<10} {n_feat:<6}")
            else:
                print(f"{disease:<30} {result['status']}")

        print("=" * 70 + "\n")


def load_weights(path: str | Path) -> Dict[str, Dict[str, Any]]:
    """
    Load model weights from JSON.

    Args:
        path: Input file path.

    Returns:
        Dictionary mapping disease -> {feature_names, weights, bias}.
    """
    with open(path) as f:
        return json.load(f)


def predict_from_weights(
    weights: Dict[str, Any],
    X: np.ndarray,
) -> np.ndarray:
    """
    Make predictions using loaded weights (no sklearn model needed).

    Args:
        weights: Dictionary with 'weights' and 'bias' keys.
        X: Feature matrix (must match feature order in weights).

    Returns:
        Predicted probabilities.
    """
    w = np.array(weights["weights"])
    b = weights["bias"]

    # Logistic function: 1 / (1 + exp(-(X @ w + b)))
    logits = X @ w + b
    probs = 1 / (1 + np.exp(-logits))

    return probs

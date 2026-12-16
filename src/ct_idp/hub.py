"""
MITRA & HuggingFace Hub interface for CT-IDP sparse interpretable disease models.

Supports loading published linear phenotype models (`model_weights.json` + `feature_stats.json`)
either from a local release directory or directly from HuggingFace Hub (`lavsendahal/ct-idp`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

DEFAULT_HF_REPO = "lavsendahal/ct-idp"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


class CTIDPClassifier:
    """Interpretable 30-disease CT-IDP classifier with per-feature log-odds attribution."""

    def __init__(
        self,
        model_weights: Dict[str, Dict[str, Any]],
        feature_stats: Dict[str, Dict[str, float]],
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model_weights = model_weights
        self.feature_stats = feature_stats
        self.config = config or {}
        self.diseases: List[str] = [
            d for d, spec in model_weights.items()
            if isinstance(spec, dict) and "feature_names" in spec and "weights" in spec
        ]

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: Union[str, Path] = DEFAULT_HF_REPO,
        variant: str = "merlin-30d-v2",
        token: Optional[str] = None,
    ) -> "CTIDPClassifier":
        import os

        if str(repo_or_dir) == DEFAULT_HF_REPO and os.environ.get("CT_IDP_RELEASE_DIR"):
            env_dir = Path(os.environ["CT_IDP_RELEASE_DIR"])
            if env_dir.is_dir():
                repo_or_dir = env_dir
        p = Path(repo_or_dir)
        if p.is_dir():
            sub = p / variant if (p / variant / "model_weights.json").exists() else p
            weights_path = sub / "model_weights.json"
            stats_path = sub / "feature_stats.json"
            cfg_path = sub / "config.json"
        else:
            from huggingface_hub import hf_hub_download

            repo_id = str(repo_or_dir)
            weights_path = Path(hf_hub_download(repo_id=repo_id, filename=f"{variant}/model_weights.json", token=token))
            stats_path = Path(hf_hub_download(repo_id=repo_id, filename=f"{variant}/feature_stats.json", token=token))
            try:
                cfg_path = Path(hf_hub_download(repo_id=repo_id, filename=f"{variant}/config.json", token=token))
            except Exception:
                cfg_path = Path("/nonexistent_config.json")

        model_weights = json.loads(weights_path.read_text())
        feature_stats = json.loads(stats_path.read_text())
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {"variant": variant}
        return cls(model_weights=model_weights, feature_stats=feature_stats, config=cfg)

    def normalize_dataframe(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Z-score normalize using MERLIN training statistics and mean-impute (z = 0.0) missing values."""
        cols: Dict[str, Any] = {}
        for col, st in self.feature_stats.items():
            mean = float(st.get("mean", 0.0))
            std = float(st.get("std", 1.0))
            if col in features_df.columns:
                vals = pd.to_numeric(features_df[col], errors="coerce")
                z = (vals - mean) / std if std > 0 else pd.Series(0.0, index=features_df.index)
                cols[col] = z.fillna(0.0)
            else:
                cols[col] = 0.0
        return pd.DataFrame(cols, index=features_df.index)

    def predict_proba(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Predict calibrated probabilities [N, D] across all modeled diseases."""
        z_df = self.normalize_dataframe(features_df)
        out: Dict[str, np.ndarray] = {}
        for disease in self.diseases:
            spec = self.model_weights[disease]
            fnames = spec["feature_names"]
            w = np.asarray(spec["weights"], dtype=np.float64)
            b = float(spec.get("bias", 0.0))
            x = np.column_stack([
                z_df[f].to_numpy(dtype=np.float64) if f in z_df.columns else np.zeros(len(features_df))
                for f in fnames
            ])
            logits = x @ w + b
            out[disease] = _sigmoid(logits)
        return pd.DataFrame(out, index=features_df.index)

    def explain_case(self, features_row: Union[pd.Series, Dict[str, float]], disease: str, top_k: int = 5) -> Dict[str, Any]:
        """Return exact additive log-odds contribution of each CT-IDP feature for one patient & disease."""
        if disease not in self.model_weights:
            raise KeyError(f"Unknown disease '{disease}'. Available: {self.diseases}")
        df1 = pd.DataFrame([dict(features_row)])
        z_df = self.normalize_dataframe(df1)
        spec = self.model_weights[disease]
        fnames = spec["feature_names"]
        w = np.asarray(spec["weights"], dtype=np.float64)
        b = float(spec.get("bias", 0.0))

        contribs = []
        logit = b
        for fname, wi in zip(fnames, w):
            zi = float(z_df[fname].iloc[0]) if fname in z_df.columns else 0.0
            ci = float(zi * wi)
            logit += ci
            contribs.append({
                "feature": fname,
                "raw_value": None if fname not in df1.columns or pd.isna(df1[fname].iloc[0]) else float(df1[fname].iloc[0]),
                "z_score": round(zi, 4),
                "weight": round(float(wi), 4),
                "log_odds_contrib": round(ci, 4),
            })
        contribs.sort(key=lambda r: abs(r["log_odds_contrib"]), reverse=True)
        prob = float(1.0 / (1.0 + math.exp(-max(min(logit, 60.0), -60.0))))
        return {
            "disease": disease,
            "probability": round(prob, 4),
            "logit": round(logit, 4),
            "bias": round(b, 4),
            "top_contributors": contribs[:top_k],
        }

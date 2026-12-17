"""
MITRA & HuggingFace Hub interface for CT-IDP sparse interpretable disease models.

Supports loading published linear phenotype models (`model_weights.json` + `feature_stats.json`):
  1. Offline out-of-the-box from bundled `ct_idp/artifacts/<variant>/` (default when `repo_or_dir=None`),
  2. From a local release directory (`repo_or_dir="/path/to/bundle"` or `CT_IDP_RELEASE_DIR`), or
  3. Directly from HuggingFace Hub (`repo_or_dir="mitra-research/ct-idp"` or `"mitra-research/ct-idp"`).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

DEFAULT_HF_REPO = "mitra-research/ct-idp"
BUNDLED_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


class CTIDPClassifier:
    """Interpretable 22-finding CT-IDP classifier with exact per-feature log-odds attribution."""

    def __init__(
        self,
        model_weights: Dict[str, Dict[str, Any]],
        feature_stats: Dict[str, Dict[str, float]],
        config: Optional[Dict[str, Any]] = None,
        source_location: str = "in-memory",
    ) -> None:
        self.model_weights = model_weights
        self.feature_stats = feature_stats
        self.config = config or {}
        self.source_location = source_location
        self.diseases: List[str] = [
            d for d, spec in model_weights.items()
            if isinstance(spec, dict) and "feature_names" in spec and "weights" in spec
        ]
        self.required_features: List[str] = sorted(
            {
                f
                for d in self.diseases
                for f in model_weights[d]["feature_names"]
            }
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: Optional[Union[str, Path]] = None,
        variant: str = "merlin-22d-v2",
        token: Optional[str] = None,
    ) -> "CTIDPClassifier":
        if variant == "merlin-30d-v2":
            variant = "merlin-22d-v2"
        if repo_or_dir is None:
            env_dir = os.environ.get("CT_IDP_RELEASE_DIR")
            if env_dir and Path(env_dir).is_dir():
                repo_or_dir = Path(env_dir)
            elif (BUNDLED_ARTIFACTS_DIR / variant / "model_weights.json").exists():
                repo_or_dir = BUNDLED_ARTIFACTS_DIR
            else:
                repo_or_dir = DEFAULT_HF_REPO
        elif str(repo_or_dir) in {DEFAULT_HF_REPO, "mitra-research/ct-idp"}:
            env_dir = os.environ.get("CT_IDP_RELEASE_DIR")
            if env_dir and Path(env_dir).is_dir():
                repo_or_dir = Path(env_dir)
            elif (BUNDLED_ARTIFACTS_DIR / variant / "model_weights.json").exists() and not os.environ.get("CT_IDP_FORCE_HF_DOWNLOAD"):
                repo_or_dir = BUNDLED_ARTIFACTS_DIR

        p = Path(repo_or_dir)
        if p.is_dir():
            sub = p / variant if (p / variant / "model_weights.json").exists() else p
            weights_path = sub / "model_weights.json"
            stats_path = sub / "feature_stats.json"
            cfg_path = sub / "config.json"
            src_loc = str(sub.resolve())
        else:
            from huggingface_hub import hf_hub_download

            repo_id = str(repo_or_dir)
            weights_path = Path(hf_hub_download(repo_id=repo_id, filename=f"{variant}/model_weights.json", token=token))
            stats_path = Path(hf_hub_download(repo_id=repo_id, filename=f"{variant}/feature_stats.json", token=token))
            try:
                cfg_path = Path(hf_hub_download(repo_id=repo_id, filename=f"{variant}/config.json", token=token))
            except Exception:
                cfg_path = Path("/nonexistent_config.json")
            src_loc = f"hf://{repo_id}/{variant}"

        model_weights = json.loads(weights_path.read_text(encoding="utf-8"))
        feature_stats = json.loads(stats_path.read_text(encoding="utf-8"))
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {"variant": variant}
        return cls(
            model_weights=model_weights,
            feature_stats=feature_stats,
            config=cfg,
            source_location=src_loc,
        )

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
                cols[col] = np.zeros(len(features_df), dtype=np.float64)
        return pd.DataFrame(cols, index=features_df.index)

    def predict_proba(self, features_df: pd.DataFrame, diseases: Optional[List[str]] = None) -> pd.DataFrame:
        """Predict calibrated probabilities [N, D] across modeled diseases."""
        target_diseases = diseases if diseases is not None else self.diseases
        z_df = self.normalize_dataframe(features_df)
        out: Dict[str, np.ndarray] = {}
        for disease in target_diseases:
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

    def explain_case(
        self,
        features_row: Union[pd.Series, Dict[str, Any]],
        disease: str,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Return exact additive log-odds contribution of each CT-IDP feature for one patient & disease."""
        if disease not in self.model_weights:
            raise KeyError(f"Unknown disease '{disease}'. Available: {self.diseases}")
        row_dict = dict(features_row)
        df1 = pd.DataFrame([row_dict])
        z_df = self.normalize_dataframe(df1)
        spec = self.model_weights[disease]
        fnames = spec["feature_names"]
        w = np.asarray(spec["weights"], dtype=np.float64)
        b = float(spec.get("bias", 0.0))

        contribs = []
        logit = b
        n_nonzero = 0
        for fname, wi in zip(fnames, w):
            wi_f = float(wi)
            if abs(wi_f) > 0.0:
                n_nonzero += 1
            raw_present = fname in df1.columns and pd.notna(df1[fname].iloc[0])
            raw_val = float(df1[fname].iloc[0]) if raw_present else None
            st = self.feature_stats.get(fname, {})
            zi = float(z_df[fname].iloc[0]) if fname in z_df.columns else 0.0
            ci = float(zi * wi_f)
            logit += ci
            if abs(wi_f) > 0.0:
                contribs.append({
                    "feature": fname,
                    "raw_value": None if raw_val is None else round(raw_val, 6),
                    "train_mean": round(float(st.get("mean", 0.0)), 6),
                    "train_std": round(float(st.get("std", 1.0)), 6),
                    "z_score": round(zi, 6),
                    "weight": round(wi_f, 6),
                    "log_odds_contrib": round(ci, 6),
                    "imputed": not raw_present,
                })
        contribs.sort(key=lambda r: abs(r["log_odds_contrib"]), reverse=True)
        prob = float(1.0 / (1.0 + math.exp(-max(min(logit, 60.0), -60.0))))
        return {
            "disease": disease,
            "probability": round(prob, 6),
            "logit": round(logit, 6),
            "bias": round(b, 6),
            "n_selected_features": len(fnames),
            "n_nonzero_features": n_nonzero,
            "top_contributors": contribs[:top_k] if top_k > 0 else contribs,
        }

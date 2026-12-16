"""
Genuine Scientific Result Recomputation Module for CT-IDP Live Paper.

All functions in this module compute numerical results directly from authorized underlying
artifacts (trained weights, feature matrices, frozen predictions, and reference labels) —
never returning hardcoded manuscript numbers as newly computed results.

Each returned dictionary explicitly distinguishes `computation_kind`:
  - `"live_model_inference_and_evaluation"`: executes `CTIDPClassifier.predict_proba` on features, then evaluates vs labels.
  - `"frozen_prediction_metric_recomputation"`: evaluates archived prediction probabilities vs labels.
  - `"trained_parameter_structural_analysis"`: analyzes trained weights & normalization statistics directly.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .hub import CTIDPClassifier
from .inference import AMOS_8_DISEASES, DISPLAY_NAMES, MANUSCRIPT_22_DISEASES, MANUSCRIPT_PILLARS

OFFICIAL_MERLIN_TEST_SPLIT_SHA256 = "65c040c828c0008f6902496e30da63a9588a62cc2cd6eef6d0a89fce495c84b2"


def _bootstrap_binary_metrics(
    y: np.ndarray,
    scores: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Optional[Dict[str, Any]]:
    """
    Exact case-level percentile bootstrap matching `table_overall_performance.py`
    (2,000 resamples, seed=42, skipping single-class bootstrap draws).
    """
    y_arr = np.asarray(y, dtype=np.float64)
    s_arr = np.asarray(scores, dtype=np.float64)
    ok = np.isfinite(y_arr) & np.isfinite(s_arr) & np.isin(y_arr, [0.0, 1.0])
    y_v, s_v = y_arr[ok], s_arr[ok]
    n_pos = int(np.sum(y_v == 1.0))
    n_neg = int(np.sum(y_v == 0.0))
    if n_pos < 3 or n_neg < 3:
        return None

    auc_obs = float(roc_auc_score(y_v, s_v))
    ap_obs = float(average_precision_score(y_v, s_v))
    if n_boot <= 0:
        return {
            "n_evaluable": int(len(y_v)),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "auroc": round(auc_obs, 6),
            "auroc_ci95": None,
            "ap": round(ap_obs, 6),
            "ap_ci95": None,
        }

    rng = np.random.default_rng(seed)
    aucs: List[float] = []
    aps: List[float] = []
    n_cases = len(y_v)
    for _ in range(n_boot):
        idx = rng.integers(0, n_cases, n_cases)
        yb, sb = y_v[idx], s_v[idx]
        pos_b = np.sum(yb == 1.0)
        if pos_b == 0 or pos_b == n_cases:
            continue
        aucs.append(float(roc_auc_score(yb, sb)))
        aps.append(float(average_precision_score(yb, sb)))

    auc_lo, auc_hi = (np.percentile(aucs, [2.5, 97.5]) if len(aucs) >= 50 else (np.nan, np.nan))
    ap_lo, ap_hi = (np.percentile(aps, [2.5, 97.5]) if len(aps) >= 50 else (np.nan, np.nan))
    return {
        "n_evaluable": int(n_cases),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auroc": round(auc_obs, 6),
        "auroc_ci95": [round(float(auc_lo), 6), round(float(auc_hi), 6)],
        "ap": round(ap_obs, 6),
        "ap_ci95": [round(float(ap_lo), 6), round(float(ap_hi), 6)],
    }


def _bootstrap_macro_metrics(
    per_disease_arrays: Dict[str, Tuple[np.ndarray, np.ndarray]],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Exact unweighted macro-average AUROC and AP + case-level bootstrap CIs
    matching `boot_macro_metrics` in `table_overall_performance.py`.
    """
    point_aucs = [float(roc_auc_score(y, s)) for y, s in per_disease_arrays.values()]
    point_aps = [float(average_precision_score(y, s)) for y, s in per_disease_arrays.values()]
    macro_auc = float(np.mean(point_aucs))
    macro_ap = float(np.mean(point_aps))

    if n_boot <= 0:
        return {
            "n_diseases": len(per_disease_arrays),
            "macro_auroc": round(macro_auc, 6),
            "macro_auroc_ci95": None,
            "macro_ap": round(macro_ap, 6),
            "macro_ap_ci95": None,
        }

    rng = np.random.default_rng(seed)
    boot_macro_aucs: List[float] = []
    boot_macro_aps: List[float] = []
    for _ in range(n_boot):
        iter_aucs: List[float] = []
        iter_aps: List[float] = []
        for y, s in per_disease_arrays.values():
            n_c = len(y)
            idx = rng.integers(0, n_c, n_c)
            yb, sb = y[idx], s[idx]
            pos_b = np.sum(yb == 1.0)
            if pos_b == 0 or pos_b == n_c:
                continue
            iter_aucs.append(float(roc_auc_score(yb, sb)))
            iter_aps.append(float(average_precision_score(yb, sb)))
        if len(iter_aucs) >= max(1, len(per_disease_arrays) // 2):
            boot_macro_aucs.append(float(np.mean(iter_aucs)))
            boot_macro_aps.append(float(np.mean(iter_aps)))

    auc_lo, auc_hi = np.percentile(boot_macro_aucs, [2.5, 97.5])
    ap_lo, ap_hi = np.percentile(boot_macro_aps, [2.5, 97.5])
    return {
        "n_diseases": len(per_disease_arrays),
        "macro_auroc": round(macro_auc, 6),
        "macro_auroc_ci95": [round(float(auc_lo), 6), round(float(auc_hi), 6)],
        "macro_ap": round(macro_ap, 6),
        "macro_ap_ci95": [round(float(ap_lo), 6), round(float(ap_hi), 6)],
    }


def _load_table_indexed(path: Union[str, Path]) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Artifact file not found: {p}")
    df = pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)
    id_col = "case_id" if "case_id" in df.columns else ("study id" if "study id" in df.columns else df.columns[0])
    df[id_col] = df[id_col].astype(str).str.replace(".nii.gz", "", regex=False)
    return df.set_index(id_col)


def recompute_cohort_evaluation(
    labels_path: Union[str, Path],
    features_path: Optional[Union[str, Path]] = None,
    predictions_path: Optional[Union[str, Path]] = None,
    diseases: Optional[Sequence[str]] = None,
    split_ids_path: Optional[Union[str, Path]] = None,
    expected_split_sha256: Optional[str] = None,
    model_source: Optional[Union[str, Path]] = None,
    variant: str = "merlin-30d-v2",
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Genuinely recompute CT-IDP cohort discrimination (per-finding & macro AUROC and AP + 95% CIs)
    either by running live model inference on `features_path` (`live_model_inference_and_evaluation`)
    or from archived prediction probabilities `predictions_path` (`frozen_prediction_metric_recomputation`).
    """
    if (features_path is None) == (predictions_path is None):
        raise ValueError("Provide exactly one of `features_path` (live inference) or `predictions_path` (frozen scores).")

    labels_df = _load_table_indexed(labels_path)
    split_sha: Optional[str] = None
    if split_ids_path is not None:
        sp = Path(split_ids_path)
        split_sha = hashlib.sha256(sp.read_bytes()).hexdigest()
        if expected_split_sha256 and split_sha != expected_split_sha256:
            raise ValueError(f"Split SHA-256 mismatch: got {split_sha}, expected {expected_split_sha256}")
        target_ids = [line.strip() for line in sp.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        target_ids = list(labels_df.index)

    if features_path is not None:
        feats_df = _load_table_indexed(features_path)
        common_ids = [cid for cid in target_ids if cid in feats_df.index and cid in labels_df.index]
        clf = CTIDPClassifier.from_pretrained(repo_or_dir=model_source, variant=variant)
        disease_list = list(diseases) if diseases is not None else list(clf.diseases)
        probs_df = clf.predict_proba(feats_df.loc[common_ids], diseases=disease_list)
        comp_kind = "live_model_inference_and_evaluation"
    else:
        preds_df = _load_table_indexed(predictions_path)  # type: ignore[arg-type]
        common_ids = [cid for cid in target_ids if cid in preds_df.index and cid in labels_df.index]
        # Support both `<disease>` and `<disease>_prob` column naming
        col_map = {c[:-5]: c for c in preds_df.columns if c.endswith("_prob")}
        disease_list = list(diseases) if diseases is not None else [d for d in MANUSCRIPT_22_DISEASES if d in preds_df.columns or d in col_map]
        probs_df = pd.DataFrame(
            {d: preds_df.loc[common_ids, col_map.get(d, d)] for d in disease_list if (d in preds_df.columns or d in col_map)},
            index=common_ids,
        )
        comp_kind = "frozen_prediction_metric_recomputation"

    per_disease: Dict[str, Any] = {}
    valid_arrays: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for d in disease_list:
        if d not in labels_df.columns or d not in probs_df.columns:
            continue
        y = pd.to_numeric(labels_df.loc[common_ids, d], errors="coerce").to_numpy(dtype=np.float64)
        s = pd.to_numeric(probs_df.loc[common_ids, d], errors="coerce").to_numpy(dtype=np.float64)
        ok = np.isfinite(y) & np.isfinite(s) & np.isin(y, [0.0, 1.0])
        m = _bootstrap_binary_metrics(y, s, n_boot=n_boot, seed=seed)
        if m is not None:
            m["display_name"] = DISPLAY_NAMES.get(d, d)
            per_disease[d] = m
            valid_arrays[d] = (y[ok], s[ok])

    macro = _bootstrap_macro_metrics(valid_arrays, n_boot=n_boot, seed=seed)
    return {
        "computation_kind": comp_kind,
        "n_cases_evaluated": len(common_ids),
        "split_sha256": split_sha,
        "bootstrap_resamples": n_boot,
        "bootstrap_seed": seed,
        "macro_summary": macro,
        "per_disease": per_disease,
    }


def recompute_amos_renal_cyst_stratification(
    features_path: Union[str, Path],
    labels_path: Union[str, Path],
    thresholds_cc: Sequence[float] = (0.0, 0.5, 1.0, 2.0, 5.0),
    model_source: Optional[Union[str, Path]] = None,
    variant: str = "merlin-30d-v2",
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Genuinely recompute Manuscript Figure 3D / AMOS Renal-Cyst Volume-Stratified Discrimination
    from AMOS features (`cyst_left_volume_cc`, `cyst_right_volume_cc`) + harmonized labels + live CT-IDP inference.

    Methodology (matching manuscript Figure 3D & `amos_renal_cyst_audit.py`):
      - Bilateral recorded cyst burden = `cyst_left_volume_cc + cyst_right_volume_cc` (cm³).
      - Retains all 709 reference-negative examinations (`renal_cyst == 0`) at every cutoff,
        and retains reference-positive examinations (`renal_cyst == 1`) with bilateral volume >= threshold
        (for threshold 0.0, retains all 398 reference-positive examinations).
    """
    feats_df = _load_table_indexed(features_path)
    labels_df = _load_table_indexed(labels_path)
    common_ids = [cid for cid in labels_df.index if cid in feats_df.index]

    clf = CTIDPClassifier.from_pretrained(repo_or_dir=model_source, variant=variant)
    probs = clf.predict_proba(feats_df.loc[common_ids], diseases=["renal_cyst"])["renal_cyst"].to_numpy(dtype=np.float64)
    y = pd.to_numeric(labels_df.loc[common_ids, "renal_cyst"], errors="coerce").to_numpy(dtype=np.float64)

    bilateral_cc = (
        pd.to_numeric(feats_df.loc[common_ids, "cyst_left_volume_cc"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        + pd.to_numeric(feats_df.loc[common_ids, "cyst_right_volume_cc"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    )

    pos_mask = y == 1.0
    neg_mask = y == 0.0
    n_pos_total = int(np.sum(pos_mask))
    n_pos_zero_vol = int(np.sum(pos_mask & (bilateral_cc == 0.0)))
    n_pos_lt_0p5 = int(np.sum(pos_mask & (bilateral_cc < 0.5)))
    n_pos_lt_2p0 = int(np.sum(pos_mask & (bilateral_cc < 2.0)))

    strata: List[Dict[str, Any]] = []
    for thr in thresholds_cc:
        keep = neg_mask | (pos_mask & (bilateral_cc >= float(thr))) if thr > 0.0 else (neg_mask | pos_mask)
        m = _bootstrap_binary_metrics(y[keep], probs[keep], n_boot=n_boot, seed=seed)
        if m is not None:
            m["min_bilateral_cyst_volume_cc"] = float(thr)
            strata.append(m)

    return {
        "computation_kind": "live_model_inference_and_evaluation",
        "analysis_type": "descriptive_model_input_stratified_subgroup_audit",
        "n_cases_total": len(common_ids),
        "n_reference_positive_total": n_pos_total,
        "n_reference_negative_total": int(np.sum(neg_mask)),
        "n_positive_zero_recorded_volume": n_pos_zero_vol,
        "n_positive_lt_0p5_cc": n_pos_lt_0p5,
        "n_positive_lt_2p0_cc": n_pos_lt_2p0,
        "strata": strata,
        "caveat": (
            "Descriptive subgroup analysis conditioned on a CT-IDP input feature (bilateral segmented cyst volume); "
            "zero recorded volume may also reflect absent or unsegmented cysts rather than a biological detection floor."
        ),
    }


def recompute_merlin_phenotype_stratified_table(
    features_path: Union[str, Path],
    labels_path: Union[str, Path],
    split_ids_path: Union[str, Path],
    model_source: Optional[Union[str, Path]] = None,
    variant: str = "merlin-30d-v2",
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Genuinely recompute key Manuscript Table S7 phenotype-stratified MERLIN test subgroups
    (gallstones, hepatic_steatosis, abdominal_aortic_aneurysm, renal_cyst, hepatomegaly, splenomegaly).
    """
    sp = Path(split_ids_path)
    split_sha = hashlib.sha256(sp.read_bytes()).hexdigest()
    test_ids = [line.strip() for line in sp.read_text(encoding="utf-8").splitlines() if line.strip()]

    feats_df = _load_table_indexed(features_path)
    labels_df = _load_table_indexed(labels_path)
    common = [cid for cid in test_ids if cid in feats_df.index and cid in labels_df.index]

    target_diseases = [
        "gallstones",
        "hepatic_steatosis",
        "abdominal_aortic_aneurysm",
        "renal_cyst",
        "hepatomegaly",
        "splenomegaly",
    ]
    clf = CTIDPClassifier.from_pretrained(repo_or_dir=model_source, variant=variant)
    probs_df = clf.predict_proba(feats_df.loc[common], diseases=target_diseases)
    f_sub = feats_df.loc[common]
    l_sub = labels_df.loc[common]

    max_side_cyst = np.maximum(
        pd.to_numeric(f_sub["cyst_left_volume_cc"], errors="coerce").fillna(0.0),
        pd.to_numeric(f_sub["cyst_right_volume_cc"], errors="coerce").fillna(0.0),
    )

    specs: List[Tuple[str, str, Callable[[pd.Series, pd.DataFrame], pd.Series]]] = [
        ("gallstones", "All", lambda y, f: y.isin([0, 1])),
        ("gallstones", "Calcified stones (GB max HU > 200) vs controls", lambda y, f: (y == 0) | ((y == 1) & (f["gallbladder_max_hu"] > 200.0))),
        ("gallstones", "Non-calcified stones (GB max HU <= 200, GB present) vs controls", lambda y, f: (y == 0) | ((y == 1) & (f["gallbladder_present"] == 1) & (f["gallbladder_max_hu"] <= 200.0))),
        ("hepatic_steatosis", "All", lambda y, f: y.isin([0, 1])),
        ("hepatic_steatosis", "Diffuse steatosis (liver-spleen delta HU < -10) vs controls", lambda y, f: (y == 0) | ((y == 1) & (f["liver_spleen_hu_diff"] < -10.0))),
        ("abdominal_aortic_aneurysm", "All", lambda y, f: y.isin([0, 1])),
        ("abdominal_aortic_aneurysm", "Large AAA (aorta p90 >= 30 mm) vs controls", lambda y, f: (y == 0) | ((y == 1) & (f["aorta_vessel_diam_p90"] >= 30.0))),
        ("renal_cyst", "All", lambda y, f: y.isin([0, 1])),
        ("renal_cyst", "Large cysts (max side >= 5 cm3) vs controls", lambda y, f: (y == 0) | ((y == 1) & (max_side_cyst >= 5.0))),
        ("hepatomegaly", "All", lambda y, f: y.isin([0, 1])),
        ("splenomegaly", "All", lambda y, f: y.isin([0, 1])),
    ]

    rows: List[Dict[str, Any]] = []
    for disease, label, mask_fn in specs:
        y_ser = pd.to_numeric(l_sub[disease], errors="coerce")
        keep = mask_fn(y_ser, f_sub).to_numpy(dtype=bool) & y_ser.isin([0, 1]).to_numpy(dtype=bool)
        m = _bootstrap_binary_metrics(
            y_ser.to_numpy(dtype=np.float64)[keep],
            probs_df[disease].to_numpy(dtype=np.float64)[keep],
            n_boot=n_boot,
            seed=seed,
        )
        if m is not None:
            rows.append({"disease": disease, "stratum": label, **m})

    return {
        "computation_kind": "live_model_inference_and_evaluation",
        "split_sha256": split_sha,
        "n_test_cases": len(common),
        "rows": rows,
    }


def recompute_model_sparsity_summary(
    model_source: Optional[Union[str, Path]] = None,
    variant: str = "merlin-30d-v2",
) -> Dict[str, Any]:
    """
    Genuinely compute Manuscript Table S8 model sparsity, active feature counts, and top
    standardized physical predictors directly from the trained `model_weights.json` artifact.
    Requires zero patient or cohort files.
    """
    clf = CTIDPClassifier.from_pretrained(repo_or_dir=model_source, variant=variant)
    per_disease: Dict[str, Any] = {}
    all_selected: set[str] = set()
    all_nonzero: set[str] = set()

    pillar_lookup = {d: pil for pil, ds in MANUSCRIPT_PILLARS.items() for d in ds}

    for disease in clf.diseases:
        spec = clf.model_weights[disease]
        fnames = spec["feature_names"]
        ws = [float(w) for w in spec["weights"]]
        pairs = list(zip(fnames, ws))
        nonzero = [(f, w) for f, w in pairs if abs(w) > 0.0]
        nonzero.sort(key=lambda fw: abs(fw[1]), reverse=True)

        all_selected.update(fnames)
        all_nonzero.update(f for f, _ in nonzero)

        per_disease[disease] = {
            "display_name": DISPLAY_NAMES.get(disease, disease),
            "in_manuscript_22": disease in MANUSCRIPT_22_DISEASES,
            "pillar": pillar_lookup.get(disease),
            "n_cv_selected_features": len(fnames),
            "n_nonzero_weights": len(nonzero),
            "bias": round(float(spec.get("bias", 0.0)), 6),
            "top_features_by_abs_weight": [
                {"feature": f, "weight": round(w, 6)} for f, w in nonzero[:5]
            ],
        }

    m22_nonzero_counts = [
        per_disease[d]["n_nonzero_weights"]
        for d in MANUSCRIPT_22_DISEASES
        if d in per_disease
    ]
    return {
        "computation_kind": "trained_parameter_structural_analysis",
        "model_variant": variant,
        "model_source": clf.source_location,
        "n_total_modeled_diseases": len(clf.diseases),
        "n_manuscript_22_diseases": len(m22_nonzero_counts),
        "n_unique_cv_selected_features_30d": len(all_selected),
        "n_unique_nonzero_features_30d": len(all_nonzero),
        "manuscript_22_median_nonzero_features": float(np.median(m22_nonzero_counts)),
        "manuscript_22_min_max_nonzero_features": [int(min(m22_nonzero_counts)), int(max(m22_nonzero_counts))],
        "per_disease": per_disease,
    }


def recompute_paired_ct_idp_vs_dinov3(
    labels_path: Union[str, Path],
    dinov3_predictions_path: Union[str, Path],
    features_path: Optional[Union[str, Path]] = None,
    ct_idp_predictions_path: Optional[Union[str, Path]] = None,
    diseases: Optional[Sequence[str]] = None,
    split_ids_path: Optional[Union[str, Path]] = None,
    expected_split_sha256: Optional[str] = None,
    model_source: Optional[Union[str, Path]] = None,
    variant: str = "merlin-30d-v2",
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Genuinely recompute the Manuscript Table 3 / Table S6 paired percentile bootstrap comparison
    between Quantitative `CT-IDP` and End-to-End `DINOv3 ViT-B/16` (`CT-IDP minus DINOv3`),
    sampling identical case indices for both models within each finding across `n_boot` resamples.
    """
    if (features_path is None) == (ct_idp_predictions_path is None):
        raise ValueError("Provide exactly one of `features_path` (live CT-IDP inference) or `ct_idp_predictions_path`.")

    labels_df = _load_table_indexed(labels_path)
    vit_df = _load_table_indexed(dinov3_predictions_path)

    split_sha: Optional[str] = None
    if split_ids_path is not None:
        sp = Path(split_ids_path)
        split_sha = hashlib.sha256(sp.read_bytes()).hexdigest()
        if expected_split_sha256 and split_sha != expected_split_sha256:
            raise ValueError(f"Split SHA-256 mismatch: got {split_sha}, expected {expected_split_sha256}")
        target_ids = [line.strip() for line in sp.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        target_ids = list(labels_df.index)

    disease_list = list(diseases) if diseases is not None else list(MANUSCRIPT_22_DISEASES)

    if features_path is not None:
        feats_df = _load_table_indexed(features_path)
        common_ids = [cid for cid in target_ids if cid in feats_df.index and cid in labels_df.index and cid in vit_df.index]
        clf = CTIDPClassifier.from_pretrained(repo_or_dir=model_source, variant=variant)
        q_df = clf.predict_proba(feats_df.loc[common_ids], diseases=disease_list)
        comp_kind = "live_ct_idp_vs_frozen_dinov3_paired_bootstrap"
    else:
        p_df = _load_table_indexed(ct_idp_predictions_path)  # type: ignore[arg-type]
        common_ids = [cid for cid in target_ids if cid in p_df.index and cid in labels_df.index and cid in vit_df.index]
        col_map = {c[:-5]: c for c in p_df.columns if c.endswith("_prob")}
        q_df = pd.DataFrame(
            {d: p_df.loc[common_ids, col_map.get(d, d)] for d in disease_list if (d in p_df.columns or d in col_map)},
            index=common_ids,
        )
        comp_kind = "frozen_prediction_paired_bootstrap"

    paired_data: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    per_disease: Dict[str, Any] = {}
    for d in disease_list:
        if d not in labels_df.columns or d not in q_df.columns or d not in vit_df.columns:
            continue
        y = pd.to_numeric(labels_df.loc[common_ids, d], errors="coerce").to_numpy(dtype=np.float64)
        q = pd.to_numeric(q_df.loc[common_ids, d], errors="coerce").to_numpy(dtype=np.float64)
        v = pd.to_numeric(vit_df.loc[common_ids, d], errors="coerce").to_numpy(dtype=np.float64)
        ok = np.isfinite(y) & np.isfinite(q) & np.isfinite(v) & np.isin(y, [0.0, 1.0])
        yv, qv, vv = y[ok], q[ok], v[ok]
        if np.sum(yv == 1.0) < 3 or np.sum(yv == 0.0) < 3:
            continue
        paired_data.append((d, yv, qv, vv))
        q_auc = float(roc_auc_score(yv, qv))
        v_auc = float(roc_auc_score(yv, vv))
        q_ap = float(average_precision_score(yv, qv))
        v_ap = float(average_precision_score(yv, vv))
        per_disease[d] = {
            "display_name": DISPLAY_NAMES.get(d, d),
            "n_evaluable_paired": int(len(yv)),
            "n_pos": int(np.sum(yv == 1.0)),
            "ct_idp_auroc": round(q_auc, 6),
            "dinov3_auroc": round(v_auc, 6),
            "delta_auroc_ct_idp_minus_dinov3": round(q_auc - v_auc, 6),
            "ct_idp_ap": round(q_ap, 6),
            "dinov3_ap": round(v_ap, 6),
            "delta_ap_ct_idp_minus_dinov3": round(q_ap - v_ap, 6),
        }

    ct_macro_auc = float(np.mean([per_disease[d]["ct_idp_auroc"] for d, _, _, _ in paired_data]))
    vit_macro_auc = float(np.mean([per_disease[d]["dinov3_auroc"] for d, _, _, _ in paired_data]))
    delta_auc_pt = float(np.mean([roc_auc_score(y, q) - roc_auc_score(y, v) for _, y, q, v in paired_data]))
    ct_macro_ap = float(np.mean([per_disease[d]["ct_idp_ap"] for d, _, _, _ in paired_data]))
    vit_macro_ap = float(np.mean([per_disease[d]["dinov3_ap"] for d, _, _, _ in paired_data]))
    delta_ap_pt = float(np.mean([average_precision_score(y, q) - average_precision_score(y, v) for _, y, q, v in paired_data]))

    delta_auc_ci = None
    delta_ap_ci = None
    if n_boot > 0 and paired_data:
        rng = np.random.default_rng(seed)
        d_auc_samples: List[float] = []
        d_ap_samples: List[float] = []
        for _ in range(n_boot):
            it_auc: List[float] = []
            it_ap: List[float] = []
            for _, yv, qv, vv in paired_data:
                ix = rng.integers(0, len(yv), len(yv))
                yb = yv[ix]
                if np.unique(yb).size < 2:
                    continue
                it_auc.append(float(roc_auc_score(yb, qv[ix]) - roc_auc_score(yb, vv[ix])))
                it_ap.append(float(average_precision_score(yb, qv[ix]) - average_precision_score(yb, vv[ix])))
            if it_auc:
                d_auc_samples.append(float(np.mean(it_auc)))
                d_ap_samples.append(float(np.mean(it_ap)))
        delta_auc_ci = [round(float(x), 6) for x in np.percentile(d_auc_samples, [2.5, 97.5])]
        delta_ap_ci = [round(float(x), 6) for x in np.percentile(d_ap_samples, [2.5, 97.5])]

    return {
        "computation_kind": comp_kind,
        "n_cases_paired": len(common_ids),
        "n_diseases_paired": len(paired_data),
        "split_sha256": split_sha,
        "bootstrap_resamples": n_boot,
        "bootstrap_seed": seed,
        "macro_comparison": {
            "ct_idp_macro_auroc": round(ct_macro_auc, 6),
            "dinov3_macro_auroc": round(vit_macro_auc, 6),
            "delta_auroc_ct_idp_minus_dinov3": round(delta_auc_pt, 6),
            "delta_auroc_ci95": delta_auc_ci,
            "ct_idp_macro_ap": round(ct_macro_ap, 6),
            "dinov3_macro_ap": round(vit_macro_ap, 6),
            "delta_ap_ct_idp_minus_dinov3": round(delta_ap_pt, 6),
            "delta_ap_ci95": delta_ap_ci,
        },
        "per_disease": per_disease,
    }

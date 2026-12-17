#!/usr/bin/env python3
"""
Cryptographic Live Paper Verification for CT-IDP on Stanford MERLIN (n = 5,082 Official Test Split).

Verifies the locked test split SHA-256 hash and reproduces the published 0.896517 (0.897) 22-finding Macro-AUROC.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ct_idp import CTIDPClassifier, DEFAULT_HF_REPO

OFFICIAL_TEST_SPLIT_SHA256 = "65c040c828c0008f6902496e30da63a9588a62cc2cd6eef6d0a89fce495c84b2"
PUBLISHED_MACRO_AUROC = 0.896517


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify CT-IDP Live Paper MERLIN n=5,082 test benchmark")
    ap.add_argument("--features", type=Path, required=True, help="MERLIN extracted features .parquet or .csv")
    ap.add_argument("--labels", type=Path, required=True, help="MERLIN zero_shot_findings_disease_cls.csv")
    ap.add_argument("--test-ids", type=Path, default=REPO_ROOT / "splits" / "test_ids.txt")
    ap.add_argument("--model-source", type=str, default=DEFAULT_HF_REPO,
                    help=f"HuggingFace repo ID (default: {DEFAULT_HF_REPO}) or local bundle directory")
    ap.add_argument("--variant", type=str, default="merlin-22d-v2")
    ap.add_argument("--output-json", type=Path, default=None)
    args = ap.parse_args()

    split_sha = hashlib.sha256(args.test_ids.read_bytes()).hexdigest()
    if split_sha != OFFICIAL_TEST_SPLIT_SHA256:
        raise SystemExit(
            f"Test split SHA-256 mismatch: got {split_sha}, expected {OFFICIAL_TEST_SPLIT_SHA256}"
        )
    test_ids = [line.strip() for line in args.test_ids.read_text().splitlines() if line.strip()]

    feats = pd.read_parquet(args.features) if str(args.features).endswith(".parquet") else pd.read_csv(args.features)
    if "case_id" in feats.columns:
        feats = feats.set_index("case_id")
    labels = pd.read_csv(args.labels)
    id_col = "case_id" if "case_id" in labels.columns else "study id"
    labels = labels.set_index(id_col)

    common_ids = [cid for cid in test_ids if cid in feats.index and cid in labels.index]
    clf = CTIDPClassifier.from_pretrained(args.model_source, variant=args.variant)
    probs = clf.predict_proba(feats.loc[common_ids])

    per_disease_auroc: dict[str, float] = {}
    for disease in clf.diseases:
        if disease not in labels.columns:
            continue
        y = labels.loc[common_ids, disease].to_numpy()
        p = probs[disease].to_numpy()
        valid = np.isin(y, [0, 1]) & np.isfinite(p)
        if valid.sum() > 0 and len(np.unique(y[valid])) == 2:
            per_disease_auroc[disease] = float(roc_auc_score(y[valid], p[valid]))

    macro_auroc = float(np.mean(list(per_disease_auroc.values())))
    delta = macro_auroc - PUBLISHED_MACRO_AUROC
    report = {
        "project": "CT-IDP",
        "variant": args.variant,
        "n_test_cases": len(common_ids),
        "test_split_sha256": split_sha,
        "verified_macro_auroc": round(macro_auroc, 6),
        "published_macro_auroc": PUBLISHED_MACRO_AUROC,
        "delta": round(delta, 6),
        "n_diseases": len(per_disease_auroc),
        "per_disease_auroc": {k: round(v, 6) for k, v in per_disease_auroc.items()},
    }
    print(json.dumps({k: v for k, v in report.items() if k != "per_disease_auroc"}, indent=2))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

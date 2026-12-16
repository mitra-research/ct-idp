#!/usr/bin/env python3
"""Unified CT-IDP inference CLI (supports local release dir or HuggingFace Hub)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from ct_idp import CTIDPClassifier, DEFAULT_HF_REPO


def main() -> None:
    ap = argparse.ArgumentParser(description="Run CT-IDP interpretable disease prediction on extracted phenotypes")
    ap.add_argument("--features", type=Path, required=True, help="Input features .parquet or .csv")
    ap.add_argument("--output", type=Path, required=True, help="Output predictions .csv")
    ap.add_argument("--model-source", type=str, default="/scratch/railabs/ld258/hf_releases/ct-idp",
                    help=f"Local bundle directory or HuggingFace repo ID (e.g. {DEFAULT_HF_REPO})")
    ap.add_argument("--variant", type=str, default="merlin-30d-v2")
    ap.add_argument("--case-id-col", type=str, default="case_id")
    args = ap.parse_args()

    df = pd.read_parquet(args.features) if str(args.features).endswith(".parquet") else pd.read_csv(args.features)
    if args.case_id_col in df.columns:
        df = df.set_index(args.case_id_col)

    clf = CTIDPClassifier.from_pretrained(args.model_source, variant=args.variant)
    probs = clf.predict_proba(df)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    probs.reset_index().to_csv(args.output, index=False)
    print(f"Saved predictions for {len(probs):,} cases x {len(probs.columns)} diseases -> {args.output}")


if __name__ == "__main__":
    main()

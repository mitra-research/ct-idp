#!/usr/bin/env python3
"""Unified CT-IDP inference CLI (from precomputed phenotypes or raw CT + segmentation masks)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from ct_idp import CTIDPClassifier, DEFAULT_HF_REPO


def main() -> None:
    ap = argparse.ArgumentParser(description="Run CT-IDP 30-disease interpretable prediction & log-odds attribution")
    ap.add_argument("--features", type=Path, default=None, help="Input extracted phenotypes (.parquet or .csv)")
    ap.add_argument("--ct", type=Path, default=None, help="Raw CT NIfTI (.nii.gz) for direct end-to-end inference")
    ap.add_argument("--seg", type=Path, default=None, help="Organ segmentation (.nii.gz or directory of {slug}.nii.gz)")
    ap.add_argument("--body", type=Path, default=None, help="Optional body envelope mask (.nii.gz)")
    ap.add_argument("--cysts", type=Path, default=None, help="Optional kidney cyst mask (.nii.gz)")
    ap.add_argument("--case-id", type=str, default="case_001", help="Case ID when running from --ct/--seg")
    ap.add_argument("--segmentation-type", type=str, default="totalsegmentator",
                    choices=["totalsegmentator", "dukeseg2", "dukeseg"])
    ap.add_argument("--output", type=Path, required=True, help="Output predictions .csv")
    ap.add_argument("--explain-json", type=Path, default=None, help="Optional JSON path for per-disease log-odds attributions")
    ap.add_argument("--model-source", type=str, default=DEFAULT_HF_REPO,
                    help=f"HuggingFace repo ID (default: {DEFAULT_HF_REPO}) or local bundle directory")
    ap.add_argument("--variant", type=str, default="merlin-30d-v2")
    ap.add_argument("--case-id-col", type=str, default="case_id")
    args = ap.parse_args()

    if args.features is not None:
        df = pd.read_parquet(args.features) if str(args.features).endswith(".parquet") else pd.read_csv(args.features)
    elif args.ct is not None and args.seg is not None:
        from ct_idp.extraction.batch import process_single_case
        from ct_idp.extraction.constants import get_mapping
        from extract_phenotypes import default_extractors

        masks = {"organ_seg": str(args.seg)}
        if args.body:
            masks["body"] = str(args.body)
        if args.cysts:
            masks["cyst"] = str(args.cysts)
        res = process_single_case(
            case_id=args.case_id,
            image_path=str(args.ct),
            mask_paths=masks,
            extractors=default_extractors(),
            mapping=get_mapping(args.segmentation_type),
        )
        if res["status"] != "success":
            raise SystemExit(f"Phenotype extraction failed: {res['error']}")
        df = pd.DataFrame([res["features"]])
    else:
        raise SystemExit("Provide either --features (.parquet/.csv) or (--ct and --seg).")

    if args.case_id_col in df.columns:
        df = df.set_index(args.case_id_col)

    clf = CTIDPClassifier.from_pretrained(args.model_source, variant=args.variant)
    probs = clf.predict_proba(df)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    probs.reset_index().to_csv(args.output, index=False)
    print(f"Saved predictions for {len(probs):,} case(s) x {len(probs.columns)} diseases -> {args.output}")

    if args.explain_json is not None and len(df) > 0:
        first_id = str(df.index[0])
        explanations = {
            d: clf.explain_case(df.iloc[0], disease=d, top_k=5)
            for d in clf.diseases
        }
        args.explain_json.parent.mkdir(parents=True, exist_ok=True)
        args.explain_json.write_text(json.dumps({"case_id": first_id, "explanations": explanations}, indent=2))
        print(f"Saved top-5 additive log-odds explanations for {first_id} -> {args.explain_json}")


if __name__ == "__main__":
    main()

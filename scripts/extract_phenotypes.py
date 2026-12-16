#!/usr/bin/env python3
"""Extract all 9 CT-IDP quantitative 3D phenotype families from single CT or CSV batch."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ct_idp.extraction.batch import load_cases_from_csv, process_batch, process_single_case
from ct_idp.extraction.constants import get_mapping, load_mapping_from_csv
from ct_idp.extraction.extractors import (
    AppendixExtractor,
    BoneExtractor,
    BowelExtractor,
    CardiothoracicExtractor,
    FluidGasExtractor,
    HepatobiliaryExtractor,
    KidneyExtractor,
    OrganMorphologyExtractor,
    VascularExtractor,
)


def default_extractors() -> list:
    return [
        OrganMorphologyExtractor(),
        CardiothoracicExtractor(),
        HepatobiliaryExtractor(),
        VascularExtractor(),
        BowelExtractor(),
        FluidGasExtractor(),
        BoneExtractor(),
        KidneyExtractor(),
        AppendixExtractor(),
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract CT-IDP 3D anatomical phenotypes (.parquet or .csv)")
    ap.add_argument("--ct", type=Path, help="Single-case CT NIfTI (.nii.gz)")
    ap.add_argument("--seg", type=Path, help="Single-case organ segmentation (.nii.gz or directory of {slug}.nii.gz)")
    ap.add_argument("--body", type=Path, default=None, help="Optional single-case body envelope mask (.nii.gz)")
    ap.add_argument("--cysts", type=Path, default=None, help="Optional single-case kidney cyst mask (.nii.gz)")
    ap.add_argument("--case-id", type=str, default="case_001", help="Case ID for single-case mode")
    ap.add_argument("--cases-csv", type=Path, default=None, help="Batch CSV with columns: case_id,ct_image,seg_path[,body_path,cyst_path]")
    ap.add_argument("--segmentation-type", type=str, default="totalsegmentator",
                    choices=["totalsegmentator", "dukeseg2", "dukeseg"],
                    help="Segmentation ontology (default: totalsegmentator for Live Paper reproduction)")
    ap.add_argument("--mapping-csv", type=Path, default=None, help="Optional custom CSV mapping (id,organ_name)")
    ap.add_argument("--n-jobs", type=int, default=1, help="Parallel worker processes for --cases-csv")
    ap.add_argument("--output", type=Path, required=True, help="Output .parquet or .csv path")
    args = ap.parse_args()

    mapping = load_mapping_from_csv(str(args.mapping_csv)) if args.mapping_csv else get_mapping(args.segmentation_type)
    extractors = default_extractors()

    if args.cases_csv:
        import pandas as pd

        header = list(pd.read_csv(args.cases_csv, nrows=0).columns)
        mask_cols = {"organ_seg": "seg_path"}
        if "body_path" in header:
            mask_cols["body"] = "body_path"
        if "cyst_path" in header:
            mask_cols["cyst"] = "cyst_path"
        cases = load_cases_from_csv(str(args.cases_csv), mask_cols=mask_cols)
        if args.mapping_csv:
            rows = [
                process_single_case(
                    case_id=c["case_id"],
                    image_path=c["image"],
                    mask_paths=c["masks"],
                    extractors=extractors,
                    mapping=mapping,
                )["features"]
                for c in cases
            ]
            df = pd.DataFrame(rows)
        else:
            df = process_batch(cases, extractors, n_jobs=args.n_jobs, segmentation_type=args.segmentation_type)
    elif args.ct and args.seg:
        import pandas as pd

        masks = {"organ_seg": str(args.seg)}
        if args.body:
            masks["body"] = str(args.body)
        if args.cysts:
            masks["cyst"] = str(args.cysts)
        res = process_single_case(
            case_id=args.case_id,
            image_path=str(args.ct),
            mask_paths=masks,
            extractors=extractors,
            mapping=mapping,
        )
        if res["status"] != "success":
            raise SystemExit(f"Phenotype extraction failed for {args.case_id}: {res['error']}")
        df = pd.DataFrame([res["features"]])
    else:
        raise SystemExit("Provide either (--ct and --seg) for single-case mode or --cases-csv for batch mode.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if str(args.output).endswith(".parquet"):
        df.to_parquet(args.output, index=False)
    else:
        df.to_csv(args.output, index=False)
    print(f"Saved {len(df):,} case(s) x {len(df.columns)} columns -> {args.output}")


if __name__ == "__main__":
    main()

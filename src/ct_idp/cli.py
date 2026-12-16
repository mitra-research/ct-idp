"""Command-line entry points (`ct-idp-infer` and `ct-idp-reproduce`) for standalone CT-IDP deployment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import pandas as pd

from .dinov3_vit import predict_dinov3_from_ct, predict_head_to_head_from_ct
from .inference import (
    AMOS_8_DISEASES,
    MANUSCRIPT_22_DISEASES,
    predict_from_ct_and_masks,
    predict_from_features,
    predict_from_raw_ct,
)
from .reproducibility import (
    OFFICIAL_MERLIN_TEST_SPLIT_SHA256,
    recompute_amos_renal_cyst_stratification,
    recompute_cohort_evaluation,
    recompute_merlin_phenotype_stratified_table,
    recompute_model_sparsity_summary,
    recompute_paired_ct_idp_vs_dinov3,
)


def main_infer(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description="CT-IDP Standalone Inference CLI (features, CT+masks, raw-CT via TotalSegmentator, DINOv3 ViT-B/16, or head-to-head)"
    )
    ap.add_argument("--mode", type=str, default="auto",
                    choices=["auto", "features", "masks", "raw-ct", "dinov3", "head-to-head"],
                    help="Inference entry point (default: auto-detected from provided inputs)")
    ap.add_argument("--features", type=Path, default=None, help="Precomputed features (.parquet, .csv, or .json)")
    ap.add_argument("--ct", type=Path, default=None, help="Input 3D CT NIfTI (.nii or .nii.gz)")
    ap.add_argument("--seg", type=Path, default=None, help="Organ segmentation (.nii.gz or directory of {slug}.nii.gz)")
    ap.add_argument("--body", type=Path, default=None, help="Optional body envelope mask (.nii.gz)")
    ap.add_argument("--cysts", type=Path, default=None, help="Optional kidney cysts mask (.nii.gz)")
    ap.add_argument("--case-id", type=str, default=None, help="Case identifier for single-scan modes")
    ap.add_argument("--segmentation-type", type=str, default="totalsegmentator",
                    choices=["totalsegmentator", "dukeseg2", "dukeseg"])
    ap.add_argument("--mapping-csv", type=Path, default=None, help="Optional custom label mapping CSV (id,organ_name)")
    ap.add_argument("--device", type=str, default="gpu", choices=["gpu", "cuda", "cpu"],
                    help="Device for TotalSegmentator in raw-ct mode (default: gpu with automatic cpu fallback)")
    ap.add_argument("--totalseg-fast", action="store_true",
                    help="Use non-published 3.0mm TotalSegmentator preview mode (faster, NOT numerically identical to published 1.5mm)")
    ap.add_argument("--resample-mm", type=float, default=1.5,
                    help="Pre-resample input CT to isotropic spacing in mm before TotalSegmentator in raw-ct mode (default: 1.5; <=0 disables)")
    ap.add_argument("--no-resample", action="store_true",
                    help="Disable 1.5mm pre-resampling in raw-ct mode and execute at native CT voxel grid")
    ap.add_argument("--work-dir", type=Path, default=None, help="Optional directory to retain TotalSegmentator masks")
    ap.add_argument("--model-source", type=str, default=None,
                    help="Local release bundle dir or HuggingFace repo ID for CT-IDP quantitative weights (default: bundled merlin-30d-v2)")
    ap.add_argument("--dinov3-source", type=str, default=None,
                    help="Local dir or HuggingFace repo ID for DINOv3 ViT-B/16 comparator (default: mitra-research/ct-idp-dinov3-vitb16)")
    ap.add_argument("--variant", type=str, default="merlin-30d-v2")
    ap.add_argument("--disease-subset", type=str, default="all_30", choices=["all_30", "manuscript_22"])
    ap.add_argument("--top-k", type=int, default=5, help="Top-k non-zero log-odds feature contributors per disease")
    ap.add_argument("--no-explanations", action="store_true", help="Omit per-disease log-odds explanations")
    ap.add_argument("--output-json", type=Path, default=None, help="Output structured JSON response (ct_idp.inference.v1)")
    ap.add_argument("--output-csv", type=Path, default=None, help="Output flat probabilities CSV")
    # Backward-compatible alias `--output`
    ap.add_argument("--output", type=Path, default=None, help="Output path (.json or .csv)")
    args = ap.parse_args(argv)

    mode = args.mode
    if mode == "auto":
        if args.features is not None:
            mode = "features"
        elif args.ct is not None and args.seg is not None:
            mode = "masks"
        elif args.ct is not None:
            mode = "raw-ct"
        else:
            raise SystemExit("Provide --features (Mode 1), --ct and --seg (Mode 2), or --ct (Mode 3 raw-ct).")

    include_expl = not args.no_explanations
    if mode == "features":
        if args.features is None:
            raise SystemExit("--mode features requires --features.")
        result = predict_from_features(
            features=args.features,
            model_source=args.model_source,
            variant=args.variant,
            disease_subset=args.disease_subset,
            include_explanations=include_expl,
            top_k_contributors=args.top_k,
        )
    elif mode == "masks":
        if args.ct is None or args.seg is None:
            raise SystemExit("--mode masks requires both --ct and --seg.")
        result = predict_from_ct_and_masks(
            ct_path=args.ct,
            organ_seg_path=args.seg,
            body_mask_path=args.body,
            kidney_cyst_mask_path=args.cysts,
            case_id=args.case_id,
            segmentation_type=args.segmentation_type,
            mapping_csv=args.mapping_csv,
            model_source=args.model_source,
            variant=args.variant,
            disease_subset=args.disease_subset,
            include_explanations=include_expl,
            top_k_contributors=args.top_k,
        )
    elif mode == "dinov3":
        if args.ct is None:
            raise SystemExit("--mode dinov3 requires --ct.")
        result = predict_dinov3_from_ct(
            ct_path=args.ct,
            body_mask_path=args.body,
            case_id=args.case_id,
            model_source=args.dinov3_source,
            device=args.device,
            disease_subset=args.disease_subset,
        )
    elif mode == "head-to-head":
        if args.ct is None:
            raise SystemExit("--mode head-to-head requires --ct.")
        eff_resample = None if (args.no_resample or args.resample_mm <= 0) else args.resample_mm
        result = predict_head_to_head_from_ct(
            ct_path=args.ct,
            organ_seg_path=args.seg,
            body_mask_path=args.body,
            kidney_cyst_mask_path=args.cysts,
            case_id=args.case_id,
            device=args.device,
            resample_mm=eff_resample,
            totalseg_fast=args.totalseg_fast,
            work_dir=args.work_dir,
            ct_idp_model_source=args.model_source,
            dinov3_model_source=args.dinov3_source,
            top_k_contributors=args.top_k,
        )
    else:
        if args.ct is None:
            raise SystemExit("--mode raw-ct requires --ct.")
        eff_resample = None if (args.no_resample or args.resample_mm <= 0) else args.resample_mm
        result = predict_from_raw_ct(
            ct_path=args.ct,
            case_id=args.case_id,
            device=args.device,
            totalseg_fast=args.totalseg_fast,
            resample_mm=eff_resample,
            work_dir=args.work_dir,
            model_source=args.model_source,
            variant=args.variant,
            disease_subset=args.disease_subset,
            include_explanations=include_expl,
            top_k_contributors=args.top_k,
        )

    out_json = args.output_json
    out_csv = args.output_csv
    if args.output is not None:
        if str(args.output).endswith(".json"):
            out_json = args.output
        else:
            out_csv = args.output

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Saved structured inference JSON ({result['n_cases']} case(s)) -> {out_json}")

    if out_csv is not None:
        if "cases" in result:
            rows = [{"case_id": c["case_id"], **c["probabilities"]} for c in result["cases"]]
        else:
            rows = [
                {
                    "case_id": result["case_id"],
                    **{f"ct_idp_{r['disease']}": r["ct_idp_prob"] for r in result["manuscript_22_comparison"]},
                    **{f"dinov3_{r['disease']}": r["dinov3_vit_prob"] for r in result["manuscript_22_comparison"]},
                }
            ]
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"Saved probability table ({len(rows)} case(s)) -> {out_csv}")

    if out_json is None and out_csv is None:
        print(json.dumps(result, indent=2))


def main_reproduce(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Genuinely recompute published CT-IDP scientific results from artifacts")
    ap.add_argument("--task", type=str, required=True,
                    choices=["sparsity", "amos", "amos-paired", "amos-renal-cyst", "merlin-22", "merlin-22-paired", "merlin-30", "merlin-stratified"])
    ap.add_argument("--features", type=Path, default=None, help="Features .parquet or .csv (for live model inference)")
    ap.add_argument("--predictions", type=Path, default=None, help="Optional frozen CT-IDP predictions .csv")
    ap.add_argument("--dinov3-predictions", type=Path, default=None, help="Frozen DINOv3 ViT-B/16 predictions .csv for paired comparison")
    ap.add_argument("--labels", type=Path, default=None, help="Reference binary labels .csv")
    ap.add_argument("--split-ids", type=Path, default=None, help="Split IDs .txt (required for MERLIN test split)")
    ap.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples (default: 2000; 0 for point estimates only)")
    ap.add_argument("--model-source", type=str, default=None)
    ap.add_argument("--output-json", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.task == "sparsity":
        res = recompute_model_sparsity_summary(model_source=args.model_source)
    elif args.task == "amos":
        if args.labels is None or (args.features is None and args.predictions is None):
            raise SystemExit("--task amos requires --labels and (--features or --predictions).")
        res = recompute_cohort_evaluation(
            labels_path=args.labels,
            features_path=args.features,
            predictions_path=args.predictions,
            diseases=AMOS_8_DISEASES,
            model_source=args.model_source,
            n_boot=args.n_boot,
        )
    elif args.task == "amos-paired":
        if args.labels is None or args.dinov3_predictions is None or (args.features is None and args.predictions is None):
            raise SystemExit("--task amos-paired requires --labels, --dinov3-predictions, and (--features or --predictions).")
        res = recompute_paired_ct_idp_vs_dinov3(
            labels_path=args.labels,
            dinov3_predictions_path=args.dinov3_predictions,
            features_path=args.features,
            ct_idp_predictions_path=args.predictions,
            diseases=AMOS_8_DISEASES,
            model_source=args.model_source,
            n_boot=args.n_boot,
        )
    elif args.task == "merlin-22-paired":
        if args.labels is None or args.split_ids is None or args.dinov3_predictions is None or (args.features is None and args.predictions is None):
            raise SystemExit("--task merlin-22-paired requires --labels, --split-ids, --dinov3-predictions, and (--features or --predictions).")
        res = recompute_paired_ct_idp_vs_dinov3(
            labels_path=args.labels,
            dinov3_predictions_path=args.dinov3_predictions,
            features_path=args.features,
            ct_idp_predictions_path=args.predictions,
            diseases=MANUSCRIPT_22_DISEASES,
            split_ids_path=args.split_ids,
            expected_split_sha256=OFFICIAL_MERLIN_TEST_SPLIT_SHA256,
            model_source=args.model_source,
            n_boot=args.n_boot,
        )
    elif args.task == "amos-renal-cyst":
        if args.features is None or args.labels is None:
            raise SystemExit("--task amos-renal-cyst requires --features and --labels.")
        res = recompute_amos_renal_cyst_stratification(
            features_path=args.features,
            labels_path=args.labels,
            model_source=args.model_source,
            n_boot=min(args.n_boot, 1000) if args.n_boot > 0 else 0,
        )
    elif args.task in {"merlin-22", "merlin-30"}:
        if args.labels is None or args.split_ids is None or (args.features is None and args.predictions is None):
            raise SystemExit(f"--task {args.task} requires --labels, --split-ids, and (--features or --predictions).")
        res = recompute_cohort_evaluation(
            labels_path=args.labels,
            features_path=args.features,
            predictions_path=args.predictions,
            diseases=MANUSCRIPT_22_DISEASES if args.task == "merlin-22" else None,
            split_ids_path=args.split_ids,
            expected_split_sha256=OFFICIAL_MERLIN_TEST_SPLIT_SHA256,
            model_source=args.model_source,
            n_boot=args.n_boot,
        )
    else:
        if args.features is None or args.labels is None or args.split_ids is None:
            raise SystemExit("--task merlin-stratified requires --features, --labels, and --split-ids.")
        res = recompute_merlin_phenotype_stratified_table(
            features_path=args.features,
            labels_path=args.labels,
            split_ids_path=args.split_ids,
            model_source=args.model_source,
            n_boot=args.n_boot,
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved recomputed scientific report -> {args.output_json}")
    else:
        print(json.dumps(res, indent=2))

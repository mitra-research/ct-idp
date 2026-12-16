"""
Simple example: Batch process cases with checkpointing and resume.

Features:
- Process multiple cases in parallel
- Checkpoint every N cases to avoid data loss
- Resume from existing results
- Handle failures gracefully
"""

import sys
import argparse
import glob
from pathlib import Path
import pandas as pd

# Add radiopriors to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from macroradiomics.batch import load_cases_from_csv, process_batch
from macroradiomics.extractors import (
    OrganMorphologyExtractor,
    CardiothoracicExtractor,
    VascularExtractor,
    HepatobiliaryExtractor,
    AppendixExtractor,
    KidneyExtractor,
    BowelExtractor,
    FluidGasExtractor,
    BoneExtractor,
)

# Mapping from short names to extractor classes
EXTRACTOR_MAP = {
    "organ": OrganMorphologyExtractor,
    "cardio": CardiothoracicExtractor,
    "vascular": VascularExtractor,
    "hepatobiliary": HepatobiliaryExtractor,
    "appendix": AppendixExtractor,
    "kidney": KidneyExtractor,
    "bowel": BowelExtractor,
    "fluid": FluidGasExtractor,
    "bone": BoneExtractor,
}

ALL_EXTRACTOR_NAMES = list(EXTRACTOR_MAP.keys())


def get_already_processed(output_dir: Path) -> set:
    """Get set of case IDs that have already been processed."""
    processed = set()

    # Look for all batch result files
    for batch_file in output_dir.glob("results_batch_*.csv"):
        try:
            df = pd.read_csv(batch_file)
            if 'case_id' in df.columns:
                processed.update(df['case_id'].astype(str).tolist())
        except Exception as e:
            print(f"Warning: Could not read {batch_file}: {e}")

    return processed


def save_checkpoint(df: pd.DataFrame, output_dir: Path, batch_num: int):
    """Save a checkpoint batch file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_file = output_dir / f"results_batch_{batch_num}.csv"
    df.to_csv(checkpoint_file, index=False)
    print(f"✓ Saved checkpoint: {checkpoint_file} ({len(df)} cases)")


def save_failed_cases(failed_cases: list, output_dir: Path):
    """Save list of failed case IDs to a text file."""
    if not failed_cases:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    failed_file = output_dir / "failed_cases.txt"
    with open(failed_file, 'w') as f:
        for case_id in failed_cases:
            f.write(f"{case_id}\n")
    print(f"⚠ Saved {len(failed_cases)} failed case IDs to: {failed_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Batch process CT scans with radiopriors extractors"
    )
    parser.add_argument(
        "--csv",
        required=True,
        help="Path to CSV file with case information"
    )
    parser.add_argument(
        "--output_dir",
        default="output",
        help="Directory to save results (default: output)"
    )
    parser.add_argument(
        "--n_workers",
        type=int,
        default=12,
        help="Number of parallel workers (default: 4)"
    )
    parser.add_argument(
        "--checkpoint_interval",
        type=int,
        default=1000,
        help="Save checkpoint every N cases (default: 1000)"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing results (skip already processed cases)"
    )
    parser.add_argument(
        "--case_id_col",
        default="case_id",
        help="CSV column name for case IDs (default: case_id)"
    )
    parser.add_argument(
        "--image_col",
        default="ct_image",
        help="CSV column name for CT image paths (default: ct_image)"
    )
    parser.add_argument(
        "--seg_col",
        default="seg_path",
        help="CSV column name for segmentation paths (default: seg_path)"
    )
    parser.add_argument(
        "--body_col",
        default="body_path",
        help="CSV column name for body mask paths (default: body_path)"
    )
    parser.add_argument(
        "--cyst_col",
        default="cyst_path",
        help="CSV column name for kidney cyst segmentation paths (default: cyst_path)"
    )
    parser.add_argument(
        "--yes", "-y",
        action="store_true",
        help="Skip confirmation prompts (for non-interactive use like SLURM)"
    )
    parser.add_argument(
        "--extractors",
        type=str,
        nargs="+",
        default=None,
        help=f"Specific extractors to run (default: all). Options: {', '.join(ALL_EXTRACTOR_NAMES)}"
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help=(
            "Enable fast mode for supported extractors (vascular/bowel/hepatobiliary/bone). "
            "This is typically much faster; some measurements may be approximate."
        )
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    # Warning for high worker count
    if args.n_workers > 50:
        print(f"⚠ Warning: {args.n_workers} workers is very high!")
        print(f"  This may cause memory issues. Recommended: 4-20 workers")
        if not args.yes:
            try:
                response = input("Continue? (y/n): ")
                if response.lower() != 'y':
                    print("Aborted.")
                    return
            except EOFError:
                # Non-interactive mode (e.g., SLURM), continue anyway
                print("  Non-interactive mode detected, continuing...")
        else:
            print("  --yes flag set, continuing...")

    # 1. Load cases from CSV
    print(f"\n{'='*60}")
    print("Loading Cases")
    print(f"{'='*60}")

    cases = load_cases_from_csv(
        csv_path=args.csv,
        case_id_col=args.case_id_col,
        image_col=args.image_col,
        mask_cols={
            "organ_seg": args.seg_col,
            "body": args.body_col,
            "cyst": args.cyst_col,
        }
    )

    print(f"Loaded {len(cases)} cases from CSV")

    # 2. Handle resume - filter out already processed cases
    if args.resume:
        print(f"\n{'='*60}")
        print("Resume Mode")
        print(f"{'='*60}")

        processed = get_already_processed(output_dir)
        if processed:
            print(f"Found {len(processed)} already processed cases")
            cases = [c for c in cases if c["case_id"] not in processed]
            print(f"Remaining cases to process: {len(cases)}")
        else:
            print("No existing results found, processing all cases")

    if len(cases) == 0:
        print("\nNo cases to process!")
        return

    # 3. Configure extractors
    print(f"\n{'='*60}")
    print("Configuring Extractors")
    print(f"{'='*60}")

    # Build extractors based on --extractors argument
    if args.extractors:
        # User specified specific extractors
        extractors = []
        for name in args.extractors:
            name_lower = name.lower()
            if name_lower in EXTRACTOR_MAP:
                if name_lower in {"vascular", "bowel", "hepatobiliary", "bone"}:
                    extractors.append(EXTRACTOR_MAP[name_lower](fast_mode=args.fast))
                else:
                    extractors.append(EXTRACTOR_MAP[name_lower]())
            else:
                print(f"Error: Unknown extractor '{name}'")
                print(f"Available extractors: {', '.join(ALL_EXTRACTOR_NAMES)}")
                return
    else:
        # Default: run all extractors
        extractors = []
        for name, cls in EXTRACTOR_MAP.items():
            if name in {"vascular", "bowel", "hepatobiliary", "bone"}:
                extractors.append(cls(fast_mode=args.fast))
            else:
                extractors.append(cls())

    print(f"Active extractors ({len(extractors)}/{len(EXTRACTOR_MAP)}):")
    for ext in extractors:
        extra_info = ""
        if hasattr(ext, 'fast_mode') and ext.fast_mode:
            extra_info = " (fast mode)"
        print(f"  - {ext.__class__.__name__}{extra_info}")

    # 4. Process in batches with checkpointing
    print(f"\n{'='*60}")
    print(f"Processing {len(cases)} cases")
    print(f"{'='*60}")
    print(f"Workers: {args.n_workers}")
    print(f"Checkpoint interval: {args.checkpoint_interval} cases")
    print()

    batch_num = 0
    all_results = []

    # Process in chunks for checkpointing
    for i in range(0, len(cases), args.checkpoint_interval):
        batch_cases = cases[i:i + args.checkpoint_interval]

        print(f"\nProcessing batch {batch_num} ({len(batch_cases)} cases)...")

        # Process this batch
        df_batch = process_batch(
            cases=batch_cases,
            extractors=extractors,
            n_jobs=args.n_workers,
            show_progress=True
        )

        # Save checkpoint immediately
        save_checkpoint(df_batch, output_dir, batch_num)

        all_results.append(df_batch)
        batch_num += 1

    # 5. Combine all results
    print(f"\n{'='*60}")
    print("Finalizing Results")
    print(f"{'='*60}")

    df_combined = pd.concat(all_results, ignore_index=True)

    # Save combined results
    combined_csv = output_dir / "features_combined.csv"
    df_combined.to_csv(combined_csv, index=False)
    print(f"✓ Saved combined CSV: {combined_csv}")

    combined_parquet = output_dir / "features_combined.parquet"
    df_combined.to_parquet(combined_parquet, index=False)
    print(f"✓ Saved combined parquet: {combined_parquet}")

    # 6. Report failures
    failed = df_combined[df_combined["processing_status"] == "failed"]
    if len(failed) > 0:
        print(f"\n⚠ Warning: {len(failed)} cases failed")
        failed_ids = failed['case_id'].tolist()
        save_failed_cases(failed_ids, output_dir)

    # 7. Summary
    print(f"\n{'='*60}")
    print("Batch Processing Complete")
    print(f"{'='*60}")
    print(f"Total cases processed: {len(df_combined)}")
    print(f"Successful: {len(df_combined) - len(failed)}")
    print(f"Failed: {len(failed)}")
    print(f"Total features: {df_combined.shape[1]}")
    print(f"\nOutput directory: {output_dir}")
    print(f"  - Checkpoint files: results_batch_*.csv")
    print(f"  - Combined results: features_combined.csv|parquet")
    if len(failed) > 0:
        print(f"  - Failed cases: failed_cases.txt")
    print()


if __name__ == "__main__":
    main()

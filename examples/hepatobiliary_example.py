"""
Hepatobiliary Feature Extraction Example

Focused example for extracting biliary system features including:
- CBD tracing and diameter measurements
- Gallbladder sphericity and distension
- Liver water fraction (IHD dilation proxy)
- Morphometric ratios (CBD/liver, CBD/porta, CBD/PV)
- Fat stranding (inflammation markers)
- Contextual topology (pancreas-porta distance)

Usage:
    python hepatobiliary_example.py --csv cases.csv --output_dir output
    python hepatobiliary_example.py --csv cases.csv --fast  # Fast mode
"""

import sys
import argparse
from pathlib import Path
import pandas as pd

# Add macroradiomics to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from macroradiomics.batch import load_cases_from_csv, process_batch
from macroradiomics.extractors import HepatobiliaryExtractor


def print_feature_summary(df: pd.DataFrame):
    """Print summary of key hepatobiliary features."""
    print(f"\n{'='*60}")
    print("Key Hepatobiliary Features Summary")
    print(f"{'='*60}\n")

    # Define feature groups
    feature_groups = {
        "CBD Measurements": [
            "cbd_diam_max_mm",
            "cbd_diam_mean_mm",
            "cbd_diam_p90_mm",
            "cbd_trace_confidence",
        ],
        "Gallbladder": [
            "gb_volume_cc",
            "gb_sphericity",
            "perigallbladder_fat_stranding",
        ],
        "Liver Features": [
            "liver_volume_cc",
            "liver_water_fraction",
            "liver_hu_skewness",
        ],
        "Morphometric Ratios": [
            "cbd_to_liver_volume_ratio",
            "cbd_to_porta_ratio",
            "cbd_to_pv_ratio",
        ],
        "Contextual Topology": [
            "porta_hepatis_width_mm",
            "pancreas_head_to_porta_distance_mm",
            "peripancreatic_fat_stranding",
        ],
    }

    for group_name, features in feature_groups.items():
        print(f"{group_name}:")
        available_features = [f for f in features if f in df.columns]
        if available_features:
            for feat in available_features:
                values = df[feat].dropna()
                if len(values) > 0:
                    mean_val = values.mean()
                    std_val = values.std()
                    print(f"  {feat:40s}: {mean_val:8.3f} ± {std_val:6.3f}")
        else:
            print(f"  (No features available)")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Extract hepatobiliary features from CT scans"
    )
    parser.add_argument(
        "--csv",
        required=True,
        help="Path to CSV file with case information"
    )
    parser.add_argument(
        "--output_dir",
        default="hepatobiliary_output",
        help="Directory to save results (default: hepatobiliary_output)"
    )
    parser.add_argument(
        "--n_workers",
        type=int,
        default=4,
        help="Number of parallel workers (default: 4)"
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Enable fast mode (faster but approximate measurements)"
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
        "--show_summary",
        action="store_true",
        help="Print feature summary statistics"
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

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
        }
    )

    print(f"Loaded {len(cases)} cases from CSV")

    # 2. Configure HepatobiliaryExtractor
    print(f"\n{'='*60}")
    print("Configuring Hepatobiliary Extractor")
    print(f"{'='*60}")

    extractor = HepatobiliaryExtractor(fast_mode=args.fast)

    if args.fast:
        print("Mode: FAST (approximate measurements, faster)")
    else:
        print("Mode: STANDARD (precise measurements, slower)")

    print("\nFeatures extracted:")
    print("  - CBD tracing and diameter measurements")
    print("  - Gallbladder sphericity (pear vs. spherical)")
    print("  - Liver water fraction (IHD dilation proxy)")
    print("  - Morphometric ratios (CBD/liver, CBD/porta, CBD/PV)")
    print("  - Fat stranding (perigallbladder, peripancreatic)")
    print("  - Contextual topology (porta width, pancreas-porta distance)")

    # 3. Process cases
    print(f"\n{'='*60}")
    print(f"Processing {len(cases)} cases")
    print(f"{'='*60}")
    print(f"Workers: {args.n_workers}\n")

    df_results = process_batch(
        cases=cases,
        extractors=[extractor],
        n_jobs=args.n_workers,
        show_progress=True
    )

    # 4. Save results
    print(f"\n{'='*60}")
    print("Saving Results")
    print(f"{'='*60}")

    csv_file = output_dir / "hepatobiliary_features.csv"
    df_results.to_csv(csv_file, index=False)
    print(f"✓ Saved CSV: {csv_file}")

    parquet_file = output_dir / "hepatobiliary_features.parquet"
    df_results.to_parquet(parquet_file, index=False)
    print(f"✓ Saved Parquet: {parquet_file}")

    # 5. Check for failures
    failed = df_results[df_results["processing_status"] == "failed"]
    if len(failed) > 0:
        print(f"\n⚠ Warning: {len(failed)} cases failed")
        failed_file = output_dir / "failed_cases.txt"
        failed['case_id'].to_csv(failed_file, index=False, header=False)
        print(f"  Failed cases saved to: {failed_file}")

    # 6. Feature summary (optional)
    if args.show_summary:
        successful = df_results[df_results["processing_status"] == "success"]
        if len(successful) > 0:
            print_feature_summary(successful)

    # 7. Final summary
    print(f"\n{'='*60}")
    print("Hepatobiliary Extraction Complete")
    print(f"{'='*60}")
    print(f"Total cases: {len(df_results)}")
    print(f"Successful: {len(df_results) - len(failed)}")
    print(f"Failed: {len(failed)}")
    print(f"Total features: {df_results.shape[1]}")
    print(f"\nOutput directory: {output_dir}")
    print(f"  - hepatobiliary_features.csv")
    print(f"  - hepatobiliary_features.parquet")
    if len(failed) > 0:
        print(f"  - failed_cases.txt")
    print()


if __name__ == "__main__":
    main()

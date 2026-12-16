"""
Simple example: Process a single case.

Use this when you have just one case to process.

Usage:
    python single_case_example.py                  # Normal mode
    python single_case_example.py --fast           # Fast mode (faster vascular/bowel/hepatobiliary/bone)
"""

import sys
import argparse
from pathlib import Path

# Add radiopriors to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from macroradiomics.batch import process_single_case
from macroradiomics.extractors import (
    BowelExtractor,
    HepatobiliaryExtractor,
    OrganMorphologyExtractor,
    CardiothoracicExtractor,
    KidneyExtractor,
    AppendixExtractor,
    FluidGasExtractor,
    VascularExtractor,
    BoneExtractor,
)

OUTPUT_CSV = "/scratch/railabs/ld258/temp/AC42436ca_features.csv"
CASE_ID = "AC42436ca"
IMAGE_PATH = "/scratch/railabs/ld258/dataset/merlin/merlinabdominalctdataset/merlin_data/AC42436ca.nii.gz"
MASK_PATHS = {
    "organ_seg": "/scratch/railabs/ld258/dataset/merlin/segmentation_totalseg/AC42436ca.nii.gz",
    "body": "/scratch/railabs/ld258/dataset/merlin/segmentation_totalseg_body_masks/AC42436ca.nii.gz",
    "cysts": "/scratch/railabs/ld258/dataset/merlin/segmentation_totalseg_kidney_cysts/AC42436ca.nii.gz",
}


def main():
    parser = argparse.ArgumentParser(description="Process a single case")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Enable fast mode for supported extractors (vascular/bowel/hepatobiliary/bone)"
    )
    args = parser.parse_args()

    # List of extractors to run
    extractors_list = [
        ("Bowel", BowelExtractor(fast_mode=args.fast)),
        ("Hepatobiliary", HepatobiliaryExtractor(fast_mode=args.fast)),
        ("OrganMorphology", OrganMorphologyExtractor()),
        ("Cardiothoracic", CardiothoracicExtractor()),
        ("Kidney", KidneyExtractor()),
        ("Appendix", AppendixExtractor()),
        ("FluidGas", FluidGasExtractor()),
        ("Vascular", VascularExtractor(fast_mode=args.fast)),
        ("Bone", BoneExtractor(fast_mode=args.fast)),
    ]

    if args.fast:
        print("Fast mode enabled for supported extractors (vascular/bowel/hepatobiliary/bone)")

    # Run each extractor individually to see which one fails
    all_features = {"case_id": CASE_ID}

    for name, extractor in extractors_list:
        print(f"\n{'='*60}")
        print(f"Running {name}Extractor...")
        print(f"{'='*60}")

        result = process_single_case(
            case_id=CASE_ID,
            image_path=IMAGE_PATH,
            mask_paths=MASK_PATHS,
            extractors=[extractor],
            segmentation_type="totalsegmentator"
        )

        if result["status"] == "success":
            print(f"✓ {name}Extractor FINISHED - extracted {len(result['features'])} features")
            all_features.update(result["features"])
        else:
            print(f"✗ {name}Extractor FAILED: {result['error']}")
            print("Stopping here to debug...")
            return

    # Save all features if successful
    print(f"\n{'='*60}")
    print("ALL EXTRACTORS COMPLETED SUCCESSFULLY!")
    print(f"{'='*60}")

    import pandas as pd
    df = pd.DataFrame([all_features])
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"✓ Saved {len(all_features)} features to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()

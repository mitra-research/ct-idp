#!/usr/bin/env python3
"""
Common Bile Duct (CBD) Feature Extraction - Visualization Test

Tests the HepatobiliaryExtractor by visualizing common bile duct tracing and saving
intermediate masks for inspection in 3D Slicer or ITK-SNAP.

The common bile duct (CBD) is the tube that carries bile from the liver and
gallbladder to the small intestine. This test traces the CBD path and measures
its diameter to detect potential obstructions or abnormalities.

Usage:
    python tests/test_cbd_visualization.py \
        --image /path/to/ct.nii.gz \
        --seg /path/to/segmentation.nii.gz \
        --output_dir /path/to/output \
        --age 65  # optional
"""

import os
import argparse
import numpy as np
import json
import sys
from pathlib import Path

# Add src to path to import macroradiomics
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from macroradiomics.io import load_nifti_as_ras, save_nifti
from macroradiomics.extractors.hepatobiliary import HepatobiliaryExtractor
from macroradiomics.constants import get_mapping


def print_section(title: str, width: int = 60):
    """Print formatted section header."""
    print("\n" + "=" * width)
    print(title)
    print("=" * width)


def print_subsection(title: str, width: int = 60):
    """Print formatted subsection header."""
    print("\n" + "-" * width)
    print(title)
    print("-" * width)


def to_python_scalar(x):
    """Convert numpy scalar to Python native type."""
    if isinstance(x, (np.integer, np.floating)):
        return x.item()
    return x


def main():
    parser = argparse.ArgumentParser(
        description="Test HepatobiliaryExtractor with CBD visualization"
    )
    parser.add_argument("--image", required=True, help="Path to CT image NIfTI file")
    parser.add_argument("--seg", required=True, help="Path to segmentation NIfTI file")
    parser.add_argument("--output_dir", required=True, help="Output directory for masks and features")
    parser.add_argument("--age", type=int, default=None, help="Patient age (affects CBD diameter threshold)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print_section("Common Bile Duct (CBD) Feature Extraction - Visualization Test")

    # ============================================================================
    # 1. Load Data
    # ============================================================================
    print_subsection("Loading Data")

    print(f"Image: {args.image}")
    img_data, spacing, affine = load_nifti_as_ras(args.image, dtype=np.float32)
    print(f"  ✓ Shape (X,Y,Z): {img_data.shape}")
    print(f"  ✓ Spacing (X,Y,Z): {spacing} mm")
    print(f"  ✓ HU range: [{img_data.min():.0f}, {img_data.max():.0f}]")

    print(f"\nSegmentation: {args.seg}")
    seg_data, seg_spacing, _ = load_nifti_as_ras(args.seg, dtype=np.uint8)
    print(f"  ✓ Shape: {seg_data.shape}")

    if seg_data.shape != img_data.shape:
        print("  ✗ ERROR: Shape mismatch between image and segmentation!")
        return

    # Prepare masks dict for extractor
    masks = {
        "organ_seg": seg_data
    }

    # ============================================================================
    # 2. Run HepatobiliaryExtractor
    # ============================================================================
    print_section("Running HepatobiliaryExtractor")

    # Get TotalSegmentator label mapping
    label_mapping = get_mapping("totalsegmentator")

    extractor = HepatobiliaryExtractor()

    try:
        features = extractor.extract(
            image_data=img_data,
            masks=masks,
            spacing=spacing,
            mapping=label_mapping,
            age=args.age
        )
        print("✓ Extraction completed successfully")
    except Exception as e:
        print(f"✗ ERROR during extraction: {e}")
        import traceback
        traceback.print_exc()
        return

    # ============================================================================
    # 3. Display Results
    # ============================================================================
    print_section("Extraction Results")

    print(f"\nGallbladder:")
    print(f"  Volume: {features.get('gb_volume_cc', 0):.2f} cc")
    print(f"  Mean HU: {features.get('gb_mean_hu', 0):.1f}")
    print(f"  Present: {features.get('gb_present', 0)}")

    print(f"\nLiver:")
    print(f"  Volume: {features.get('liver_volume_cc', 0):.2f} cc")
    print(f"  Mean HU: {features.get('liver_mean_hu', 0):.1f}")

    print(f"\nPancreas:")
    print(f"  Volume: {features.get('pancreas_volume_cc', 0):.2f} cc")
    print(f"  Mean HU: {features.get('pancreas_mean_hu', 0):.1f}")

    print(f"\nCommon Bile Duct (CBD):")
    print(f"  Mean diameter: {features.get('cbd_diam_mean_mm', 0):.2f} mm")
    print(f"  Max diameter: {features.get('cbd_diam_max_mm', 0):.2f} mm")
    print(f"  P90 diameter: {features.get('cbd_diam_p90_mm', 0):.2f} mm")
    print(f"  Trace confidence: {features.get('cbd_trace_confidence', 0):.2f}")
    print(f"  Failure mode: {features.get('cbd_failure_mode', 'unknown')}")

    print(f"\nIntrahepatic Duct (IHD):")
    print(f"  Max diameter: {features.get('ihd_max_diam_mm', 0):.2f} mm")

    # ============================================================================
    # 4. Save Outputs
    # ============================================================================
    print_section("Saving Outputs")

    # Save CT image in RAS orientation
    ct_ras_path = os.path.join(args.output_dir, "ct_image.nii.gz")
    save_nifti(img_data, ct_ras_path, affine, dtype=np.float32)
    print(f"  ✓ CT (RAS): {ct_ras_path}")

    # Save segmentation in RAS orientation
    seg_ras_path = os.path.join(args.output_dir, "seg_ras.nii.gz")
    save_nifti(seg_data, seg_ras_path, affine, dtype=np.uint8)
    print(f"  ✓ Segmentation (RAS): {seg_ras_path}")

    # Extract and save individual organ masks for visualization
    print_subsection("Extracting Organ Masks")

    # Get individual organ masks
    liver_mask = extractor._get_organ_mask(seg_data, "liver", label_mapping)
    pancreas_mask = extractor._get_organ_mask(seg_data, "pancreas", label_mapping)
    gb_mask = extractor._get_organ_mask(seg_data, "gallbladder", label_mapping)
    pv_mask = extractor._get_organ_mask(seg_data, "portal_vein_and_splenic_vein", label_mapping)

    voxel_vol_cc = np.prod(spacing) / 1000.0

    # Save individual masks
    organ_masks = {
        "liver_mask": liver_mask,
        "pancreas_mask": pancreas_mask,
        "gallbladder_mask": gb_mask,
        "portal_vein_mask": pv_mask
    }

    for name, mask in organ_masks.items():
        if mask is None or not np.any(mask):
            print(f"  {name}: NONE")
            continue
        out_path = os.path.join(args.output_dir, f"{name}.nii.gz")
        save_nifti(mask.astype(np.uint8), out_path, affine, dtype=np.uint8)
        vol_cc = np.count_nonzero(mask) * voxel_vol_cc
        print(f"  ✓ {name}: {vol_cc:.2f} cc -> {out_path}")

    # Extract and save Common Bile Duct (CBD) trace for visualization
    print_subsection("Extracting Common Bile Duct (CBD) Trace")

    cbd_failure = features.get('cbd_failure_mode', 'unknown')
    print(f"  Common bile duct tracing status: '{cbd_failure}'")

    if cbd_failure == 'none':
        # Access the CBD mask stored by the extractor
        if hasattr(extractor, '_cbd_mask') and extractor._cbd_mask is not None:
            cbd_mask = extractor._cbd_mask
            if np.any(cbd_mask):
                cbd_path = os.path.join(args.output_dir, "cbd_trace.nii.gz")
                save_nifti(cbd_mask.astype(np.uint8), cbd_path, affine, dtype=np.uint8)
                cbd_voxels = np.count_nonzero(cbd_mask)
                print(f"  ✓ Common bile duct trace: {cbd_voxels} voxels -> {cbd_path}")
                organ_masks["cbd_trace"] = cbd_mask
            else:
                print(f"  ✗ Common bile duct trace: Extractor stored empty mask")
        else:
            print(f"  ✗ Common bile duct trace: No mask stored by extractor")
    else:
        print(f"  ✗ Common bile duct trace: Skipped due to failure mode '{cbd_failure}'")

    # Create combined visualization mask
    print_subsection("Creating Combined Mask")

    combined = np.zeros(img_data.shape, dtype=np.uint8)
    label_map = {
        "liver_mask": 1,
        "pancreas_mask": 2,
        "portal_vein_mask": 3,
        "gallbladder_mask": 4,
        "cbd_trace": 5  # CBD trace gets highest priority (rendered on top)
    }

    # Add masks in order (CBD trace last so it's on top)
    for mask_name in ["liver_mask", "pancreas_mask", "portal_vein_mask", "gallbladder_mask", "cbd_trace"]:
        if mask_name in organ_masks:
            mask = organ_masks.get(mask_name)
            label_id = label_map.get(mask_name)
            if mask is not None and np.any(mask) and label_id is not None:
                combined[mask > 0] = label_id

    combined_path = os.path.join(args.output_dir, "combined_biliary.nii.gz")
    save_nifti(combined, combined_path, affine, dtype=np.uint8)
    print(f"  ✓ Combined mask: {combined_path}")

    # Save label legend
    legend = {
        "1": "Liver",
        "2": "Pancreas",
        "3": "Portal Vein & Splenic Vein",
        "4": "Gallbladder",
        "5": "CBD Trace (Common Bile Duct)"
    }
    legend_path = os.path.join(args.output_dir, "label_legend.json")
    with open(legend_path, "w") as f:
        json.dump(legend, f, indent=2)
    print(f"  ✓ Label legend: {legend_path}")

    # Save features as JSON
    features_path = os.path.join(args.output_dir, "cbd_features.json")
    with open(features_path, "w") as f:
        json.dump({k: to_python_scalar(v) for k, v in features.items()}, f, indent=2)
    print(f"  ✓ Features JSON: {features_path}")

    # Save features as CSV
    features_csv_path = os.path.join(args.output_dir, "cbd_features.csv")
    with open(features_csv_path, "w") as f:
        f.write("feature,value\n")
        for k, v in features.items():
            f.write(f"{k},{to_python_scalar(v)}\n")
    print(f"  ✓ Features CSV: {features_csv_path}")

    # ============================================================================
    # 5. Clinical Summary
    # ============================================================================
    print_section("Clinical Summary")

    cbd_failure = features.get('cbd_failure_mode', 'unknown')
    if cbd_failure == 'none':
        print(f"\n✓ Common Bile Duct (CBD) Successfully Traced")
        print(f"  Mean diameter: {features.get('cbd_diam_mean_mm', 0):.2f} mm")
        print(f"  P90 diameter: {features.get('cbd_diam_p90_mm', 0):.2f} mm")
        print(f"  Max diameter: {features.get('cbd_diam_max_mm', 0):.2f} mm")
        print(f"  Confidence: {features.get('cbd_trace_confidence', 0):.2f}")

        # Clinical interpretation
        p90_diam = features.get('cbd_diam_p90_mm', 0)
        if args.age:
            if args.age > 60:
                threshold = 8.0
            else:
                threshold = 6.0
            print(f"\n  Age-based normal threshold: {threshold} mm")
            if p90_diam > threshold:
                print(f"  ⚠ Common bile duct may be dilated (P90={p90_diam:.2f} mm > {threshold} mm)")
            else:
                print(f"  ✓ Common bile duct within normal limits (P90={p90_diam:.2f} mm <= {threshold} mm)")
    else:
        print(f"\n✗ Common Bile Duct Tracing Failed: {cbd_failure}")

    print(f"\nIntrahepatic Ducts:")
    ihd_diam = features.get('ihd_max_diam_mm', 0)
    print(f"  Max diameter: {ihd_diam:.2f} mm")
    if ihd_diam > 3.0:
        print(f"  ⚠ May indicate IHD dilation")
    else:
        print(f"  ✓ Within normal limits")

    # ============================================================================
    # 6. Visualization Instructions
    # ============================================================================
    print_section("Visualization in 3D Slicer / ITK-SNAP")

    print(f"\n1. Load CT: {ct_ras_path}")
    print(f"2. Load mask: {combined_path}")
    print(f"3. Both files are in RAS orientation for proper alignment")
    print(f"\nLabel legend:")
    for label_id, desc in legend.items():
        print(f"  {label_id}: {desc}")

    print("\n" + "=" * 60)
    print("Test completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()

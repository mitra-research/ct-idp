#!/usr/bin/env python3
"""
Appendix Feature Extraction - Localization Visualization Test

Tests the AppendixExtractor by visualizing the RLQ localization and saving
intermediate masks for inspection in 3D Slicer or ITK-SNAP.

Usage:
    python tests/test_appendix_localization.py \
        --image /path/to/ct.nii.gz \
        --seg /path/to/segmentation.nii.gz \
        --output_dir /path/to/output \
        --body /path/to/body_mask.nii.gz  # optional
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
from macroradiomics.extractors.appendix import AppendixExtractor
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
        description="Test AppendixExtractor with visualization output"
    )
    parser.add_argument("--image", required=True, help="Path to CT image NIfTI file")
    parser.add_argument("--seg", required=True, help="Path to segmentation NIfTI file")
    parser.add_argument("--output_dir", required=True, help="Output directory for masks and features")
    parser.add_argument("--body", required=False, help="Optional body mask NIfTI file")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print_section("Appendix Feature Extraction - RLQ Localization Test")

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

    # Body mask
    print_subsection("Preparing Masks")
    if args.body:
        print(f"Body mask: {args.body}")
        body_data, _, _ = load_nifti_as_ras(args.body, dtype=np.uint8)
        if body_data.shape != img_data.shape:
            print("  ✗ ERROR: Body mask shape mismatch!")
            return
        body_mask = (body_data > 0)  # Convert to binary
    else:
        print("Creating body mask from segmentation (seg > 0)")
        body_mask = (seg_data > 0)

    print(f"  ✓ Body mask voxels: {np.count_nonzero(body_mask)}")

    # Prepare masks dict for extractor
    masks = {
        "organ_seg": seg_data,
        "body": body_mask.astype(np.uint8)
    }

    # ============================================================================
    # 2. Run AppendixExtractor
    # ============================================================================
    print_section("Running AppendixExtractor")

    # Get TotalSegmentator label mapping
    label_mapping = get_mapping("totalsegmentator")

    extractor = AppendixExtractor()

    try:
        features = extractor.extract(
            image_data=img_data,
            masks=masks,
            spacing=spacing,
            mapping=label_mapping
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

    print(f"\nLocalization:")
    print(f"  RLQ Center X (voxel): {features.get('center_x_vox', 'N/A')}")
    print(f"  RLQ Center Y (voxel): {features.get('center_y_vox', 'N/A')}")
    print(f"  RLQ Center Z (voxel): {features.get('center_z_vox', 'N/A')}")
    print(f"  Localization Confidence: {features.get('appendix_loc_confidence', 0):.2f}")
    print(f"  Localization Method: {features.get('appendix_loc_method', 'unknown')}")

    print(f"\nRLQ Region Features:")
    print(f"  Fat Mean HU: {features.get('rlq_fat_mean_hu', 'N/A'):.1f}")
    print(f"  Fat Std HU: {features.get('rlq_fat_std_hu', 'N/A'):.1f}")
    print(f"  Stranding Volume (cc): {features.get('rlq_stranding_vol_cc', 0):.2f}")
    print(f"  Stranding Ratio: {features.get('rlq_stranding_ratio', 0):.3f}")
    print(f"  Fluid Volume (cc): {features.get('rlq_fluid_vol_cc', 0):.2f}")
    print(f"  Calcification (cc): {features.get('rlq_calcification_vol_cc', 0):.2f}")

    # ============================================================================
    # 4. Save Outputs
    # ============================================================================
    print_section("Saving Outputs")

    # Save CT image in RAS orientation
    ct_ras_path = os.path.join(args.output_dir, "ct_ras.nii.gz")
    save_nifti(img_data, ct_ras_path, affine, dtype=np.float32)
    print(f"  ✓ CT (RAS): {ct_ras_path}")

    # Extract and save individual organ masks for appendix visualization
    print_subsection("Extracting Relevant Anatomy Masks")

    # Get colon and small bowel masks
    colon_mask = extractor._get_organ_mask(seg_data, "colon", label_mapping)
    small_bowel_mask = extractor._get_organ_mask(seg_data, "small_bowel", label_mapping)

    voxel_vol_cc = np.prod(spacing) / 1000.0

    # Save individual masks
    anatomy_masks = {
        "colon_mask": colon_mask,
        "small_bowel_mask": small_bowel_mask,
    }

    for name, mask in anatomy_masks.items():
        if mask is None or not np.any(mask):
            print(f"  {name}: NONE")
            continue
        out_path = os.path.join(args.output_dir, f"{name}.nii.gz")
        save_nifti(mask.astype(np.uint8), out_path, affine, dtype=np.uint8)
        vol_cc = np.count_nonzero(mask) * voxel_vol_cc
        print(f"  ✓ {name}: {vol_cc:.2f} cc -> {out_path}")

    # Create RLQ region mask with bounding box
    print_subsection("Creating RLQ Localization Mask")

    rlq_center_x = features.get('center_x_vox', None)
    rlq_center_y = features.get('center_y_vox', None)
    rlq_center_z = features.get('center_z_vox', None)

    rlq_mask = np.zeros(img_data.shape, dtype=np.uint8)

    if rlq_center_x is not None and rlq_center_y is not None and rlq_center_z is not None:
        # Create a bounding box around the RLQ center (50mm in each direction)
        box_size_mm = 50
        box_size_vox = [max(1, int(round(box_size_mm / s))) for s in spacing]

        x_start = max(0, int(rlq_center_x - box_size_vox[0]))
        x_end = min(img_data.shape[0], int(rlq_center_x + box_size_vox[0] + 1))
        y_start = max(0, int(rlq_center_y - box_size_vox[1]))
        y_end = min(img_data.shape[1], int(rlq_center_y + box_size_vox[1] + 1))
        z_start = max(0, int(rlq_center_z - box_size_vox[2]))
        z_end = min(img_data.shape[2], int(rlq_center_z + box_size_vox[2] + 1))

        # Create filled bounding box (solid volume) so it appears in all slices.
        rlq_mask[x_start:x_end, y_start:y_end, z_start:z_end] = 1

        rlq_bbox_path = os.path.join(args.output_dir, "rlq_bounding_box.nii.gz")
        save_nifti(rlq_mask, rlq_bbox_path, affine, dtype=np.uint8)
        print(f"  ✓ RLQ bounding box ({box_size_mm}mm): {rlq_bbox_path}")
        print(f"    Center (voxels): ({rlq_center_x:.0f}, {rlq_center_y:.0f}, {rlq_center_z:.0f})")
    else:
        print(f"  ✗ RLQ localization failed - no bounding box created")

    # Create combined visualization mask
    print_subsection("Creating Combined Visualization Mask")

    combined = np.zeros(img_data.shape, dtype=np.uint8)
    label_map_viz = {
        "colon_mask": 1,
        "small_bowel_mask": 2,
    }

    for mask_name, label_id in label_map_viz.items():
        mask = anatomy_masks.get(mask_name)
        if mask is not None and np.any(mask):
            combined[mask > 0] = label_id

    # Add RLQ bounding box with label 3
    if np.any(rlq_mask):
        combined[rlq_mask > 0] = 3

    combined_path = os.path.join(args.output_dir, "combined_appendix_anatomy.nii.gz")
    save_nifti(combined, combined_path, affine, dtype=np.uint8)
    print(f"  ✓ Combined mask: {combined_path}")

    # Save label legend
    legend = {
        "1": "Colon",
        "2": "Small Bowel",
        "3": "RLQ Bounding Box (Predicted Appendix Location)"
    }
    legend_path = os.path.join(args.output_dir, "label_legend.json")
    with open(legend_path, "w") as f:
        json.dump(legend, f, indent=2)
    print(f"  ✓ Label legend: {legend_path}")

    # Save features as JSON
    features_path = os.path.join(args.output_dir, "appendix_features.json")
    with open(features_path, "w") as f:
        json.dump({k: to_python_scalar(v) for k, v in features.items()}, f, indent=2)
    print(f"  ✓ Features JSON: {features_path}")

    # Save features as CSV
    features_csv_path = os.path.join(args.output_dir, "appendix_features.csv")
    with open(features_csv_path, "w") as f:
        f.write("feature,value\n")
        for k, v in features.items():
            f.write(f"{k},{to_python_scalar(v)}\n")
    print(f"  ✓ Features CSV: {features_csv_path}")

    # ============================================================================
    # 5. Summary
    # ============================================================================
    print_section("Test Summary")

    print(f"\nAppendix Localization:")
    conf = features.get('appendix_loc_confidence', 0)
    method = features.get('appendix_loc_method', 'unknown')
    if conf > 0.5:
        print(f"  ✓ Successfully localized (confidence: {conf:.2f})")
        print(f"  Method: {method}")
        if rlq_center_x and rlq_center_y and rlq_center_z:
            print(f"  Location (voxels): ({rlq_center_x:.0f}, {rlq_center_y:.0f}, {rlq_center_z:.0f})")
    elif conf > 0:
        print(f"  ⚠ Low confidence localization ({conf:.2f})")
        print(f"  Method: {method}")
    else:
        print(f"  ✗ Localization failed")
        print(f"  Method attempted: {method}")

    print(f"\nExtracted {len(features)} features")

    print(f"\nVisualization in 3D Slicer/ITK-SNAP:")
    print(f"  1. Load CT: {ct_ras_path}")
    print(f"  2. Load combined mask: {combined_path}")
    print(f"  3. All files are in RAS orientation for proper alignment")
    print(f"\n  Label legend:")
    for label_id, desc in legend.items():
        print(f"    {label_id}: {desc}")
    print(f"\n  The bounding box (label 3) shows the predicted appendix location in the RLQ")

    print("\n" + "=" * 60)
    print("Test completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Vascular Feature Extraction - Visualization Test

Tests the VascularExtractor by visualizing aorta, portal vein, and IVC
segmentation and saving intermediate outputs for inspection.

Usage:
    python tests/test_vascular_visualization.py \
        --image /path/to/ct.nii.gz \
        --seg /path/to/segmentation.nii.gz \
        --output_dir /path/to/output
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
from macroradiomics.extractors.vascular import VascularExtractor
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
        description="Test VascularExtractor with visualization output"
    )
    parser.add_argument("--image", required=True, help="Path to CT image NIfTI file")
    parser.add_argument("--seg", required=True, help="Path to segmentation NIfTI file")
    parser.add_argument("--output_dir", required=True, help="Output directory for masks and features")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print_section("Vascular Feature Extraction - Visualization Test")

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
    # 2. Run VascularExtractor
    # ============================================================================
    print_section("Running VascularExtractor")

    # Get TotalSegmentator label mapping
    label_mapping = get_mapping("totalsegmentator")

    extractor = VascularExtractor()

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

    # Aorta features
    print(f"\nAorta:")
    print(f"  Volume: {features.get('aorta_volume_cc', 0):.2f} cc")
    print(f"  Length: {features.get('aorta_length_mm', 0):.1f} mm")
    print(f"  Max diameter: {features.get('aorta_max_diameter_mm', 0):.2f} mm")
    print(f"  Mean diameter: {features.get('aorta_mean_diameter_mm', 0):.2f} mm")
    print(f"  Mean HU: {features.get('aorta_mean_hu', 0):.1f}")
    print(f"  Std HU: {features.get('aorta_std_hu', 0):.1f}")
    print(f"  Heterogeneity (std): {features.get('aorta_heterogeneity_std', 0):.2f}")
    print(f"  Calcification volume: {features.get('aorta_calcification_vol_cc', 0):.2f} cc")

    # Portal vein features
    print(f"\nPortal Vein & Splenic Vein:")
    print(f"  Volume: {features.get('portal_vein_and_splenic_vein_volume_cc', 0):.2f} cc")
    print(f"  Length: {features.get('portal_vein_and_splenic_vein_length_mm', 0):.1f} mm")
    print(f"  Max diameter: {features.get('portal_vein_and_splenic_vein_max_diameter_mm', 0):.2f} mm")
    print(f"  Mean diameter: {features.get('portal_vein_and_splenic_vein_mean_diameter_mm', 0):.2f} mm")
    print(f"  Mean HU: {features.get('portal_vein_and_splenic_vein_mean_hu', 0):.1f}")
    print(f"  Std HU: {features.get('portal_vein_and_splenic_vein_std_hu', 0):.1f}")
    print(f"  Heterogeneity (std): {features.get('portal_vein_and_splenic_vein_heterogeneity_std', 0):.2f}")

    # IVC features
    print(f"\nInferior Vena Cava (IVC):")
    print(f"  Volume: {features.get('inferior_vena_cava_volume_cc', 0):.2f} cc")
    print(f"  Length: {features.get('inferior_vena_cava_length_mm', 0):.1f} mm")
    print(f"  Max diameter: {features.get('inferior_vena_cava_max_diameter_mm', 0):.2f} mm")
    print(f"  Mean diameter: {features.get('inferior_vena_cava_mean_diameter_mm', 0):.2f} mm")
    print(f"  Mean HU: {features.get('inferior_vena_cava_mean_hu', 0):.1f}")
    print(f"  Std HU: {features.get('inferior_vena_cava_std_hu', 0):.1f}")
    print(f"  Heterogeneity (std): {features.get('inferior_vena_cava_heterogeneity_std', 0):.2f}")

    # Cross-vessel ratios
    print(f"\nCross-Vessel Comparisons:")
    print(f"  Aorta/IVC diameter ratio: {features.get('aorta_ivc_diameter_ratio', 0):.2f}")
    print(f"  Aorta/Portal diameter ratio: {features.get('aorta_portal_diameter_ratio', 0):.2f}")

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

    # Extract and save individual vessel masks
    print_subsection("Extracting Vessel Masks")

    # Get individual vessel masks
    aorta_mask = extractor._get_organ_mask(seg_data, "aorta", label_mapping)
    pv_mask = extractor._get_organ_mask(seg_data, "portal_vein_and_splenic_vein", label_mapping)
    ivc_mask = extractor._get_organ_mask(seg_data, "inferior_vena_cava", label_mapping)

    voxel_vol_cc = np.prod(spacing) / 1000.0

    # Save individual masks
    vessel_masks = {
        "aorta_mask": aorta_mask,
        "portal_vein_mask": pv_mask,
        "ivc_mask": ivc_mask
    }

    for name, mask in vessel_masks.items():
        if mask is None or not np.any(mask):
            print(f"  {name}: NONE")
            continue
        out_path = os.path.join(args.output_dir, f"{name}.nii.gz")
        save_nifti(mask.astype(np.uint8), out_path, affine, dtype=np.uint8)
        vol_cc = np.count_nonzero(mask) * voxel_vol_cc
        print(f"  ✓ {name}: {vol_cc:.2f} cc -> {out_path}")

    # Create combined visualization mask
    print_subsection("Creating Combined Mask")

    combined = np.zeros(img_data.shape, dtype=np.uint8)
    label_map = {
        "aorta_mask": 1,
        "portal_vein_mask": 2,
        "ivc_mask": 3
    }

    for mask_name, label_id in label_map.items():
        mask = vessel_masks.get(mask_name)
        if mask is not None and np.any(mask):
            combined[mask > 0] = label_id

    combined_path = os.path.join(args.output_dir, "combined_vessels.nii.gz")
    save_nifti(combined, combined_path, affine, dtype=np.uint8)
    print(f"  ✓ Combined mask: {combined_path}")

    # Save label legend
    legend = {
        "1": "Aorta",
        "2": "Portal Vein & Splenic Vein",
        "3": "Inferior Vena Cava (IVC)"
    }
    legend_path = os.path.join(args.output_dir, "label_legend.json")
    with open(legend_path, "w") as f:
        json.dump(legend, f, indent=2)
    print(f"  ✓ Label legend: {legend_path}")

    # Save features as JSON
    features_path = os.path.join(args.output_dir, "vascular_features.json")
    with open(features_path, "w") as f:
        json.dump({k: to_python_scalar(v) for k, v in features.items()}, f, indent=2)
    print(f"  ✓ Features JSON: {features_path}")

    # Save features as CSV
    features_csv_path = os.path.join(args.output_dir, "vascular_features.csv")
    with open(features_csv_path, "w") as f:
        f.write("feature,value\n")
        for k, v in features.items():
            f.write(f"{k},{to_python_scalar(v)}\n")
    print(f"  ✓ Features CSV: {features_csv_path}")

    # ============================================================================
    # 5. Clinical Summary
    # ============================================================================
    print_section("Clinical Summary")

    # Aorta assessment
    print(f"\nAorta Assessment:")
    aorta_max_diam = features.get('aorta_max_diameter_mm', 0)
    if aorta_max_diam > 0:
        print(f"  Max diameter: {aorta_max_diam:.2f} mm")
        if aorta_max_diam > 30:
            print(f"  ⚠ Aortic dilation detected (>30mm)")
        else:
            print(f"  ✓ Within normal limits")

        aorta_calc = features.get('aorta_calcification_vol_cc', 0)
        if aorta_calc > 0:
            print(f"  Calcification: {aorta_calc:.2f} cc")
    else:
        print(f"  ✗ Aorta not found in segmentation")

    # Portal vein assessment
    print(f"\nPortal Vein Assessment:")
    pv_max_diam = features.get('portal_vein_and_splenic_vein_max_diameter_mm', 0)
    pv_mean_hu = features.get('portal_vein_and_splenic_vein_mean_hu', 0)
    if pv_max_diam > 0:
        print(f"  Max diameter: {pv_max_diam:.2f} mm")
        print(f"  Mean HU: {pv_mean_hu:.1f}")
        if pv_max_diam > 13:
            print(f"  ⚠ Portal vein dilation detected (>13mm)")
        else:
            print(f"  ✓ Diameter within normal limits")

        if pv_mean_hu < 50:
            print(f"  ⚠ Low HU may indicate poor contrast or thrombosis")
    else:
        print(f"  ✗ Portal vein not found in segmentation")

    # IVC assessment
    print(f"\nIVC Assessment:")
    ivc_max_diam = features.get('inferior_vena_cava_max_diameter_mm', 0)
    if ivc_max_diam > 0:
        print(f"  Max diameter: {ivc_max_diam:.2f} mm")
        if ivc_max_diam > 25:
            print(f"  ⚠ IVC dilation detected (>25mm)")
        else:
            print(f"  ✓ Within normal limits")
    else:
        print(f"  ✗ IVC not found in segmentation")

    # Heterogeneity assessment
    print(f"\nHeterogeneity Analysis (for thrombosis detection):")
    aorta_het = features.get('aorta_heterogeneity_std', 0)
    pv_het = features.get('portal_vein_and_splenic_vein_heterogeneity_std', 0)
    ivc_het = features.get('inferior_vena_cava_heterogeneity_std', 0)
    print(f"  Aorta heterogeneity: {aorta_het:.2f}")
    print(f"  Portal vein heterogeneity: {pv_het:.2f}")
    print(f"  IVC heterogeneity: {ivc_het:.2f}")
    print(f"  (Higher values may indicate focal pathology)")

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

    print(f"\nLook for:")
    print(f"  - Aorta: Should run vertically through chest and abdomen")
    print(f"  - Portal vein: Should be in liver region")
    print(f"  - IVC: Should run parallel to aorta on right side")

    print("\n" + "=" * 60)
    print("Test completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()

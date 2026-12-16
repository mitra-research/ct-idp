# MacroRadiomics Tests

This directory contains test scripts for validating and visualizing MacroRadiomics extractors.

## Test Scripts

### Appendix Localization Test

Tests the AppendixExtractor by visualizing RLQ localization and saving intermediate outputs.

**Usage:**
```bash
python tests/test_appendix_localization.py \
    --image /path/to/ct.nii.gz \
    --seg /path/to/segmentation.nii.gz \
    --output_dir /path/to/output \
    --body /path/to/body_mask.nii.gz  # optional
```

**Outputs:**
- `ct_ras.nii.gz` - CT image in RAS orientation
- `seg_ras.nii.gz` - Segmentation in RAS orientation
- `body_mask.nii.gz` - Body mask
- `appendix_features.json` - Extracted features as JSON
- `appendix_features.csv` - Extracted features as CSV

**Visualization:**
Load the CT and segmentation files in 3D Slicer or ITK-SNAP to visualize the RLQ region.

---

### CBD Visualization Test

Tests the HepatobiliaryExtractor by visualizing CBD tracing and biliary system.

**Usage:**
```bash
python tests/test_cbd_visualization.py \
    --image /path/to/ct.nii.gz \
    --seg /path/to/segmentation.nii.gz \
    --output_dir /path/to/output \
    --age 65  # optional, affects CBD diameter threshold
```

**Outputs:**
- `ct_image.nii.gz` - CT image in RAS orientation
- `seg_ras.nii.gz` - Segmentation in RAS orientation
- `liver_mask.nii.gz`, `pancreas_mask.nii.gz`, `gallbladder_mask.nii.gz`, `portal_vein_mask.nii.gz` - Individual organ masks
- `combined_biliary.nii.gz` - Multi-label combined mask for visualization
- `label_legend.json` - Legend for combined mask labels
- `cbd_features.json` - Extracted features as JSON
- `cbd_features.csv` - Extracted features as CSV

**Visualization:**
Load the CT and combined mask in 3D Slicer or ITK-SNAP to visualize CBD tracing, porta hepatis ROI, and pancreas head ROI.

---

### Vascular Visualization Test

Tests the VascularExtractor by visualizing aorta, portal vein, and IVC.

**Usage:**
```bash
python tests/test_vascular_visualization.py \
    --image /path/to/ct.nii.gz \
    --seg /path/to/segmentation.nii.gz \
    --output_dir /path/to/output
```

**Outputs:**
- `ct_image.nii.gz` - CT image in RAS orientation
- `seg_ras.nii.gz` - Segmentation in RAS orientation
- `aorta_mask.nii.gz`, `portal_vein_mask.nii.gz`, `ivc_mask.nii.gz` - Individual vessel masks
- `combined_vessels.nii.gz` - Multi-label combined mask for visualization
- `label_legend.json` - Legend for combined mask labels
- `vascular_features.json` - Extracted features as JSON
- `vascular_features.csv` - Extracted features as CSV

**Visualization:**
Load the CT and combined mask in 3D Slicer or ITK-SNAP to visualize vessel segmentation, diameter measurements, and detect potential pathology (aneurysm, thrombosis, calcification).

## Adding New Tests

To add a new test script:

1. Create a new Python file in this directory (e.g., `test_extractor_name.py`)
2. Import from `macroradiomics` package:
   ```python
   from macroradiomics.io import load_nifti_as_ras, save_nifti
   from macroradiomics.extractors.your_extractor import YourExtractor
   ```
3. Follow the same pattern as existing tests
4. Document usage in this README

## Test Data

Test scripts expect real medical imaging data (NIfTI format). You need to provide:
- CT images (`.nii.gz`)
- Segmentation masks (TotalSegmentator format recommended)
- Optional: body masks, cyst masks, etc.

**Note:** Do not commit actual medical imaging data to the repository.

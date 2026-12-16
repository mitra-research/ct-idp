# CT-IDP: Quantitative CT Image-Derived Phenotypes

Official scientific implementation and **MITRA Live Paper** package for **CT-IDP** (*Radiology: Artificial Intelligence*), providing 9 specialized 3D anatomical/pathological CT phenotype extractors, sparse interpretable 30-disease classification with exact additive log-odds attribution, and genuine manuscript result recomputation.

- **GitHub Repository:** [`mitrasilico/ct-idp`](https://github.com/mitrasilico/ct-idp) (`Apache-2.0`)
- **Bundled Model Variant:** `merlin-30d-v2` (`120 KB` aggregate linear coefficients + MERLIN training z-score normalization statistics; zero patient data, works 100% offline out-of-the-box).
- **Published Segmentation Configuration:** `TotalSegmentator >= 2.5.0` (`task="total"` at `1.5 mm` [117 structures] + `task="body"` at `6.0 mm` + `task="kidney_cysts"` at `1.5 mm`, all `Apache-2.0`).

---

## Verified Scientific Benchmarks (Live Model Inference + 2,000-Resample Bootstrap)

| Evaluation Cohort | Prespecified Findings | Evaluable Exams | Macro-AUROC (95% CI) | Macro-AP | Reproducibility Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Stanford MERLIN** *(Manuscript Table 3)* | `22` | `5,082` (`SHA-256: 65c040c8...`) | **`0.897`** (`0.8965`) | **`0.713`** | Recomputable via `recompute_cohort_evaluation` (DUA-gated data) |
| **Stanford MERLIN** *(Full Modeled Set)* | `30` | `5,082` (`SHA-256: 65c040c8...`) | **`0.8444`** (`0.844411`) | `0.586` | Recomputable via `recompute_cohort_evaluation` (DUA-gated data) |
| **AMOS-MM / FLARE24** *(External Test)* | `8` | `1,107` | **`0.780`** (`0.763–0.797`) | **`0.399`** | Recomputable out-of-the-box from public benchmark (`CC-BY-NC-SA 4.0`) |
| **Private Institutional** *(External Test)* | `21` | `1,487` / `2,000` | `0.877` (`0.864–0.889`) | `0.760` | Historical institutional audit (patient-level artifacts non-redistributable) |

---

## Installation

```bash
# Core package: Mode 1 (precomputed features) + Mode 2 (CT + masks) + Reproducibility
pip install ".[parquet]"

# Optional full Raw-CT mode (installs PyTorch + TotalSegmentator >= 2.5.0)
pip install ".[parquet,raw-ct]"
```

---

## Three Standalone Inference Entry Points

### 1. Precomputed Quantitative Features $\rightarrow$ Disease Predictions (~2 ms CPU)
```python
from ct_idp import predict_from_features

result = predict_from_features("features.parquet", disease_subset="all_30", top_k_contributors=5)
case0 = result["cases"][0]
print(case0["manuscript_22_probabilities"]["hepatomegaly"])
print(case0["explanations"]["hepatomegaly"]["top_contributors"])
```
```bash
ct-idp-infer --mode features --features features.parquet --output-json predictions.json --output-csv predictions.csv
```

### 2. CT NIfTI + Compatible Segmentation Masks $\rightarrow$ Features $\rightarrow$ Predictions (CPU)
```python
from ct_idp import predict_from_ct_and_masks

result = predict_from_ct_and_masks(
    ct_path="scan.nii.gz",
    organ_seg_path="totalseg_total.nii.gz",
    body_mask_path="totalseg_body.nii.gz",
    kidney_cyst_mask_path="totalseg_kidney_cysts.nii.gz",
)
```
```bash
ct-idp-infer --mode masks --ct scan.nii.gz --seg totalseg_total.nii.gz --body totalseg_body.nii.gz --cysts totalseg_kidney_cysts.nii.gz --output-json result.json
```

### 3. Raw CT NIfTI $\rightarrow$ `1.5 mm` RAS Resampling $\rightarrow$ TotalSegmentator $\rightarrow$ Features $\rightarrow$ Predictions (GPU Recommended)
```python
from ct_idp import predict_from_raw_ct

# Automatically canonicalizes to RAS and resamples to 1.5 mm isotropic (matching TotalSegmentator's operating grid)
result = predict_from_raw_ct(ct_path="scan.nii.gz", device="gpu", totalseg_fast=False, resample_mm=1.5)
```
```bash
ct-idp-infer --mode raw-ct --ct scan.nii.gz --device gpu --resample-mm 1.5 --output-json result.json
```

---

## Genuine Scientific Result Recomputation

```bash
# 1. Recompute Manuscript Table S8 model sparsity & active feature weights (zero dataset needed)
ct-idp-reproduce --task sparsity --output-json sparsity_s8.json

# 2. Recompute Manuscript Table 3 AMOS-MM external validation (n=1,107, 8 findings, 2,000 bootstraps)
ct-idp-reproduce --task amos --features amos_mm_active_features.parquet --labels amos_mm_labels_8d.csv --output-json amos_table3.json

# 3. Recompute Manuscript Figure 3D AMOS renal-cyst bilateral volume stratification
ct-idp-reproduce --task amos-renal-cyst --features amos_mm_active_features.parquet --labels amos_mm_labels_8d.csv --output-json amos_fig3d.json

# 4. Recompute Manuscript Table 3 MERLIN internal test split (n=5,082, 22 findings, SHA-256 verified)
ct-idp-reproduce --task merlin-22 --features merlin_features.parquet --labels zero_shot_findings_disease_cls.csv --split-ids splits/test_ids.txt --output-json merlin_table3.json
```

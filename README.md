# CT-IDP: Quantitative CT Image-Derived Phenotypes

Official implementation and **Live Paper** benchmark package for **CT-IDP** (*Radiology: Artificial Intelligence*), providing 3D anatomical/pathological phenotype extraction from segmented CT volumes and sparse, transparent 30-disease classification with exact per-feature log-odds attribution.

- **Pretrained Weights & Normalization Stats:** [`lavsendahal/ct-idp`](https://huggingface.co/lavsendahal/ct-idp) (`merlin-30d-v2`)
- **Segmentation Backends:** `totalsegmentator` (default for exact Live Paper reproduction), `dukeseg2` (`117/117` mapped from unified 500-structure SNOMED-CT ontology), or custom CSV (`id,organ_name`).

---

## Verified MERLIN Live Paper Benchmark (`n = 5,082` Official Test Split)

Split file `splits/test_ids.txt` SHA-256: `65c040c828c0008f6902496e30da63a9588a62cc2cd6eef6d0a89fce495c84b2`

| Variant | Segmentation Backend (Published) | Findings | Test Macro-AUROC (`n = 5,082`) | Attribution |
| :--- | :--- | :---: | :---: | :--- |
| **`merlin-30d-v2`** | TotalSegmentator v2 (`117` classes + body + cysts) | `30` | **`0.8444`** (`0.844411`) | Exact additive log-odds (`mL`, `mm`, `HU`) |

---

## Repository Structure

```text
ct-idp/
├── pyproject.toml                  # Installable package (`pip install -e .`)
├── CITATION.cff                    # Citation metadata
├── mitra.yaml                      # MITRA v1.2 scientific contract
├── configs/                        # Dataset configs, elastic-net hyperparams & model_registry.yaml
├── splits/                         # Official MERLIN train (15,175) / val (5,018) / test (5,082) IDs
├── src/ct_idp/
│   ├── extraction/                 # 9 specialized 3D CT phenotype extractors + ontology mappings
│   ├── classification/             # 3-stage correlation pruning + 5-fold elastic-net CV pipeline
│   └── hub.py                      # HuggingFace Hub & local pretrained classifier + case explainer
├── scripts/
│   ├── extract_phenotypes.py       # Single-CT or parallel CSV batch 3D phenotype extraction
│   ├── infer.py                    # End-to-end or table-based 30-disease prediction & attribution
│   ├── verify_live_paper.py        # 1-command MERLIN n=5,082 cryptographic benchmark reproduction
│   ├── train_cv.py                 # Full 3-stage elastic-net CV training entrypoint
│   └── push_to_hub.py              # Stage & publish clean weights to HuggingFace Hub
└── tests/                          # Contract, ontology mapping & pretrained weight unit tests
```

---

## Installation & Quickstart

```bash
pip install -e .
```

### 1. Direct End-to-End Inference on a New CT Scan
```bash
# Default published configuration (TotalSegmentator v2 masks)
python scripts/infer.py \
  --ct scan.nii.gz \
  --seg totalseg_multilabel.nii.gz \
  --body body.nii.gz \
  --output predictions.csv \
  --explain-json explanations.json

# Future / experimental configuration using DukeSeg 2.0 masks (multilabel NIfTI or output directory)
python scripts/infer.py \
  --ct scan.nii.gz \
  --seg dukeseg2_masks_dir/ \
  --segmentation-type dukeseg2 \
  --output predictions.csv
```

### 2. Batch Phenotype Extraction + Python API
```bash
python scripts/extract_phenotypes.py \
  --cases-csv cases.csv \
  --segmentation-type totalsegmentator \
  --n-jobs 8 \
  --output features.parquet
```

```python
import pandas as pd
from ct_idp import CTIDPClassifier

clf = CTIDPClassifier.from_pretrained("lavsendahal/ct-idp", variant="merlin-30d-v2")
features_df = pd.read_parquet("features.parquet").set_index("case_id")
probs = clf.predict_proba(features_df)
explanation = clf.explain_case(features_df.iloc[0], disease="hepatomegaly", top_k=5)
```

### 3. Reproduce the Published MERLIN Live Paper Table (`n = 5,082`)
```bash
python scripts/verify_live_paper.py \
  --features /path/to/merlin/features_combined.parquet \
  --labels /path/to/merlin/zero_shot_findings_disease_cls.csv
```

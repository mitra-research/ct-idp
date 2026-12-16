# CT-IDP: Quantitative CT Image-Derived Phenotypes & Sparse Interpretable Disease Classification

Official unified repository for **CT-IDP** (*Radiology: Artificial Intelligence*), integrating:
1. **`ct_idp.extraction`** — 9 specialized 3D anatomical and pathological CT phenotype extractors (`OrganMorphology`, `Cardiothoracic`, `Hepatobiliary`, `Vascular`, `Bowel`, `FluidGas`, `Bone`, `Kidney`, `Appendix`).
2. **`ct_idp.classification`** — Dataset-agnostic 3-stage interpretable ML pipeline (`|r| > 0.95` correlation pruning $\rightarrow$ 5-fold stratified elastic-net CV selection $\rightarrow$ balanced SAGA logistic regression).
3. **`ct_idp.hub`** — Standardized **MITRA & HuggingFace Hub** inference interface (`CTIDPClassifier.from_pretrained("lavsendahal/ct-idp")`).

---

## Repository Architecture

```text
ct-idp/
├── pyproject.toml               # Installable MITRA SDK package (`pip install -e .`)
├── mitra.yaml                   # MITRA v1.2 project contract
├── PROJECT_STATE.md             # Verified cohort & benchmark ledger
├── SPECIFICATION.md             # Mathematical & extractor specification
├── SECURITY.md                  # Zero-PHI & split-hygiene guardrails
├── configs/                     # Dataset YAML, hyperparameters & HF model_registry.yaml
├── src/ct_idp/
│   ├── extraction/              # 9 organ-system 3D CT phenotype extractors
│   ├── classification/          # Sparse elastic-net CV modeling pipeline
│   └── hub.py                   # HuggingFace Hub & local pretrained loader + case explainer
├── scripts/                     # Clean CLI entrypoints (infer.py, train_cv.py, push_to_hub.py)
├── slurm/                       # Cluster batch scripts
├── tests/                       # Automated SDK & checkpoint verification tests
└── paper/                       # (Gitignored; synced to Google Drive) Manuscript tables, CLAIM audit & figure scripts
```

## Quickstart

```bash
pip install -e .

# Stage or push published weights to HuggingFace Hub (lavsendahal/ct-idp)
python scripts/push_to_hub.py --export-dir /scratch/railabs/ld258/hf_releases/ct-idp

# Run interpretable 30-disease inference
python scripts/infer.py --features features.parquet --output predictions.csv
```

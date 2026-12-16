# CT-IDP Living Project State

## 1. Unified Codebase Status
- **Unified Package:** `ct-idp` (`src/ct_idp/{extraction, classification, hub.py}`), unifying `PhenoCT` (`MacroRadiomics`) and `IDP-Net` into one MITRA-compliant repository with full backward compatibility (`import macroradiomics`, `import phenoct`).
- **HuggingFace Release Bundle:** Staged at `/scratch/railabs/ld258/hf_releases/ct-idp` for `lavsendahal/ct-idp` (`merlin-30d-v2` and `merlin-ascites-v1`).

## 2. Verified Benchmark Results
- **MERLIN Cohort:** `15,175` train / `5,018` val / `5,082` test abdominal CT exams.
  - **30-Disease Sparse CT-IDP Test Macro-AUROC:** **`0.8444`** (e.g., `hepatomegaly = 0.9363`, exact additive log-odds feature attribution).
- **External Validation Cohorts:**
  - **Duke External Cohort:** `n = 2,000` exams (`1,487` with $\ge 1$ binary consensus finding across dual report-extraction pipelines, `94.2%` concordance).
  - **AMOS External Cohort:** `n = 1,107` exams (`8` harmonized findings + dedicated renal cyst sensitivity audit).

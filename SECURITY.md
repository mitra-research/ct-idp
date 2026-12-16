# Security & Zero-PHI Policy (`CT-IDP`)

1. **Zero PHI in Git or HuggingFace Releases:** Never commit patient DICOM/NIfTI volumes, clinical radiology reports, MRNs, accession numbers, or patient-level feature Parquet/CSV files.
2. **Public Model Weights Contract:** Published `model_weights.json` and `feature_stats.json` contain exclusively population-aggregate feature means/SDs and sparse linear coefficients (`30` diseases).
3. **Manuscript Isolation:** `/paper/` is strictly `.gitignore`-excluded from code Git and synced exclusively through MITRA's zero-PHI Google Drive artifact sink.

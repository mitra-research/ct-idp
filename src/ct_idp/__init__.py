"""
CT-IDP: Quantitative CT Image-Derived Phenotyping & Sparse Interpretable Disease Classification.

Public Scientific API (Live Paper & Hugging Face Release):
  - Standalone Inference:
      * `predict_from_features(...)`
      * `predict_from_ct_and_masks(...)`
      * `predict_from_raw_ct(...)`
      * `compute_conditional_response_curve(...)`
      * `CTIDPClassifier`
  - Scientific Reproducibility:
      * `recompute_cohort_evaluation(...)`
      * `recompute_amos_renal_cyst_stratification(...)`
      * `recompute_merlin_phenotype_stratified_table(...)`
      * `recompute_model_sparsity_summary(...)`
"""

from __future__ import annotations

__version__ = "1.0.0"

from . import classification, extraction, inference, reproducibility
from .hub import BUNDLED_ARTIFACTS_DIR, CTIDPClassifier, DEFAULT_HF_REPO
from .inference import (
    AMOS_8_DISEASES,
    DISPLAY_NAMES,
    MANUSCRIPT_22_DISEASES,
    MANUSCRIPT_PILLARS,
    SCHEMA_VERSION,
    build_published_extractors,
    compute_conditional_response_curve,
    predict_from_ct_and_masks,
    predict_from_features,
    predict_from_raw_ct,
    resample_ct_to_spacing,
    run_totalsegmentator_for_ct_idp,
    validate_ct_nifti,
    validate_segmentation_masks,
)
from .reproducibility import (
    OFFICIAL_MERLIN_TEST_SPLIT_SHA256,
    recompute_amos_renal_cyst_stratification,
    recompute_cohort_evaluation,
    recompute_merlin_phenotype_stratified_table,
    recompute_model_sparsity_summary,
)

__all__ = [
    "__version__",
    "SCHEMA_VERSION",
    "DEFAULT_HF_REPO",
    "BUNDLED_ARTIFACTS_DIR",
    "MANUSCRIPT_22_DISEASES",
    "MANUSCRIPT_PILLARS",
    "AMOS_8_DISEASES",
    "DISPLAY_NAMES",
    "OFFICIAL_MERLIN_TEST_SPLIT_SHA256",
    "extraction",
    "classification",
    "inference",
    "reproducibility",
    "CTIDPClassifier",
    "build_published_extractors",
    "validate_ct_nifti",
    "resample_ct_to_spacing",
    "validate_segmentation_masks",
    "run_totalsegmentator_for_ct_idp",
    "predict_from_features",
    "predict_from_ct_and_masks",
    "predict_from_raw_ct",
    "compute_conditional_response_curve",
    "recompute_cohort_evaluation",
    "recompute_amos_renal_cyst_stratification",
    "recompute_merlin_phenotype_stratified_table",
    "recompute_model_sparsity_summary",
]

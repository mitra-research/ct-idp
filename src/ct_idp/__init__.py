"""
CT-IDP: Quantitative CT Image-Derived Phenotyping & Sparse Interpretable Disease Classification.

Unified SDK combining:
  - `ct_idp.extraction`: 9 specialized 3D anatomical & pathological CT phenotype extractors
  - `ct_idp.classification`: Correlation-pruned 5-fold elastic-net CV interpretable classifier (IDP-Net)
  - `ct_idp.hub`: MITRA & HuggingFace Hub model loader (`CTIDPClassifier.from_pretrained`)
"""

from __future__ import annotations

__version__ = "1.0.0"

from . import extraction
from . import classification
from .hub import CTIDPClassifier, DEFAULT_HF_REPO

__all__ = [
    "__version__",
    "extraction",
    "classification",
    "CTIDPClassifier",
    "DEFAULT_HF_REPO",
]

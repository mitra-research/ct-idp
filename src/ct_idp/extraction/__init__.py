"""
CT-IDP 3D Quantitative Phenotype Extraction Subpackage.

Provides 9 specialized organ-system 3D CT phenotype extractors, memory-efficient
RAS NIfTI loading, and multi-ontology segmentation label mappings.

Usage:
    from ct_idp.extraction import io, constants, batch
    from ct_idp.extraction.extractors import OrganMorphologyExtractor
"""

__version__ = "1.0.0"
__author__ = "Lavsen Dahal"

from . import io
from . import constants
from . import batch

__all__ = [
    "io",
    "constants",
    "batch",
    "__version__",
]

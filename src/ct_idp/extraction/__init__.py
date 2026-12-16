"""
RadioPriors - Medical Image Feature Extraction Package

A Python package for extracting radiological features from CT scans with
segmentation masks. Supports batch processing and multiple segmentation
model mappings.

Main Components:
- Feature Extractors: Organ-specific feature extraction
- I/O: Memory-optimized NIfTI loading
- Constants: Segmentation label mappings

Usage:
    from macroradiomics import io, constants
    from macroradiomics.extractors import ...

Version: 0.1.0
"""

__version__ = "0.1.0"
__author__ = "RadioPriors Contributors"

# Make main modules easily accessible
from . import io
from . import constants
from . import batch

__all__ = [
    "io",
    "constants",
    "batch",
    "__version__",
]

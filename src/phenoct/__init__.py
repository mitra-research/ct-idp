"""Backward-compatibility alias mapping `phenoct` -> `ct_idp.extraction`."""
import sys
import ct_idp.extraction as _ext
from ct_idp.extraction import *  # noqa: F401,F403

sys.modules.setdefault("phenoct.io", _ext.io)
sys.modules.setdefault("phenoct.constants", _ext.constants)
sys.modules.setdefault("phenoct.batch", _ext.batch)
sys.modules.setdefault("phenoct.extractors", _ext.extractors)

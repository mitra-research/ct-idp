"""Backward-compatibility alias mapping `macroradiomics` -> `ct_idp.extraction`."""
import sys
import ct_idp.extraction as _ext
from ct_idp.extraction import *  # noqa: F401,F403

sys.modules.setdefault("macroradiomics.io", _ext.io)
sys.modules.setdefault("macroradiomics.constants", _ext.constants)
sys.modules.setdefault("macroradiomics.batch", _ext.batch)
sys.modules.setdefault("macroradiomics.extractors", _ext.extractors)

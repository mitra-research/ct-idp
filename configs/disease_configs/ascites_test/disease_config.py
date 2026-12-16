"""
Ascites-only disease config using improved FluidGasExtractor features.
Used to test new ascites features (with body-wall exclusion + CC filtering).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class DiseaseConfig:
    scalar_features: List[str] = field(default_factory=list)
    derived_features: List[str] = field(default_factory=list)


DISEASE_CONFIGS: Dict[str, DiseaseConfig] = {
    "ascites": DiseaseConfig(
        scalar_features=[
            "ascites_volume_cc",
            "ascites_largest_component_cc",
            "global_fluid_ratio",
            "pleural_effusion_volume_cc",
            "subcutaneous_fat_mean_hu",
            "total_body_volume_cc",
        ],
    ),
}

ALL_DISEASES = list(DISEASE_CONFIGS.keys())

"""Automated contract, ontology mapping, and pretrained-weights verification tests for CT-IDP."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_unified_imports_and_ontology_mappings() -> None:
    import ct_idp
    from ct_idp.extraction import batch, constants, io
    from ct_idp.extraction.extractors import (
        AppendixExtractor,
        BoneExtractor,
        BowelExtractor,
        CardiothoracicExtractor,
        FluidGasExtractor,
        HepatobiliaryExtractor,
        KidneyExtractor,
        OrganMorphologyExtractor,
        VascularExtractor,
    )
    import macroradiomics
    import phenoct

    assert hasattr(ct_idp, "CTIDPClassifier")
    assert macroradiomics.io is io
    assert phenoct.constants is constants

    ts_map = constants.get_mapping("totalsegmentator")
    ds_map = constants.get_mapping("dukeseg2")
    assert constants.validate_mapping(ts_map)
    assert constants.validate_mapping(ds_map)
    assert len(ts_map) == 117
    assert set(ts_map.values()) == set(ds_map.values())

    for cls in (
        OrganMorphologyExtractor,
        CardiothoracicExtractor,
        HepatobiliaryExtractor,
        KidneyExtractor,
        AppendixExtractor,
        BowelExtractor,
        FluidGasExtractor,
        VascularExtractor,
        BoneExtractor,
    ):
        assert cls() is not None


def test_dataset_config_portable_loading() -> None:
    from ct_idp.classification.data.loader import DataLoader, load_dataset_config

    cfg = load_dataset_config(ROOT / "configs" / "datasets" / "merlin.yaml")
    loader = DataLoader(cfg, project_root=ROOT)
    splits = loader.load_splits()
    assert len(splits["train"]) == 15175
    assert len(splits["val"]) == 5018
    assert len(splits["test"]) == 5082


def test_pretrained_hf_bundle_inference_and_explanation() -> None:
    from ct_idp import CTIDPClassifier

    bundle_dir = Path(os.environ.get("CT_IDP_RELEASE_DIR", str(ROOT / "releases" / "ct-idp")))
    if not (bundle_dir / "merlin-30d-v2" / "model_weights.json").exists():
        pytest.skip(f"Local CT-IDP release bundle not staged at {bundle_dir}")

    clf = CTIDPClassifier.from_pretrained(bundle_dir, variant="merlin-30d-v2")
    assert len(clf.diseases) == 30
    assert abs(clf.config["test_macro_auroc"] - 0.8444) < 1e-3

    avg_row = {k: v["mean"] for k, v in clf.feature_stats.items()}
    enlarged_liver = dict(avg_row)
    enlarged_liver["liver_volume_cc"] = avg_row["liver_volume_cc"] + 3.0 * clf.feature_stats["liver_volume_cc"]["std"]
    enlarged_liver["liver_to_body_ratio"] = avg_row["liver_to_body_ratio"] + 3.0 * clf.feature_stats["liver_to_body_ratio"]["std"]

    df = pd.DataFrame([avg_row, enlarged_liver], index=["case_avg", "case_big_liver"])
    probs = clf.predict_proba(df)
    assert probs.shape == (2, 30)
    assert float(probs.loc["case_big_liver", "hepatomegaly"]) > float(probs.loc["case_avg", "hepatomegaly"])

    expl = clf.explain_case(enlarged_liver, disease="hepatomegaly", top_k=3)
    assert abs(expl["probability"] - float(probs.loc["case_big_liver", "hepatomegaly"])) < 1e-3
    assert len(expl["top_contributors"]) == 3

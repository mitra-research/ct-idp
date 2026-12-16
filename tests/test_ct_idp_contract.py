"""Automated contract & pretrained-weights verification tests for unified CT-IDP."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_unified_imports_and_legacy_shims() -> None:
    import ct_idp
    from ct_idp.extraction import batch, constants, io
    from ct_idp.extraction.extractors import (
        OrganMorphologyExtractor,
        CardiothoracicExtractor,
        HepatobiliaryExtractor,
        VascularExtractor,
        BowelExtractor,
        FluidGasExtractor,
        BoneExtractor,
        KidneyExtractor,
        AppendixExtractor,
    )
    import macroradiomics
    import phenoct

    assert hasattr(ct_idp, "CTIDPClassifier")
    assert macroradiomics.io is io
    assert phenoct.constants is constants
    assert OrganMorphologyExtractor is not None


def test_pretrained_hf_bundle_inference_and_explanation() -> None:
    from ct_idp import CTIDPClassifier

    bundle_dir = Path("/scratch/railabs/ld258/hf_releases/ct-idp")
    assert (bundle_dir / "merlin-30d-v2" / "model_weights.json").exists(), "Run scripts/push_to_hub.py first"

    clf = CTIDPClassifier.from_pretrained(bundle_dir, variant="merlin-30d-v2")
    assert len(clf.diseases) == 30
    assert abs(clf.config["test_macro_auroc"] - 0.8444) < 1e-3

    # Construct a synthetic 2-patient table (one average patient z=0, one enlarged liver)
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

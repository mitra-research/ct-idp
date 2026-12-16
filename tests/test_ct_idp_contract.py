"""Comprehensive contract, standalone inference, input-validation, and reproducibility tests for CT-IDP."""

from __future__ import annotations

from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_unified_imports_and_ontology_mappings() -> None:
    import ct_idp
    from ct_idp.extraction import batch, constants, io

    for sym in (
        "CTIDPClassifier",
        "CTIDPDINOv3Classifier",
        "resample_ct_to_spacing",
        "preprocess_ct_for_dinov3",
        "predict_from_features",
        "predict_from_ct_and_masks",
        "predict_from_raw_ct",
        "predict_dinov3_from_ct",
        "predict_head_to_head_from_ct",
        "compute_conditional_response_curve",
        "recompute_cohort_evaluation",
        "recompute_paired_ct_idp_vs_dinov3",
        "recompute_amos_renal_cyst_stratification",
        "recompute_merlin_phenotype_stratified_table",
        "recompute_model_sparsity_summary",
    ):
        assert hasattr(ct_idp, sym), f"Missing public symbol {sym}"

    ts_map = constants.get_mapping("totalsegmentator")
    ds_map = constants.get_mapping("dukeseg2")
    assert constants.validate_mapping(ts_map)
    assert constants.validate_mapping(ds_map)
    assert len(ts_map) == 117
    assert set(ts_map.values()) == set(ds_map.values())
    assert io is not None and batch is not None


def test_bundled_weights_and_predict_from_features() -> None:
    from ct_idp import CTIDPClassifier, MANUSCRIPT_22_DISEASES, predict_from_features

    clf = CTIDPClassifier.from_pretrained()
    assert len(clf.diseases) == 30
    assert len(clf.required_features) == 331

    avg_row = {"case_id": "case_avg", **{k: v["mean"] for k, v in clf.feature_stats.items()}}
    big_liver = dict(avg_row)
    big_liver["case_id"] = "case_big_liver"
    big_liver["liver_volume_cc"] = avg_row["liver_volume_cc"] + 3.0 * clf.feature_stats["liver_volume_cc"]["std"]
    big_liver["liver_to_body_ratio"] = avg_row["liver_to_body_ratio"] + 3.0 * clf.feature_stats["liver_to_body_ratio"]["std"]

    res = predict_from_features(pd.DataFrame([avg_row, big_liver]), top_k_contributors=3)
    assert res["schema_version"] == "ct_idp.inference.v1"
    assert res["entry_point"] == "predict_from_features"
    assert res["n_cases"] == 2
    assert res["validation"]["n_present_model_features"] == 331
    assert not res["validation"]["imputed_with_training_mean"]

    p_avg = res["cases"][0]["probabilities"]["hepatomegaly"]
    p_big = res["cases"][1]["probabilities"]["hepatomegaly"]
    assert p_big > p_avg
    assert set(res["cases"][0]["manuscript_22_probabilities"].keys()) == set(MANUSCRIPT_22_DISEASES)

    expl = res["cases"][1]["explanations"]["hepatomegaly"]
    assert abs(expl["probability"] - p_big) < 1e-5
    assert len(expl["top_contributors"]) <= 3

    # Partial-feature mean imputation check
    partial_res = predict_from_features({"case_id": "partial_1", "liver_to_body_ratio": 0.09}, disease_subset="manuscript_22")
    assert partial_res["validation"]["imputed_with_training_mean"] is True
    assert len(partial_res["diseases_modeled"]) == 22


def test_predict_from_ct_and_masks_and_validation(tmp_path: Path) -> None:
    from ct_idp import predict_from_ct_and_masks, validate_ct_nifti

    shape = (32, 32, 24)
    affine = np.diag([3.0, 3.0, 4.0, 1.0])
    ct = np.full(shape, -50.0, dtype=np.float32)
    seg = np.zeros(shape, dtype=np.int16)
    body = np.ones(shape, dtype=np.uint8)
    cysts = np.zeros(shape, dtype=np.uint8)

    # Liver (5), Spleen (1), Kidneys (2, 3), Aorta (52), L1 (31)
    seg[6:16, 10:22, 8:18] = 5
    ct[6:16, 10:22, 8:18] = 95.0
    seg[20:26, 10:18, 10:17] = 1
    ct[20:26, 10:18, 10:17] = 50.0
    seg[8:13, 18:24, 5:12] = 2
    seg[20:25, 18:24, 5:12] = 3
    ct[seg == 2] = 40.0
    ct[seg == 3] = 40.0
    cysts[9:11, 19:21, 7:9] = 2
    ct[cysts == 2] = 10.0
    seg[15:18, 16:19, 3:20] = 52
    ct[seg == 52] = 160.0
    seg[14:19, 22:27, 6:14] = 31
    ct[seg == 31] = 210.0

    ct_p = tmp_path / "ct.nii.gz"
    seg_p = tmp_path / "seg.nii.gz"
    body_p = tmp_path / "body.nii.gz"
    cyst_p = tmp_path / "cysts.nii.gz"
    nib.save(nib.Nifti1Image(ct, affine), str(ct_p))
    nib.save(nib.Nifti1Image(seg, affine), str(seg_p))
    nib.save(nib.Nifti1Image(body, affine), str(body_p))
    nib.save(nib.Nifti1Image(cysts, affine), str(cyst_p))

    res = predict_from_ct_and_masks(
        ct_path=ct_p,
        organ_seg_path=seg_p,
        body_mask_path=body_p,
        kidney_cyst_mask_path=cyst_p,
        case_id="unit_test_phantom",
    )
    assert res["entry_point"] == "predict_from_ct_and_masks"
    assert res["n_cases"] == 1
    qf = res["cases"][0]["quantitative_features"]
    assert qf["liver_volume_cc"] > 0
    assert qf["cyst_right_volume_cc"] > 0
    assert len(res["cases"][0]["probabilities"]) == 30

    # Validation failure on mismatched mask dimensions
    bad_seg = tmp_path / "bad_seg.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((16, 16, 16), dtype=np.int16), affine), str(bad_seg))
    with pytest.raises(ValueError, match="does not match CT RAS shape"):
        predict_from_ct_and_masks(ct_path=ct_p, organ_seg_path=bad_seg)

    # Validation failure on 2D NIfTI
    bad_2d = tmp_path / "bad_2d.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((16, 16), dtype=np.float32), np.eye(4)), str(bad_2d))
    with pytest.raises(ValueError, match="Expected 3D CT NIfTI"):
        validate_ct_nifti(bad_2d)

    # 1.5 mm pre-resampling check (anisotropic 3x3x4 mm -> isotropic 1.5x1.5x1.5 mm RAS, plus zero-op pass-through)
    from ct_idp import resample_ct_to_spacing

    rs_p = tmp_path / "ct_1p5mm.nii.gz"
    rs_meta = resample_ct_to_spacing(ct_p, output_path=rs_p, target_spacing_mm=1.5)
    assert rs_meta["resampled"] is True
    assert rs_meta["effective_spacing_mm"] == [1.5, 1.5, 1.5]
    assert rs_meta["resampled_shape"] == [63, 63, 63]

    noop_meta = resample_ct_to_spacing(rs_p, target_spacing_mm=1.5)
    assert noop_meta["resampled"] is False
    assert Path(noop_meta["output_path"]) == rs_p.resolve()

    from ct_idp import preprocess_ct_for_dinov3

    arr_b1dhw, prep_meta = preprocess_ct_for_dinov3(ct_p, body_mask_path=body_p)
    assert arr_b1dhw.shape == (1, 1, 160, 224, 224)
    assert prep_meta["body_masked"] is True


def test_conditional_response_and_reproducibility_functions(tmp_path: Path) -> None:
    from ct_idp import (
        CTIDPClassifier,
        compute_conditional_response_curve,
        recompute_cohort_evaluation,
        recompute_model_sparsity_summary,
    )

    curve = compute_conditional_response_curve("hepatomegaly", "liver_to_body_ratio", n_points=25)
    assert len(curve["x_values"]) == 25
    assert curve["probabilities"][-1] > curve["probabilities"][0]

    s8 = recompute_model_sparsity_summary()
    assert s8["computation_kind"] == "trained_parameter_structural_analysis"
    assert s8["n_total_modeled_diseases"] == 30
    assert s8["n_manuscript_22_diseases"] == 22
    assert s8["n_unique_cv_selected_features_30d"] == 331
    assert s8["n_unique_nonzero_features_30d"] == 316

    # Synthetic 20-case cohort evaluation check
    clf = CTIDPClassifier.from_pretrained()
    rng = np.random.default_rng(7)
    feat_rows = []
    lbl_rows = []
    for i in range(20):
        is_pos = int(i >= 10)
        r = {"case_id": f"c_{i:02d}", **{k: v["mean"] for k, v in clf.feature_stats.items()}}
        r["liver_to_body_ratio"] = 0.095 if is_pos else 0.035 + float(rng.normal(0, 0.002))
        feat_rows.append(r)
        lbl_rows.append({"case_id": f"c_{i:02d}", "hepatomegaly": is_pos})

    fp = tmp_path / "feats.csv"
    lp = tmp_path / "labels.csv"
    pd.DataFrame(feat_rows).to_csv(fp, index=False)
    pd.DataFrame(lbl_rows).to_csv(lp, index=False)

    ev = recompute_cohort_evaluation(labels_path=lp, features_path=fp, diseases=["hepatomegaly"], n_boot=200, seed=42)
    assert ev["computation_kind"] == "live_model_inference_and_evaluation"
    assert ev["per_disease"]["hepatomegaly"]["auroc"] == 1.0

    from ct_idp import recompute_paired_ct_idp_vs_dinov3

    vp = tmp_path / "vit_preds.csv"
    pd.DataFrame([{"case_id": f"c_{i:02d}", "hepatomegaly": 0.6 if i >= 12 else 0.4} for i in range(20)]).to_csv(vp, index=False)
    paired = recompute_paired_ct_idp_vs_dinov3(
        labels_path=lp,
        dinov3_predictions_path=vp,
        features_path=fp,
        diseases=["hepatomegaly"],
        n_boot=200,
        seed=42,
    )
    assert paired["macro_comparison"]["ct_idp_macro_auroc"] == 1.0
    assert paired["macro_comparison"]["delta_auroc_ct_idp_minus_dinov3"] > 0.0

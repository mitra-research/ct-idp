"""
Standalone Scientific Inference Interface for CT-IDP (Live Paper & Hugging Face Release).

Provides three independent, validated entry points reusing the published CT-IDP pipeline:
  1. `predict_from_features(...)`      — Precomputed quantitative features -> disease predictions & log-odds attributions.
  2. `predict_from_ct_and_masks(...)`  — CT NIfTI + compatible segmentation masks -> quantitative features -> disease predictions.
  3. `predict_from_raw_ct(...)`        — Raw CT NIfTI -> TotalSegmentator (total + body + kidney_cysts) -> features -> predictions.

Also provides `compute_conditional_response_curve(...)` reproducing Manuscript 1D conditional response curves.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import nibabel as nib
import numpy as np
import pandas as pd

from .extraction.batch import process_single_case
from .extraction.constants import get_mapping, load_mapping_from_csv
from .extraction.extractors import (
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
from .hub import CTIDPClassifier

SCHEMA_VERSION = "ct_idp.inference.v1"

# Exact 22 prespecified findings reported in the Radiology: AI manuscript (Table 3 / S4)
MANUSCRIPT_22_DISEASES: List[str] = [
    "abdominal_aortic_aneurysm",
    "pancreatic_atrophy",
    "prostatomegaly",
    "cardiomegaly",
    "hepatomegaly",
    "splenomegaly",
    "hydronephrosis",
    "hepatic_steatosis",
    "gallstones",
    "atherosclerosis",
    "coronary_calcification",
    "aortic_valve_calcification",
    "osteopenia",
    "hiatal_hernia",
    "surgically_absent_gallbladder",
    "renal_cyst",
    "bowel_obstruction",
    "anasarca",
    "ascites",
    "pleural_effusion",
    "atelectasis",
    "free_air",
]

MANUSCRIPT_PILLARS: Dict[str, List[str]] = {
    "Morphometry": [
        "abdominal_aortic_aneurysm",
        "pancreatic_atrophy",
        "prostatomegaly",
        "cardiomegaly",
        "hepatomegaly",
        "splenomegaly",
        "hydronephrosis",
    ],
    "Densitometry": [
        "hepatic_steatosis",
        "gallstones",
        "atherosclerosis",
        "coronary_calcification",
        "aortic_valve_calcification",
        "osteopenia",
    ],
    "Topology": [
        "hiatal_hernia",
        "surgically_absent_gallbladder",
        "renal_cyst",
        "bowel_obstruction",
        "anasarca",
        "ascites",
        "pleural_effusion",
        "atelectasis",
        "free_air",
    ],
}

# Exact 8 shared external-validation findings in AMOS-MM (Manuscript Table 3 / Panel B)
AMOS_8_DISEASES: List[str] = [
    "splenomegaly",
    "atherosclerosis",
    "renal_cyst",
    "hydronephrosis",
    "ascites",
    "gallstones",
    "hepatic_steatosis",
    "bowel_obstruction",
]

DISPLAY_NAMES: Dict[str, str] = {
    "abdominal_aortic_aneurysm": "Abd. Aortic Aneurysm",
    "pancreatic_atrophy": "Pancreatic Atrophy",
    "prostatomegaly": "Prostatomegaly",
    "cardiomegaly": "Cardiomegaly",
    "hepatomegaly": "Hepatomegaly",
    "splenomegaly": "Splenomegaly",
    "hydronephrosis": "Hydronephrosis",
    "renal_cyst": "Renal Cyst",
    "hepatic_steatosis": "Hepatic Steatosis",
    "gallstones": "Gallstones",
    "atherosclerosis": "Atherosclerosis",
    "coronary_calcification": "Coronary Calcification",
    "aortic_valve_calcification": "Aortic Valve Calcification",
    "osteopenia": "Osteopenia",
    "hiatal_hernia": "Hiatal Hernia",
    "surgically_absent_gallbladder": "Surg. Absent GB",
    "bowel_obstruction": "Bowel Obstruction",
    "anasarca": "Anasarca",
    "ascites": "Ascites",
    "pleural_effusion": "Pleural Effusion",
    "atelectasis": "Atelectasis",
    "free_air": "Free Air",
}


def build_published_extractors(fast_mode: bool = True) -> List[Any]:
    """
    Instantiate all 9 CT-IDP 3D extractors in the exact execution order and
    configuration (`fast_mode=True`) used to produce the published `features_v2` tables.
    """
    return [
        OrganMorphologyExtractor(),
        CardiothoracicExtractor(),
        VascularExtractor(fast_mode=fast_mode),
        HepatobiliaryExtractor(fast_mode=fast_mode),
        AppendixExtractor(),
        KidneyExtractor(),
        BowelExtractor(fast_mode=fast_mode),
        FluidGasExtractor(),
        BoneExtractor(fast_mode=fast_mode),
    ]


# ============================================================================
# Input Validation
# ============================================================================

def validate_ct_nifti(ct_path: Union[str, Path]) -> Dict[str, Any]:
    """Validate that `ct_path` is a readable 3D CT NIfTI volume with physical mm spacing and HU intensities."""
    p = Path(ct_path)
    if not p.exists():
        raise FileNotFoundError(f"CT NIfTI file not found: {p}")
    try:
        img = nib.load(str(p))
    except Exception as exc:
        raise ValueError(f"Failed to load CT NIfTI '{p}': {exc}") from exc

    if len(img.shape) != 3:
        raise ValueError(f"Expected 3D CT NIfTI volume, got shape={img.shape} at '{p}'")
    if any(dim < 8 for dim in img.shape):
        raise ValueError(f"CT volume dimensions too small ({img.shape}) at '{p}'")

    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    if any(not np.isfinite(z) or z <= 0.0 for z in zooms):
        raise ValueError(f"Invalid non-positive voxel spacing {zooms} in '{p}'")

    ras_img = nib.as_closest_canonical(img)
    arr = np.asarray(ras_img.dataobj, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"CT volume contains NaN or Inf voxel intensities: '{p}'")

    hu_min, hu_max = float(np.min(arr)), float(np.max(arr))
    warnings: List[str] = []
    if (hu_max - hu_min) <= 5.0:
        warnings.append(
            f"CT intensity range [{hu_min:.3f}, {hu_max:.3f}] appears pre-normalized rather than Hounsfield Units (HU); "
            "CT-IDP densitometry extractors require raw HU intensities."
        )
    return {
        "path": str(p.resolve()),
        "native_shape": list(img.shape),
        "ras_shape": list(ras_img.shape),
        "spacing_mm": list(zooms),
        "hu_range": [round(hu_min, 2), round(hu_max, 2)],
        "warnings": warnings,
    }


def resample_ct_to_spacing(
    ct_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    target_spacing_mm: float = 1.5,
    tolerance_mm: float = 0.05,
    order: int = 1,
) -> Dict[str, Any]:
    """
    Canonicalize a 3D CT NIfTI volume to RAS orientation and resample to isotropic
    `target_spacing_mm` (default `1.5 mm`, matching TotalSegmentator's operating grid).

    Uses monotonic trilinear interpolation (`order=1`) in Hounsfield Units so sharp
    calcification/bone (`>130 HU`) and air (`<-250 HU`) interfaces do not suffer cubic
    Gibbs ringing overshoots. If the input CT is already canonical RAS within
    `tolerance_mm` of `target_spacing_mm`, returns the input without resampling.
    """
    from nibabel.processing import resample_to_output

    t0 = time.perf_counter()
    if target_spacing_mm <= 0.0:
        raise ValueError(f"target_spacing_mm must be positive, got {target_spacing_mm}")

    validate_ct_nifti(ct_path)
    in_p = Path(ct_path).resolve()
    img = nib.load(str(in_p))
    ras_img = nib.as_closest_canonical(img)
    orig_zooms = tuple(float(z) for z in ras_img.header.get_zooms()[:3])
    is_already_ras = np.allclose(img.affine, ras_img.affine, atol=1e-3)
    is_target_grid = all(abs(z - target_spacing_mm) <= tolerance_mm for z in orig_zooms)

    if is_already_ras and is_target_grid:
        if output_path is not None and Path(output_path).resolve() != in_p:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            nib.save(ras_img, str(out_p))
            eff_p = out_p.resolve()
        else:
            eff_p = in_p
        return {
            "input_path": str(in_p),
            "output_path": str(eff_p),
            "resampled": False,
            "target_spacing_mm": float(target_spacing_mm),
            "interpolation_order": int(order),
            "original_shape": list(img.shape),
            "resampled_shape": list(ras_img.shape),
            "original_spacing_mm": [round(z, 4) for z in orig_zooms],
            "effective_spacing_mm": [round(z, 4) for z in orig_zooms],
            "resample_s": round(time.perf_counter() - t0, 3),
        }

    if output_path is None:
        raise ValueError("output_path is required when resampling a non-1.5mm or non-RAS CT NIfTI.")

    # Ensure float32 Hounsfield Units prior to trilinear resampling
    ras_f32 = nib.Nifti1Image(np.asarray(ras_img.dataobj, dtype=np.float32), ras_img.affine)
    ras_f32.header.set_data_dtype(np.float32)
    resampled_img = resample_to_output(
        ras_f32,
        voxel_sizes=(float(target_spacing_mm), float(target_spacing_mm), float(target_spacing_mm)),
        order=int(order),
        mode="nearest",
        cval=-1024.0,
    )
    out_arr = np.asarray(resampled_img.dataobj, dtype=np.float32)
    out_img = nib.Nifti1Image(out_arr, resampled_img.affine)
    out_img.header.set_data_dtype(np.float32)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    nib.save(out_img, str(out_p))
    eff_zooms = tuple(float(z) for z in out_img.header.get_zooms()[:3])

    return {
        "input_path": str(in_p),
        "output_path": str(out_p.resolve()),
        "resampled": True,
        "target_spacing_mm": float(target_spacing_mm),
        "interpolation_order": int(order),
        "original_shape": list(img.shape),
        "resampled_shape": list(out_img.shape),
        "original_spacing_mm": [round(z, 4) for z in orig_zooms],
        "effective_spacing_mm": [round(z, 4) for z in eff_zooms],
        "resample_s": round(time.perf_counter() - t0, 3),
    }


def validate_segmentation_masks(
    ct_ras_shape: List[int],
    organ_seg_path: Union[str, Path],
    body_mask_path: Optional[Union[str, Path]] = None,
    kidney_cyst_mask_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Validate segmentation mask existence and RAS spatial grid alignment with CT."""
    seg_p = Path(organ_seg_path)
    if not seg_p.exists():
        raise FileNotFoundError(f"Organ segmentation path not found: {seg_p}")

    warnings: List[str] = []
    if seg_p.is_dir():
        nii_files = sorted(seg_p.glob("*.nii.gz"))
        if not nii_files:
            raise ValueError(f"Organ segmentation directory contains no *.nii.gz masks: {seg_p}")
        sample_ras = nib.as_closest_canonical(nib.load(str(nii_files[0])))
        if list(sample_ras.shape) != list(ct_ras_shape):
            raise ValueError(
                f"Mask directory RAS shape {list(sample_ras.shape)} ({nii_files[0].name}) does not match CT RAS shape {ct_ras_shape}"
            )
        has_dir_body = (seg_p / "body.nii.gz").exists() or (seg_p / "body_envelope.nii.gz").exists()
        has_dir_cyst = (seg_p / "kidney_cyst_left.nii.gz").exists() or (seg_p / "kidney_cyst_right.nii.gz").exists()
        if body_mask_path is None and not has_dir_body:
            warnings.append(
                "No body mask provided; FluidGasExtractor features (total_body_volume_cc, ascites, pleural_effusion, free_air, anasarca) "
                "and organ_to_body_ratio denominators may fall back to training-mean imputation."
            )
        if kidney_cyst_mask_path is None and not has_dir_cyst:
            warnings.append(
                "No kidney cyst mask provided; cyst_left_volume_cc, cyst_right_volume_cc, and cyst_burden default to 0.0."
            )
    else:
        seg_ras = nib.as_closest_canonical(nib.load(str(seg_p)))
        if list(seg_ras.shape) != list(ct_ras_shape):
            raise ValueError(
                f"Organ segmentation RAS shape {list(seg_ras.shape)} does not match CT RAS shape {ct_ras_shape}"
            )
        if body_mask_path is None:
            warnings.append(
                "No body_mask_path provided; FluidGasExtractor requires a body mask so fluid/gas and body-ratio features will use training-mean imputation."
            )
        if kidney_cyst_mask_path is None:
            warnings.append(
                "No kidney_cyst_mask_path provided; kidney cyst burden features default to 0.0 (affecting renal_cyst sensitivity)."
            )

    for label, opt_p in [("body_mask", body_mask_path), ("kidney_cyst_mask", kidney_cyst_mask_path)]:
        if opt_p is not None:
            op = Path(opt_p)
            if not op.exists():
                raise FileNotFoundError(f"{label} file not found: {op}")
            opt_ras = nib.as_closest_canonical(nib.load(str(op)))
            if list(opt_ras.shape) != list(ct_ras_shape):
                raise ValueError(f"{label} RAS shape {list(opt_ras.shape)} does not match CT RAS shape {ct_ras_shape}")

    return {"warnings": warnings}


def _coerce_features_dataframe(
    features: Union[pd.DataFrame, pd.Series, Dict[str, Any], str, Path],
    case_id_col: str = "case_id",
) -> pd.DataFrame:
    if isinstance(features, (str, Path)):
        p = Path(features)
        if not p.exists():
            raise FileNotFoundError(f"Features file not found: {p}")
        if p.suffix.lower() == ".parquet":
            df = pd.read_parquet(p)
        elif p.suffix.lower() == ".json":
            raw = json.loads(p.read_text(encoding="utf-8"))
            df = pd.DataFrame(raw if isinstance(raw, list) else [raw])
        else:
            df = pd.read_csv(p)
    elif isinstance(features, pd.Series):
        df = pd.DataFrame([features.to_dict()])
        if features.name is not None and case_id_col not in df.columns:
            df[case_id_col] = str(features.name)
    elif isinstance(features, dict):
        df = pd.DataFrame([dict(features)])
    elif isinstance(features, pd.DataFrame):
        df = features.copy()
    else:
        raise TypeError(f"Unsupported features input type: {type(features)}")

    if len(df) == 0:
        raise ValueError("Features table is empty (0 rows).")

    if case_id_col in df.columns:
        df[case_id_col] = df[case_id_col].astype(str)
        df = df.set_index(case_id_col)
    else:
        df.index = [str(idx) for idx in df.index]
        df.index.name = case_id_col
    return df


# ============================================================================
# Entry Point 1: Precomputed Quantitative Features -> Disease Predictions
# ============================================================================

def predict_from_features(
    features: Union[pd.DataFrame, pd.Series, Dict[str, Any], str, Path],
    model_source: Optional[Union[str, Path]] = None,
    variant: str = "merlin-22d-v2",
    disease_subset: str = "manuscript_22",
    include_explanations: bool = True,
    include_all_extracted_features: bool = False,
    top_k_contributors: int = 5,
    case_id_col: str = "case_id",
) -> Dict[str, Any]:
    """
    Standalone Entry Point 1: Predict CT-IDP disease probabilities and exact additive
    log-odds feature attributions across the 22 prespecified manuscript findings.
    """
    t0 = time.perf_counter()
    df = _coerce_features_dataframe(features, case_id_col=case_id_col)
    clf = CTIDPClassifier.from_pretrained(repo_or_dir=model_source, variant=variant)

    if disease_subset in {"manuscript_22", "all_22", "all_30"}:
        target_diseases = [d for d in MANUSCRIPT_22_DISEASES if d in clf.diseases]
    else:
        raise ValueError(f"Unknown disease_subset='{disease_subset}'. Use 'manuscript_22'.")

    req_set = set(clf.required_features)
    present_req = sorted(req_set & set(df.columns))
    missing_req = sorted(req_set - set(df.columns))
    warnings: List[str] = []
    if len(present_req) == 0:
        raise ValueError(
            "Input features contain 0 of the 260 required CT-IDP feature columns. "
            "Check column names against CTIDPClassifier.required_features."
        )
    if missing_req:
        warnings.append(
            f"{len(missing_req)}/{len(req_set)} model features absent in input and imputed to training mean (z=0.0)."
        )

    probs_all = clf.predict_proba(df, diseases=clf.diseases)
    pred_s = time.perf_counter() - t0

    cases_out: List[Dict[str, Any]] = []
    feat_cols_to_export = list(df.columns) if include_all_extracted_features else present_req
    for cid in df.index:
        row_series = df.loc[cid]
        if isinstance(row_series, pd.DataFrame):
            row_series = row_series.iloc[0]
        p_row = probs_all.loc[cid]
        if isinstance(p_row, pd.DataFrame):
            p_row = p_row.iloc[0]

        q_feats: Dict[str, Optional[float]] = {}
        for col in feat_cols_to_export:
            val = row_series[col]
            if isinstance(val, (int, float, np.floating, np.integer)) and pd.notna(val):
                q_feats[col] = round(float(val), 6)
            elif pd.isna(val):
                q_feats[col] = None

        case_entry: Dict[str, Any] = {
            "case_id": str(cid),
            "probabilities": {d: round(float(p_row[d]), 6) for d in target_diseases},
            "manuscript_22_probabilities": {
                d: round(float(p_row[d]), 6) for d in MANUSCRIPT_22_DISEASES if d in p_row.index
            },
            "quantitative_features": q_feats,
        }
        if include_explanations:
            case_entry["explanations"] = {
                d: clf.explain_case(row_series, disease=d, top_k=top_k_contributors)
                for d in target_diseases
            }
        cases_out.append(case_entry)

    total_s = time.perf_counter() - t0
    return {
        "schema_version": SCHEMA_VERSION,
        "entry_point": "predict_from_features",
        "model_variant": variant,
        "model_source": clf.source_location,
        "n_cases": len(cases_out),
        "disease_subset": disease_subset,
        "diseases_modeled": target_diseases,
        "manuscript_22_diseases": MANUSCRIPT_22_DISEASES,
        "validation": {
            "n_required_model_features": len(req_set),
            "n_present_model_features": len(present_req),
            "missing_model_features": missing_req,
            "imputed_with_training_mean": len(missing_req) > 0,
            "warnings": warnings,
        },
        "timings_s": {
            "segmentation_s": 0.0,
            "feature_extraction_s": 0.0,
            "prediction_s": round(pred_s, 5),
            "total_s": round(total_s, 5),
        },
        "cases": cases_out,
    }


# ============================================================================
# Entry Point 2: CT NIfTI + Compatible Segmentation Masks -> Predictions
# ============================================================================

def predict_from_ct_and_masks(
    ct_path: Union[str, Path],
    organ_seg_path: Union[str, Path],
    body_mask_path: Optional[Union[str, Path]] = None,
    kidney_cyst_mask_path: Optional[Union[str, Path]] = None,
    case_id: Optional[str] = None,
    segmentation_type: str = "totalsegmentator",
    mapping_csv: Optional[Union[str, Path]] = None,
    fast_extractors: bool = True,
    model_source: Optional[Union[str, Path]] = None,
    variant: str = "merlin-22d-v2",
    disease_subset: str = "manuscript_22",
    include_explanations: bool = True,
    include_all_extracted_features: bool = True,
    top_k_contributors: int = 5,
) -> Dict[str, Any]:
    """
    Standalone Entry Point 2: Extract all 9 CT-IDP quantitative 3D phenotype families from
    a CT NIfTI + compatible segmentation masks and compute disease predictions + explanations.
    """
    t0 = time.perf_counter()
    ct_meta = validate_ct_nifti(ct_path)
    mask_meta = validate_segmentation_masks(
        ct_ras_shape=ct_meta["ras_shape"],
        organ_seg_path=organ_seg_path,
        body_mask_path=body_mask_path,
        kidney_cyst_mask_path=kidney_cyst_mask_path,
    )

    resolved_case_id = case_id or Path(ct_path).name.replace(".nii.gz", "").replace(".nii", "")
    mapping = (
        load_mapping_from_csv(str(mapping_csv))
        if mapping_csv is not None
        else get_mapping(segmentation_type)
    )

    mask_paths: Dict[str, str] = {"organ_seg": str(organ_seg_path)}
    if body_mask_path is not None:
        mask_paths["body"] = str(body_mask_path)
    if kidney_cyst_mask_path is not None:
        mask_paths["cyst"] = str(kidney_cyst_mask_path)

    t_ext0 = time.perf_counter()
    # If body mask is absent, omit FluidGasExtractor so remaining 8 extractors succeed cleanly
    seg_p = Path(organ_seg_path)
    has_body = (
        body_mask_path is not None
        or (seg_p.is_dir() and ((seg_p / "body.nii.gz").exists() or (seg_p / "body_envelope.nii.gz").exists()))
    )
    extractors = build_published_extractors(fast_mode=fast_extractors)
    if not has_body:
        extractors = [ex for ex in extractors if not isinstance(ex, FluidGasExtractor)]

    ext_res = process_single_case(
        case_id=resolved_case_id,
        image_path=str(ct_path),
        mask_paths=mask_paths,
        extractors=extractors,
        mapping=mapping,
        segmentation_type=segmentation_type,
    )
    if ext_res["status"] != "success":
        raise RuntimeError(f"CT-IDP phenotype extraction failed for '{resolved_case_id}': {ext_res['error']}")
    ext_s = time.perf_counter() - t_ext0

    out = predict_from_features(
        features=ext_res["features"],
        model_source=model_source,
        variant=variant,
        disease_subset=disease_subset,
        include_explanations=include_explanations,
        include_all_extracted_features=include_all_extracted_features,
        top_k_contributors=top_k_contributors,
    )
    out["entry_point"] = "predict_from_ct_and_masks"
    out["ct_metadata"] = ct_meta
    out["segmentation_backend"] = str(mapping_csv) if mapping_csv is not None else segmentation_type
    out["validation"]["warnings"] = ct_meta["warnings"] + mask_meta["warnings"] + out["validation"]["warnings"]
    out["timings_s"]["feature_extraction_s"] = round(ext_s, 3)
    out["timings_s"]["total_s"] = round(time.perf_counter() - t0, 3)
    return out


# ============================================================================
# Entry Point 3: Raw CT NIfTI -> TotalSegmentator -> Features -> Predictions
# ============================================================================

@contextlib.contextmanager
def _zerogpu_daemon_safe_nnunet():
    """
    Compatibility guard for daemonic worker environments (e.g., Hugging Face ZeroGPU `@spaces.GPU`),
    where `multiprocessing.current_process().daemon` is True and spawning child OS processes
    inside `nnunetv2` raises `AssertionError: daemonic processes are not allowed to have children`.

    When active in a daemonic worker, replaces `nnunetv2.utilities.utils.Pool` with Python's
    thread-backed `multiprocessing.dummy.Pool` and routes `nnUNetPredictor.predict_from_files`
    to single-process sequential execution with identical numerical outputs.
    """
    import multiprocessing as _mp

    is_daemon = bool(getattr(_mp.current_process(), "daemon", False))
    if not is_daemon:
        yield False
        return

    import types as _types
    from multiprocessing.dummy import Pool as _ThreadPool
    import torch as _torch
    from totalsegmentator.config import setup_nnunet as _setup_nnunet

    _setup_nnunet()
    import totalsegmentator.nnunet  # ensure any totalsegmentator runtime patches load first
    import nnunetv2.utilities.utils as _nutils
    import nnunetv2.inference.predict_from_raw_data as _npred
    from nnunetv2.inference.export_prediction import (
        convert_predicted_logits_to_segmentation_with_correct_shape,
        export_prediction_from_logits,
    )
    from nnunetv2.inference.sliding_window_prediction import compute_gaussian
    from nnunetv2.utilities.helpers import empty_cache

    orig_pool = getattr(_nutils, "Pool", None)
    orig_init = _npred.nnUNetPredictor.__init__

    def _seq_predict_from_files(
        self,
        list_of_lists_or_source_folder,
        output_folder_or_list_of_truncated_output_files,
        save_probabilities: bool = False,
        overwrite: bool = True,
        num_processes_preprocessing: int = 1,
        num_processes_segmentation_export: int = 1,
        folder_with_segs_from_prev_stage: Optional[str] = None,
        num_parts: int = 1,
        part_id: int = 0,
    ):
        if isinstance(output_folder_or_list_of_truncated_output_files, str):
            os.makedirs(output_folder_or_list_of_truncated_output_files, exist_ok=True)
        elif isinstance(output_folder_or_list_of_truncated_output_files, list) and output_folder_or_list_of_truncated_output_files:
            os.makedirs(os.path.dirname(output_folder_or_list_of_truncated_output_files[0]), exist_ok=True)

        lists_in, out_trunc, seg_prev = self._manage_input_and_output_lists(
            list_of_lists_or_source_folder,
            output_folder_or_list_of_truncated_output_files,
            folder_with_segs_from_prev_stage,
            overwrite,
            part_id,
            num_parts,
            save_probabilities,
        )
        if len(lists_in) == 0:
            return []

        label_manager = self.plans_manager.get_label_manager(self.dataset_json)
        preprocessor = self.configuration_manager.preprocessor_class(verbose=self.verbose)
        if out_trunc is None:
            out_trunc = [None] * len(lists_in)
        if seg_prev is None:
            seg_prev = [None] * len(lists_in)

        ret = []
        for li, of, sps in zip(lists_in, out_trunc, seg_prev):
            data, _seg, data_props = preprocessor.run_case(
                li,
                sps,
                self.plans_manager,
                self.configuration_manager,
                self.dataset_json,
            )
            pred = self.predict_logits_from_preprocessed_data(_torch.from_numpy(data)).cpu()
            if of is not None:
                export_prediction_from_logits(
                    pred,
                    data_props,
                    self.configuration_manager,
                    self.plans_manager,
                    self.dataset_json,
                    of,
                    save_probabilities,
                )
            else:
                ret.append(
                    convert_predicted_logits_to_segmentation_with_correct_shape(
                        pred,
                        self.plans_manager,
                        self.configuration_manager,
                        label_manager,
                        data_props,
                        save_probabilities,
                    )
                )
        compute_gaussian.cache_clear()
        empty_cache(self.device)
        return ret

    def _patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.predict_from_files = _types.MethodType(_seq_predict_from_files, self)

    _nutils.Pool = _ThreadPool
    _npred.nnUNetPredictor.__init__ = _patched_init
    try:
        yield True
    finally:
        if orig_pool is not None:
            _nutils.Pool = orig_pool
        _npred.nnUNetPredictor.__init__ = orig_init


def run_totalsegmentator_for_ct_idp(
    ct_path: Union[str, Path],
    output_dir: Union[str, Path],
    device: str = "gpu",
    fast: bool = False,
    resample_mm: Optional[float] = 1.5,
    quiet: bool = True,
) -> Dict[str, Any]:
    """
    Run the exact 3 open-source Apache-2.0 TotalSegmentator v2 tasks required by CT-IDP:
      1. `task="total"`        (117 anatomical structures, 1.5 mm resolution when `fast=False`)
      2. `task="body"`         (trunc + extremities body envelope, 6.0 mm default)
      3. `task="kidney_cysts"` (left & right renal cysts, 1.5 mm resolution; requires TotalSegmentator >= 2.5.0)

    When `resample_mm=1.5` (default), pre-resamples the input CT to canonical RAS `1.5 mm`
    isotropic spacing (matching TotalSegmentator's operating resolution), drastically reducing
    host RAM (`<10 GB` vs `23+ GB` on sub-millimeter scans) and downstream CPU extraction latency.
    Set `resample_mm=None` to execute at native CT voxel spacing.
    """
    try:
        import importlib.metadata as importlib_meta
        from totalsegmentator.python_api import totalsegmentator
    except ImportError as exc:
        raise ImportError(
            "TotalSegmentator >= 2.5.0 is required for `predict_from_raw_ct`. "
            "Install with: pip install 'TotalSegmentator>=2.5.0'"
        ) from exc

    ts_version = importlib_meta.version("TotalSegmentator")
    parts = [int(x) for x in ts_version.split(".")[:2] if x.isdigit()]
    if len(parts) >= 2 and (parts[0], parts[1]) < (2, 5):
        raise RuntimeError(
            f"Installed TotalSegmentator {ts_version} predates `task='kidney_cysts'` (added in 2.5.0). "
            "Upgrade to TotalSegmentator >= 2.5.0 (tested on 2.11.0 / 2.18.0)."
        )

    ts_device = "gpu" if device in {"gpu", "cuda"} else device
    if ts_device == "gpu":
        import torch

        if not torch.cuda.is_available():
            ts_device = "cpu"

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if resample_mm is not None and resample_mm > 0.0:
        tag = str(resample_mm).replace(".", "p")
        preproc_info = resample_ct_to_spacing(
            ct_path=ct_path,
            output_path=out_root / f"ct_preprocessed_{tag}mm.nii.gz",
            target_spacing_mm=float(resample_mm),
        )
        effective_ct_p = Path(preproc_info["output_path"])
    else:
        in_resolved = Path(ct_path).resolve()
        ct_meta = validate_ct_nifti(in_resolved)
        preproc_info = {
            "input_path": str(in_resolved),
            "output_path": str(in_resolved),
            "resampled": False,
            "target_spacing_mm": None,
            "original_shape": ct_meta["native_shape"],
            "resampled_shape": ct_meta["ras_shape"],
            "original_spacing_mm": ct_meta["spacing_mm"],
            "effective_spacing_mm": ct_meta["spacing_mm"],
            "resample_s": 0.0,
        }
        effective_ct_p = in_resolved

    seg_p = out_root / "totalseg_total.nii.gz"
    body_p = out_root / "totalseg_body.nii.gz"
    cyst_p = out_root / "totalseg_kidney_cysts.nii.gz"

    with _zerogpu_daemon_safe_nnunet() as is_daemon_worker:
        n_save = 1 if is_daemon_worker else 6
        t0 = time.perf_counter()
        totalsegmentator(
            input=str(effective_ct_p),
            output=str(seg_p),
            ml=True,
            nr_thr_resamp=1,
            nr_thr_saving=n_save,
            task="total",
            fast=fast,
            device=ts_device,
            quiet=quiet,
        )
        t_total = time.perf_counter() - t0

        t1 = time.perf_counter()
        totalsegmentator(
            input=str(effective_ct_p),
            output=str(body_p),
            ml=True,
            nr_thr_resamp=1,
            nr_thr_saving=n_save,
            task="body",
            fast=False,
            device=ts_device,
            quiet=quiet,
        )
        t_body = time.perf_counter() - t1

        t2 = time.perf_counter()
        totalsegmentator(
            input=str(effective_ct_p),
            output=str(cyst_p),
            ml=True,
            nr_thr_resamp=1,
            nr_thr_saving=n_save,
            task="kidney_cysts",
            fast=False,
            device=ts_device,
            quiet=quiet,
        )
        t_cyst = time.perf_counter() - t2

    return {
        "totalsegmentator_version": ts_version,
        "device_used": ts_device,
        "totalseg_fast_3mm": bool(fast),
        "effective_ct_path": str(effective_ct_p),
        "preprocessing": preproc_info,
        "organ_seg_path": str(seg_p),
        "body_mask_path": str(body_p),
        "kidney_cyst_mask_path": str(cyst_p),
        "task_timings_s": {
            "resample_s": preproc_info["resample_s"],
            "total_s": round(t_total, 3),
            "body_s": round(t_body, 3),
            "kidney_cysts_s": round(t_cyst, 3),
            "segmentation_total_s": round(t_total + t_body + t_cyst, 3),
        },
    }


def predict_from_raw_ct(
    ct_path: Union[str, Path],
    case_id: Optional[str] = None,
    device: str = "gpu",
    totalseg_fast: bool = False,
    resample_mm: Optional[float] = 1.5,
    work_dir: Optional[Union[str, Path]] = None,
    fast_extractors: bool = True,
    model_source: Optional[Union[str, Path]] = None,
    variant: str = "merlin-22d-v2",
    disease_subset: str = "manuscript_22",
    include_explanations: bool = True,
    include_all_extracted_features: bool = True,
    top_k_contributors: int = 5,
) -> Dict[str, Any]:
    """
    Standalone Entry Point 3: Pre-resample raw CT NIfTI to `1.5 mm` isotropic RAS
    (matching TotalSegmentator's operating resolution; set `resample_mm=None` for native grid),
    run TotalSegmentator (`total` + `body` + `kidney_cysts`), extract all 9 CT-IDP phenotype
    families, and predict diseases.

    Note: `totalseg_fast=False` (1.5 mm `total` task) is the published scientific configuration.
    """
    t0 = time.perf_counter()
    orig_ct_meta = validate_ct_nifti(ct_path)
    resolved_case_id = case_id or Path(ct_path).name.replace(".nii.gz", "").replace(".nii", "")

    def _run_in_dir(seg_dir: Path) -> Dict[str, Any]:
        ts_info = run_totalsegmentator_for_ct_idp(
            ct_path=ct_path,
            output_dir=seg_dir,
            device=device,
            fast=totalseg_fast,
            resample_mm=resample_mm,
        )
        res = predict_from_ct_and_masks(
            ct_path=ts_info["effective_ct_path"],
            organ_seg_path=ts_info["organ_seg_path"],
            body_mask_path=ts_info["body_mask_path"],
            kidney_cyst_mask_path=ts_info["kidney_cyst_mask_path"],
            case_id=resolved_case_id,
            segmentation_type="totalsegmentator",
            fast_extractors=fast_extractors,
            model_source=model_source,
            variant=variant,
            disease_subset=disease_subset,
            include_explanations=include_explanations,
            include_all_extracted_features=include_all_extracted_features,
            top_k_contributors=top_k_contributors,
        )
        res["entry_point"] = "predict_from_raw_ct"
        res["ct_metadata"]["input_ct_path"] = orig_ct_meta["path"]
        res["ct_metadata"]["input_native_shape"] = orig_ct_meta["native_shape"]
        res["ct_metadata"]["input_spacing_mm"] = orig_ct_meta["spacing_mm"]
        res["ct_metadata"]["preprocessing"] = ts_info["preprocessing"]
        res["totalsegmentator"] = {
            k: v for k, v in ts_info.items()
            if not (work_dir is None and k.endswith("_path"))
        }
        if totalseg_fast:
            res["validation"]["warnings"].insert(
                0,
                "NON_PUBLISHED_CONFIGURATION: totalseg_fast=True (3.0 mm) is an approximate preview mode "
                "and is NOT numerically equivalent to the published 1.5 mm TotalSegmentator configuration.",
            )
        res["timings_s"]["resample_s"] = ts_info["task_timings_s"]["resample_s"]
        res["timings_s"]["segmentation_s"] = ts_info["task_timings_s"]["segmentation_total_s"]
        res["timings_s"]["total_s"] = round(time.perf_counter() - t0, 3)
        return res

    if work_dir is not None:
        return _run_in_dir(Path(work_dir))
    with tempfile.TemporaryDirectory(prefix="ct_idp_raw_ct_") as tmp_d:
        return _run_in_dir(Path(tmp_d))


# ============================================================================
# Conditional Response Curve (Manuscript Fig. 2 / Fig. 5 Interpretability)
# ============================================================================

def compute_conditional_response_curve(
    disease: str,
    feature_name: str,
    grid_values: Optional[List[float]] = None,
    n_points: int = 100,
    model_source: Optional[Union[str, Path]] = None,
    variant: str = "merlin-22d-v2",
) -> Dict[str, Any]:
    """
    Compute the 1D conditional response curve of `CTIDPClassifier` for `disease`
    as `feature_name` varies across `grid_values`, holding all other model inputs
    at their MERLIN training-cohort medians (`feature_stats.json`).
    """
    clf = CTIDPClassifier.from_pretrained(repo_or_dir=model_source, variant=variant)
    if disease not in clf.model_weights:
        raise KeyError(f"Unknown disease '{disease}'.")
    spec = clf.model_weights[disease]
    if feature_name not in spec["feature_names"]:
        raise KeyError(f"Feature '{feature_name}' is not in '{disease}' feature set: {spec['feature_names']}")

    st = clf.feature_stats[feature_name]
    if grid_values is None:
        lo = float(st.get("min", st["mean"] - 3.0 * st["std"]))
        hi = float(st.get("max", st["mean"] + 3.0 * st["std"]))
        # Span [max(min, mean - 3*std), min(max, mean + 4*std)] for clinically readable physical range
        lo_c = max(lo, float(st["mean"] - 3.0 * st["std"]))
        hi_c = min(hi, float(st["mean"] + 4.0 * st["std"]))
        if hi_c <= lo_c:
            lo_c, hi_c = lo, hi
        xs = np.linspace(lo_c, hi_c, n_points)
    else:
        xs = np.asarray(grid_values, dtype=np.float64)

    median_row = {f: float(clf.feature_stats[f].get("median", clf.feature_stats[f]["mean"])) for f in spec["feature_names"]}
    rows = []
    for x in xs:
        r = dict(median_row)
        r[feature_name] = float(x)
        rows.append(r)
    df_grid = pd.DataFrame(rows)
    probs = clf.predict_proba(df_grid, diseases=[disease])[disease].to_numpy()
    idx = spec["feature_names"].index(feature_name)
    return {
        "disease": disease,
        "feature_name": feature_name,
        "weight": round(float(spec["weights"][idx]), 6),
        "train_mean": round(float(st["mean"]), 6),
        "train_std": round(float(st["std"]), 6),
        "train_median": round(float(st.get("median", st["mean"])), 6),
        "x_values": [round(float(v), 6) for v in xs],
        "probabilities": [round(float(p), 6) for p in probs],
        "note": "One-dimensional conditional model response holding remaining features at MERLIN training medians (not causal attribution).",
    }

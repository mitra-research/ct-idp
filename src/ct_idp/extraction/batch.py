"""
Batch Processing Module for CT-IDP

Supports both single-case and parallel multi-case processing.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Union, Any, Callable
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import traceback

from .io import load_nifti_as_ras
from .constants import (
    DUKESEG_SLUG_TO_CTIDP_ORGAN,
    create_reverse_mapping,
    get_mapping,
)


def _assemble_multilabel_from_dir(
    seg_dir: Path,
    ref_shape: tuple,
    mapping: Dict[int, str],
    case_id: str,
) -> tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Assemble an integer organ_seg volume (and optional body / cyst masks) from a directory of {slug}.nii.gz files."""
    organ_to_id = create_reverse_mapping(mapping)
    merged = np.zeros(ref_shape, dtype=np.int16)
    body_mask: Optional[np.ndarray] = None
    cyst_mask: Optional[np.ndarray] = None

    for nii_path in sorted(seg_dir.glob("*.nii.gz")):
        slug = nii_path.name[:-7]
        if slug in ("body_envelope", "body"):
            arr, _, _ = load_nifti_as_ras(str(nii_path), dtype=np.uint8, case_id=case_id)
            body_mask = (arr > 0).astype(np.uint8)
            continue
        organ_name = organ_to_id and (slug if slug in organ_to_id else DUKESEG_SLUG_TO_CTIDP_ORGAN.get(slug))
        if organ_name and organ_name in organ_to_id:
            arr, _, _ = load_nifti_as_ras(str(nii_path), dtype=np.uint8, case_id=case_id)
            m = arr > 0
            if np.any(m):
                merged[m] = int(organ_to_id[organ_name])
                if organ_name in ("kidney_cyst_left", "kidney_cyst_right"):
                    if cyst_mask is None:
                        cyst_mask = np.zeros(ref_shape, dtype=np.uint8)
                    cyst_mask[m] = 1 if organ_name == "kidney_cyst_left" else 2
    return merged, body_mask, cyst_mask

logger = logging.getLogger(__name__)


# ============================================================================
# Single Case Processing
# ============================================================================

def process_single_case(
    case_id: str,
    image_path: str,
    mask_paths: Dict[str, str],
    extractors: List[Any],
    mapping: Optional[Dict[int, str]] = None,
    segmentation_type: str = "totalsegmentator"
) -> Dict[str, Any]:
    """
    Process a single case with given extractors.

    Args:
        case_id: Unique case identifier
        image_path: Path to CT image NIfTI file
        mask_paths: Dictionary of mask names to paths
                   Example: {"organ_seg": "path/to/seg.nii.gz",
                            "body": "path/to/body.nii.gz",
                            "cysts": "path/to/cysts.nii.gz"}
        extractors: List of initialized extractor instances
        mapping: Optional label mapping (if None, uses segmentation_type)
        segmentation_type: Type of segmentation ("totalsegmentator", "dukeseg", etc.)

    Returns:
        Dictionary containing:
            - case_id: Case identifier
            - features: Extracted features dictionary
            - status: "success" or "failed"
            - error: Error message if failed

    Example:
        >>> from ct_idp.extraction.extractors import OrganMorphologyExtractor, VascularExtractor
        >>> from ct_idp.extraction.batch import process_single_case
        >>>
        >>> extractors = [
        ...     OrganMorphologyExtractor(),
        ...     VascularExtractor()
        ... ]
        >>>
        >>> result = process_single_case(
        ...     case_id="case_001",
        ...     image_path="ct.nii.gz",
        ...     mask_paths={"organ_seg": "seg.nii.gz", "body": "body.nii.gz"},
        ...     extractors=extractors
        ... )
        >>>
        >>> if result["status"] == "success":
        ...     features = result["features"]
    """
    try:
        logger.info(f"Processing {case_id}...")

        # Get mapping
        if mapping is None:
            mapping = get_mapping(segmentation_type)

        # Load image
        image_data, spacing, affine = load_nifti_as_ras(
            image_path, dtype=np.float32, case_id=case_id
        )

        # Load masks (supports either single NIfTI files or a directory of {slug}.nii.gz masks)
        masks = {}
        for mask_name, mask_path in mask_paths.items():
            if not mask_path:
                continue
            mp = Path(mask_path)
            if mp.is_dir() and mask_name == "organ_seg":
                merged, dir_body, dir_cyst = _assemble_multilabel_from_dir(
                    mp, image_data.shape, mapping, case_id
                )
                masks["organ_seg"] = merged
                if dir_body is not None and "body" not in masks:
                    masks["body"] = dir_body
                if dir_cyst is not None and "cyst" not in masks and "cysts" not in masks:
                    masks["cyst"] = dir_cyst
            elif mp.exists():
                mask_dtype = np.int16 if mask_name == "organ_seg" else np.uint8
                mask_data, _, _ = load_nifti_as_ras(
                    str(mp), dtype=mask_dtype, case_id=case_id
                )

                # Special handling for body mask: convert to binary (0 or 1)
                # Some body masks have values 1 and 2, we need binary
                if mask_name == "body":
                    mask_data = (mask_data > 0).astype(np.uint8)
                    logger.debug(f"{case_id}: Converted body mask to binary (0/1)")

                masks[mask_name] = mask_data
            else:
                logger.warning(f"{case_id}: Mask '{mask_name}' not found: {mask_path}")

        # Validate before extraction
        logger.debug(f"{case_id}: image_data.shape = {image_data.shape}, spacing = {spacing}, type = {type(spacing)}")

        # Extract features from all extractors
        features = {"case_id": case_id}
        for extractor in extractors:
            logger.debug(f"{case_id}: Running {extractor.__class__.__name__}")
            extractor_features = extractor.extract(
                image_data=image_data,
                masks=masks,
                spacing=spacing,
                mapping=mapping
            )
            features.update(extractor_features)

        logger.info(f"{case_id}: Success - extracted {len(features)} features")

        return {
            "case_id": case_id,
            "features": features,
            "status": "success",
            "error": None
        }

    except Exception as e:
        error_msg = f"{case_id}: Failed - {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())  # Changed to error level to always show

        return {
            "case_id": case_id,
            "features": {"case_id": case_id},
            "status": "failed",
            "error": str(e)
        }


# ============================================================================
# Parallel Batch Processing
# ============================================================================

def process_batch(
    cases: List[Dict[str, Any]],
    extractors: List[Any],
    n_jobs: int = 1,
    segmentation_type: str = "totalsegmentator",
    show_progress: bool = True,
    return_dataframe: bool = True
) -> Union[pd.DataFrame, List[Dict[str, Any]]]:
    """
    Process multiple cases in parallel.

    Args:
        cases: List of case dictionaries. Each dictionary should contain:
               - case_id: Unique identifier
               - image: Path to CT image
               - masks: Dictionary of {mask_name: path}
               Example:
               [
                   {
                       "case_id": "case_001",
                       "image": "/path/to/ct.nii.gz",
                       "masks": {
                           "organ_seg": "/path/to/seg.nii.gz",
                           "body": "/path/to/body.nii.gz"
                       }
                   },
                   ...
               ]
        extractors: List of initialized extractor instances
        n_jobs: Number of parallel processes (1 = sequential, -1 = all CPUs)
        segmentation_type: Type of segmentation
        show_progress: Show progress bar
        return_dataframe: Return as pandas DataFrame (True) or list of dicts (False)

    Returns:
        DataFrame with case_id and all features (if return_dataframe=True)
        or List of result dictionaries (if return_dataframe=False)

    Example:
        >>> from ct_idp.extraction.extractors import OrganMorphologyExtractor
        >>> from ct_idp.extraction.batch import process_batch
        >>>
        >>> cases = [
        ...     {
        ...         "case_id": "case_001",
        ...         "image": "data/case_001/ct.nii.gz",
        ...         "masks": {
        ...             "organ_seg": "data/case_001/seg.nii.gz",
        ...             "body": "data/case_001/body.nii.gz"
        ...         }
        ...     },
        ...     {
        ...         "case_id": "case_002",
        ...         "image": "data/case_002/ct.nii.gz",
        ...         "masks": {
        ...             "organ_seg": "data/case_002/seg.nii.gz",
        ...             "body": "data/case_002/body.nii.gz"
        ...         }
        ...     }
        ... ]
        >>>
        >>> extractors = [OrganMorphologyExtractor()]
        >>> df = process_batch(cases, extractors, n_jobs=4)
        >>> df.to_parquet("features.parquet")
    """
    import multiprocessing

    if n_jobs == -1:
        n_jobs = multiprocessing.cpu_count()

    logger.info(f"Processing {len(cases)} cases with {n_jobs} workers")

    # Get mapping once (shared across all processes)
    mapping = get_mapping(segmentation_type)

    results = []

    if n_jobs == 1:
        # Sequential processing
        iterator = tqdm(cases, desc="Processing cases") if show_progress else cases
        for case in iterator:
            result = process_single_case(
                case_id=case["case_id"],
                image_path=case["image"],
                mask_paths=case["masks"],
                extractors=extractors,
                mapping=mapping
            )
            results.append(result)

    else:
        # Parallel processing
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            # Submit all jobs
            future_to_case = {
                executor.submit(
                    process_single_case,
                    case_id=case["case_id"],
                    image_path=case["image"],
                    mask_paths=case["masks"],
                    extractors=extractors,
                    mapping=mapping
                ): case["case_id"]
                for case in cases
            }

            # Collect results with progress bar
            iterator = as_completed(future_to_case)
            if show_progress:
                iterator = tqdm(iterator, total=len(cases), desc="Processing cases")

            for future in iterator:
                case_id = future_to_case[future]
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    logger.error(f"Case {case_id} failed: {e}")
                    results.append({
                        "case_id": case_id,
                        "features": {"case_id": case_id},
                        "status": "failed",
                        "error": str(e)
                    })

    # Log summary
    n_success = sum(1 for r in results if r["status"] == "success")
    n_failed = len(results) - n_success
    logger.info(f"Batch complete: {n_success} succeeded, {n_failed} failed")

    if return_dataframe:
        return _results_to_dataframe(results)
    else:
        return results


def _results_to_dataframe(results: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert list of results to pandas DataFrame."""
    # Extract features from each result
    feature_dicts = [r["features"] for r in results]

    # Create DataFrame
    df = pd.DataFrame(feature_dicts)

    # Add status column
    df["processing_status"] = [r["status"] for r in results]

    # Move case_id and status to front
    cols = ["case_id", "processing_status"] + [c for c in df.columns if c not in ["case_id", "processing_status"]]
    df = df[cols]

    return df


# ============================================================================
# Helper: Load cases from CSV
# ============================================================================

def load_cases_from_csv(
    csv_path: str,
    case_id_col: str = "case_id",
    image_col: str = "ct_image",
    mask_cols: Dict[str, str] = None
) -> List[Dict[str, Any]]:
    """
    Load case configurations from CSV file with explicit column mapping.

    Args:
        csv_path: Path to CSV file
        case_id_col: Column name for case IDs (default: "case_id")
        image_col: Column name for CT image paths (default: "ct_image")
        mask_cols: Dictionary mapping mask names to CSV column names
                  Example: {"organ_seg": "seg_path",
                           "body": "body_path",
                           "cysts": "cyst_path"}

    Returns:
        List of case dictionaries ready for process_batch()

    CSV Example:
        case_id,ct_image,seg_path,body_path,cyst_path
        case_001,/data/images/case_001.nii.gz,/data/segs/case_001.nii.gz,/data/body/case_001.nii.gz,
        case_002,/data/images/case_002.nii.gz,/data/segs/case_002.nii.gz,/data/body/case_002.nii.gz,/data/cysts/case_002.nii.gz

    Example:
        >>> from ct_idp.extraction.batch import load_cases_from_csv, process_batch
        >>> from ct_idp.extraction.extractors import OrganMorphologyExtractor
        >>>
        >>> # Specify exact column names from your CSV
        >>> cases = load_cases_from_csv(
        ...     "cases.csv",
        ...     case_id_col="case_id",
        ...     image_col="ct_image",
        ...     mask_cols={
        ...         "organ_seg": "seg_path",    # mask name: CSV column
        ...         "body": "body_path",
        ...         "cysts": "cyst_path"
        ...     }
        ... )
        >>>
        >>> extractors = [OrganMorphologyExtractor()]
        >>> df = process_batch(cases, extractors, n_jobs=4)
    """
    if mask_cols is None:
        raise ValueError(
            "mask_cols is required. Specify mapping of mask names to CSV columns.\n"
            "Example: mask_cols={'organ_seg': 'seg_path', 'body': 'body_path'}"
        )

    df = pd.read_csv(csv_path)

    # Validate required columns
    required_cols = [case_id_col, image_col] + list(mask_cols.values())
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns in CSV: {missing_cols}\n"
            f"Available columns: {list(df.columns)}"
        )

    cases = []
    for _, row in df.iterrows():
        # Build masks dictionary
        masks = {}
        for mask_name, col_name in mask_cols.items():
            if pd.notna(row[col_name]):
                masks[mask_name] = str(row[col_name])

        case = {
            "case_id": str(row[case_id_col]),
            "image": str(row[image_col]),
            "masks": masks
        }
        cases.append(case)

    logger.info(f"Loaded {len(cases)} cases from {csv_path}")
    return cases

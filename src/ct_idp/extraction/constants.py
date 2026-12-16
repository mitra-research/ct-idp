"""
Segmentation Label Mappings for RadioPriors

This module provides label ID mappings for various segmentation models.
Supported models:
- TotalSegmentator (117 classes)
- DukeSeg (TBD - to be populated)
- Vista3D (TBD - to be populated)

Custom mappings can be loaded from CSV files with format: id,organ_name
"""

from typing import Dict, Optional, Set, List
import csv
from pathlib import Path


# ============================================================================
# TotalSegmentator v2 Mapping (117 classes)
# ============================================================================

TOTALSEG_CLASS_MAP = {
    # Organs (1-24)
    1: "spleen",
    2: "kidney_right",
    3: "kidney_left",
    4: "gallbladder",
    5: "liver",
    6: "stomach",
    7: "pancreas",
    8: "adrenal_gland_right",
    9: "adrenal_gland_left",

    # Lungs (10-14)
    10: "lung_upper_lobe_left",
    11: "lung_lower_lobe_left",
    12: "lung_upper_lobe_right",
    13: "lung_middle_lobe_right",
    14: "lung_lower_lobe_right",

    # Airways & Thyroid (15-17)
    15: "esophagus",
    16: "trachea",
    17: "thyroid_gland",

    # GI Tract (18-20)
    18: "small_bowel",
    19: "duodenum",
    20: "colon",

    # Pelvic (21-24)
    21: "urinary_bladder",
    22: "prostate",
    23: "kidney_cyst_left",
    24: "kidney_cyst_right",

    # Spine (25-50)
    25: "sacrum",
    26: "vertebrae_S1",
    27: "vertebrae_L5",
    28: "vertebrae_L4",
    29: "vertebrae_L3",
    30: "vertebrae_L2",
    31: "vertebrae_L1",
    32: "vertebrae_T12",
    33: "vertebrae_T11",
    34: "vertebrae_T10",
    35: "vertebrae_T9",
    36: "vertebrae_T8",
    37: "vertebrae_T7",
    38: "vertebrae_T6",
    39: "vertebrae_T5",
    40: "vertebrae_T4",
    41: "vertebrae_T3",
    42: "vertebrae_T2",
    43: "vertebrae_T1",
    44: "vertebrae_C7",
    45: "vertebrae_C6",
    46: "vertebrae_C5",
    47: "vertebrae_C4",
    48: "vertebrae_C3",
    49: "vertebrae_C2",
    50: "vertebrae_C1",

    # Cardiovascular (51-68)
    51: "heart",
    52: "aorta",
    53: "pulmonary_vein",
    54: "brachiocephalic_trunk",
    55: "subclavian_artery_right",
    56: "subclavian_artery_left",
    57: "common_carotid_artery_right",
    58: "common_carotid_artery_left",
    59: "brachiocephalic_vein_left",
    60: "brachiocephalic_vein_right",
    61: "atrial_appendage_left",
    62: "superior_vena_cava",
    63: "inferior_vena_cava",
    64: "portal_vein_and_splenic_vein",
    65: "iliac_artery_left",
    66: "iliac_artery_right",
    67: "iliac_vena_left",
    68: "iliac_vena_right",

    # Upper Extremity Bones (69-74)
    69: "humerus_left",
    70: "humerus_right",
    71: "scapula_left",
    72: "scapula_right",
    73: "clavicula_left",
    74: "clavicula_right",

    # Lower Extremity & Pelvis Bones (75-78)
    75: "femur_left",
    76: "femur_right",
    77: "hip_left",
    78: "hip_right",

    # Spinal Cord (79)
    79: "spinal_cord",

    # Muscles (80-89)
    80: "gluteus_maximus_left",
    81: "gluteus_maximus_right",
    82: "gluteus_medius_left",
    83: "gluteus_medius_right",
    84: "gluteus_minimus_left",
    85: "gluteus_minimus_right",
    86: "autochthon_left",
    87: "autochthon_right",
    88: "iliopsoas_left",
    89: "iliopsoas_right",

    # Head (90-91)
    90: "brain",
    91: "skull",

    # Ribs Left (92-103)
    92: "rib_left_1",
    93: "rib_left_2",
    94: "rib_left_3",
    95: "rib_left_4",
    96: "rib_left_5",
    97: "rib_left_6",
    98: "rib_left_7",
    99: "rib_left_8",
    100: "rib_left_9",
    101: "rib_left_10",
    102: "rib_left_11",
    103: "rib_left_12",

    # Ribs Right (104-115)
    104: "rib_right_1",
    105: "rib_right_2",
    106: "rib_right_3",
    107: "rib_right_4",
    108: "rib_right_5",
    109: "rib_right_6",
    110: "rib_right_7",
    111: "rib_right_8",
    112: "rib_right_9",
    113: "rib_right_10",
    114: "rib_right_11",
    115: "rib_right_12",

    # Sternum & Cartilage (116-117)
    116: "sternum",
    117: "costal_cartilages",
}


# ============================================================================
# DukeSeg Mapping
# TODO: Populate with actual DukeSeg labels when provided
# ============================================================================

DUKESEG_CLASS_MAP = {
    # Placeholder - will be populated with actual DukeSeg mapping
}


# ============================================================================
# Vista3D Mapping
# TODO: Populate with actual Vista3D labels when provided
# ============================================================================

VISTA3D_CLASS_MAP = {
    # Placeholder - will be populated with actual Vista3D mapping
}


# ============================================================================
# Semantic Groupings for TotalSegmentator
# ============================================================================

TOTALSEG_GROUPS = {
    "kidneys": {2, 3},
    "lungs": {10, 11, 12, 13, 14},
    "spine": set(range(25, 51)),
    "ribs": set(range(92, 116)),
    "ribs_left": set(range(92, 104)),
    "ribs_right": set(range(104, 116)),
    "bones": (
        set(range(25, 51)) |  # spine
        set(range(92, 116)) |  # ribs
        {116, 117} |  # sternum, costal cartilages
        set(range(69, 79)) |  # limb bones
        {91}  # skull
    ),
    "muscles": set(range(80, 90)),
    "vessels": {52, 53, 54, 55, 56, 57, 58, 59, 60, 62, 63, 64, 65, 66, 67, 68},
    "gas_organs": {10, 11, 12, 13, 14, 15, 16, 18, 19, 20},  # lungs + airways + bowel
}


# ============================================================================
# Mapping Registry
# ============================================================================

AVAILABLE_MAPPINGS = {
    "totalsegmentator": TOTALSEG_CLASS_MAP,
    "dukeseg": DUKESEG_CLASS_MAP,
    "vista3d": VISTA3D_CLASS_MAP,
}


# ============================================================================
# Helper Functions
# ============================================================================

def get_mapping(mapping_name: str) -> Dict[int, str]:
    """
    Get a built-in segmentation mapping by name.

    Args:
        mapping_name: One of 'totalsegmentator', 'dukeseg', 'vista3d'

    Returns:
        Dictionary mapping label IDs to organ names

    Raises:
        ValueError: If mapping name is not recognized
    """
    mapping_name = mapping_name.lower()

    if mapping_name not in AVAILABLE_MAPPINGS:
        available = ", ".join(AVAILABLE_MAPPINGS.keys())
        raise ValueError(
            f"Unknown mapping '{mapping_name}'. "
            f"Available mappings: {available}"
        )

    mapping = AVAILABLE_MAPPINGS[mapping_name]

    if not mapping:
        raise ValueError(
            f"Mapping '{mapping_name}' is not yet populated. "
            f"Please use a different mapping or provide a custom CSV."
        )

    return mapping


def load_mapping_from_csv(csv_path: str) -> Dict[int, str]:
    """
    Load custom segmentation mapping from CSV file.

    Expected CSV format:
        id,organ_name
        1,liver
        2,spleen
        3,kidney_right
        ...

    Args:
        csv_path: Path to CSV file with columns 'id' and 'organ_name'

    Returns:
        Dictionary mapping label IDs to organ names

    Raises:
        FileNotFoundError: If CSV file doesn't exist
        ValueError: If CSV format is invalid
    """
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    mapping = {}

    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)

        # Validate headers
        if 'id' not in reader.fieldnames or 'organ_name' not in reader.fieldnames:
            raise ValueError(
                f"CSV must have 'id' and 'organ_name' columns. "
                f"Found: {reader.fieldnames}"
            )

        for row_num, row in enumerate(reader, start=2):  # Start at 2 (header is row 1)
            try:
                label_id = int(row['id'])
                organ_name = row['organ_name'].strip()

                if not organ_name:
                    raise ValueError(f"Empty organ_name at row {row_num}")

                if label_id in mapping:
                    raise ValueError(
                        f"Duplicate label ID {label_id} at row {row_num}"
                    )

                mapping[label_id] = organ_name

            except ValueError as e:
                raise ValueError(f"Invalid data at row {row_num}: {e}")

    if not mapping:
        raise ValueError(f"No valid mappings found in CSV: {csv_path}")

    return mapping


def create_reverse_mapping(mapping: Dict[int, str]) -> Dict[str, int]:
    """
    Create reverse mapping from organ names to label IDs.

    Args:
        mapping: Dictionary mapping label IDs to organ names

    Returns:
        Dictionary mapping organ names to label IDs
    """
    return {v: k for k, v in mapping.items()}


def get_organ_id(
    mapping: Dict[int, str],
    organ_name: str,
    default: Optional[int] = None
) -> Optional[int]:
    """
    Get label ID for an organ name from a mapping.

    Args:
        mapping: Dictionary mapping label IDs to organ names
        organ_name: Name of the organ to look up
        default: Default value to return if organ not found

    Returns:
        Label ID or default value if not found
    """
    reverse_map = create_reverse_mapping(mapping)
    return reverse_map.get(organ_name, default)


def list_organs(mapping: Dict[int, str]) -> List[str]:
    """
    List all organ names in a mapping.

    Args:
        mapping: Dictionary mapping label IDs to organ names

    Returns:
        Sorted list of organ names
    """
    return sorted(mapping.values())


def validate_mapping(mapping: Dict[int, str]) -> bool:
    """
    Validate a segmentation mapping.

    Args:
        mapping: Dictionary mapping label IDs to organ names

    Returns:
        True if valid

    Raises:
        ValueError: If mapping is invalid
    """
    if not mapping:
        raise ValueError("Mapping is empty")

    # Check for duplicate organ names
    organ_names = list(mapping.values())
    if len(organ_names) != len(set(organ_names)):
        duplicates = [name for name in organ_names if organ_names.count(name) > 1]
        raise ValueError(f"Duplicate organ names found: {set(duplicates)}")

    # Check for non-positive IDs
    if any(label_id <= 0 for label_id in mapping.keys()):
        raise ValueError("All label IDs must be positive integers")

    return True

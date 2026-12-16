"""
Segmentation Label Mappings for RadioPriors

This module provides label ID mappings for various segmentation models.
Supported models:
- TotalSegmentator (117 classes)
- DukeSeg 2.0 (117/117 mapped from unified 500-structure SNOMED ontology)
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
# DukeSeg 2.0 Mapping (1-based canonical_index + 1 across unified 500-concept SNOMED ontology)
# Note: TotalSegmentator v2 remains the default mapping for Live Paper reproduction.
# ============================================================================

DUKESEG_CLASS_MAP = {
    8: 'adrenal_gland_left',
    9: 'adrenal_gland_right',
    12: 'aorta',
    14: 'atrial_appendage_left',
    30: 'brachiocephalic_trunk',
    31: 'brachiocephalic_vein_left',
    32: 'brachiocephalic_vein_right',
    33: 'brain',
    40: 'vertebrae_C1',
    41: 'vertebrae_C2',
    42: 'vertebrae_C3',
    43: 'vertebrae_C4',
    44: 'vertebrae_C5',
    45: 'vertebrae_C6',
    46: 'vertebrae_C7',
    60: 'clavicula_left',
    61: 'clavicula_right',
    64: 'colon',
    66: 'common_carotid_artery_left',
    67: 'common_carotid_artery_right',
    68: 'iliac_artery_left',
    69: 'iliac_artery_right',
    72: 'iliac_vena_left',
    73: 'iliac_vena_right',
    75: 'costal_cartilages',
    88: 'autochthon_left',
    89: 'autochthon_right',
    94: 'duodenum',
    97: 'esophagus',
    107: 'femur_left',
    108: 'femur_right',
    123: 'gallbladder',
    130: 'gluteus_maximus_left',
    131: 'gluteus_maximus_right',
    132: 'gluteus_medius_left',
    133: 'gluteus_medius_right',
    134: 'gluteus_minimus_left',
    135: 'gluteus_minimus_right',
    144: 'heart',
    145: 'hip_left',
    146: 'hip_right',
    149: 'humerus_left',
    150: 'humerus_right',
    155: 'iliopsoas_left',
    156: 'iliopsoas_right',
    162: 'inferior_vena_cava',
    182: 'kidney_cyst_left',
    183: 'kidney_cyst_right',
    184: 'kidney_left',
    185: 'kidney_right',
    186: 'vertebrae_L1',
    187: 'vertebrae_L2',
    188: 'vertebrae_L3',
    189: 'vertebrae_L4',
    190: 'vertebrae_L5',
    210: 'liver',
    213: 'lung_lower_lobe_left',
    214: 'lung_lower_lobe_right',
    247: 'lung_middle_lobe_right',
    270: 'pancreas',
    296: 'portal_vein_and_splenic_vein',
    302: 'prostate',
    306: 'pulmonary_vein',
    322: 'rib_left_10',
    323: 'rib_right_10',
    324: 'rib_left_11',
    325: 'rib_right_11',
    326: 'rib_left_12',
    327: 'rib_right_12',
    328: 'rib_left_1',
    329: 'rib_right_1',
    330: 'rib_left_2',
    331: 'rib_right_2',
    332: 'rib_left_3',
    333: 'rib_right_3',
    334: 'rib_left_4',
    335: 'rib_right_4',
    336: 'rib_left_5',
    337: 'rib_right_5',
    338: 'rib_left_6',
    339: 'rib_right_6',
    340: 'rib_left_7',
    341: 'rib_right_7',
    342: 'rib_left_8',
    343: 'rib_right_8',
    344: 'rib_left_9',
    345: 'rib_right_9',
    346: 'vertebrae_S1',
    347: 'sacrum',
    351: 'scapula_left',
    352: 'scapula_right',
    368: 'skull',
    369: 'small_bowel',
    374: 'spinal_cord',
    375: 'spleen',
    383: 'sternum',
    384: 'stomach',
    387: 'subclavian_artery_left',
    388: 'subclavian_artery_right',
    401: 'superior_vena_cava',
    405: 'vertebrae_T10',
    406: 'vertebrae_T11',
    407: 'vertebrae_T12',
    408: 'vertebrae_T1',
    409: 'vertebrae_T2',
    410: 'vertebrae_T3',
    411: 'vertebrae_T4',
    412: 'vertebrae_T5',
    413: 'vertebrae_T6',
    414: 'vertebrae_T7',
    415: 'vertebrae_T8',
    416: 'vertebrae_T9',
    439: 'thyroid_gland',
    477: 'trachea',
    487: 'lung_upper_lobe_left',
    488: 'lung_upper_lobe_right',
    489: 'urinary_bladder',
}

# Canonical DukeSeg 2.0 SNOMED slug -> CT-IDP / TotalSegmentator organ name
DUKESEG_SLUG_TO_CTIDP_ORGAN = {
    'adrenal_gland_left': 'adrenal_gland_left',
    'adrenal_gland_right': 'adrenal_gland_right',
    'aorta': 'aorta',
    'atrial_appendage_left': 'atrial_appendage_left',
    'brachiocephalic_trunk': 'brachiocephalic_trunk',
    'brachiocephalic_vein_left': 'brachiocephalic_vein_left',
    'brachiocephalic_vein_right': 'brachiocephalic_vein_right',
    'brain': 'brain',
    'c1_vertebra': 'vertebrae_C1',
    'c2_vertebra': 'vertebrae_C2',
    'c3_vertebra': 'vertebrae_C3',
    'c4_vertebra': 'vertebrae_C4',
    'c5_vertebra': 'vertebrae_C5',
    'c6_vertebra': 'vertebrae_C6',
    'c7_vertebra': 'vertebrae_C7',
    'clavicle_left': 'clavicula_left',
    'clavicle_right': 'clavicula_right',
    'colon': 'colon',
    'common_carotid_artery_left': 'common_carotid_artery_left',
    'common_carotid_artery_right': 'common_carotid_artery_right',
    'common_iliac_artery_left': 'iliac_artery_left',
    'common_iliac_artery_right': 'iliac_artery_right',
    'common_iliac_vein_left': 'iliac_vena_left',
    'common_iliac_vein_right': 'iliac_vena_right',
    'costal_cartilages': 'costal_cartilages',
    'deep_muscles_of_back_left': 'autochthon_left',
    'deep_muscles_of_back_right': 'autochthon_right',
    'duodenum': 'duodenum',
    'esophagus': 'esophagus',
    'femur_left': 'femur_left',
    'femur_right': 'femur_right',
    'gallbladder': 'gallbladder',
    'gluteus_maximus_muscle_left': 'gluteus_maximus_left',
    'gluteus_maximus_muscle_right': 'gluteus_maximus_right',
    'gluteus_medius_muscle_left': 'gluteus_medius_left',
    'gluteus_medius_muscle_right': 'gluteus_medius_right',
    'gluteus_minimus_muscle_left': 'gluteus_minimus_left',
    'gluteus_minimus_muscle_right': 'gluteus_minimus_right',
    'heart': 'heart',
    'hip_bone_left': 'hip_left',
    'hip_bone_right': 'hip_right',
    'humerus_left': 'humerus_left',
    'humerus_right': 'humerus_right',
    'iliopsoas_muscle_left': 'iliopsoas_left',
    'iliopsoas_muscle_right': 'iliopsoas_right',
    'inferior_vena_cava': 'inferior_vena_cava',
    'kidney_cyst_left': 'kidney_cyst_left',
    'kidney_cyst_right': 'kidney_cyst_right',
    'kidney_left': 'kidney_left',
    'kidney_right': 'kidney_right',
    'l1_vertebra': 'vertebrae_L1',
    'l2_vertebra': 'vertebrae_L2',
    'l3_vertebra': 'vertebrae_L3',
    'l4_vertebra': 'vertebrae_L4',
    'l5_vertebra': 'vertebrae_L5',
    'liver': 'liver',
    'lower_lobe_of_lung_left': 'lung_lower_lobe_left',
    'lower_lobe_of_lung_right': 'lung_lower_lobe_right',
    'middle_lobe_of_lung_right': 'lung_middle_lobe_right',
    'pancreas': 'pancreas',
    'portal_vein_and_splenic_vein': 'portal_vein_and_splenic_vein',
    'prostate': 'prostate',
    'pulmonary_vein': 'pulmonary_vein',
    'rib_10_left': 'rib_left_10',
    'rib_10_right': 'rib_right_10',
    'rib_11_left': 'rib_left_11',
    'rib_11_right': 'rib_right_11',
    'rib_12_left': 'rib_left_12',
    'rib_12_right': 'rib_right_12',
    'rib_1_left': 'rib_left_1',
    'rib_1_right': 'rib_right_1',
    'rib_2_left': 'rib_left_2',
    'rib_2_right': 'rib_right_2',
    'rib_3_left': 'rib_left_3',
    'rib_3_right': 'rib_right_3',
    'rib_4_left': 'rib_left_4',
    'rib_4_right': 'rib_right_4',
    'rib_5_left': 'rib_left_5',
    'rib_5_right': 'rib_right_5',
    'rib_6_left': 'rib_left_6',
    'rib_6_right': 'rib_right_6',
    'rib_7_left': 'rib_left_7',
    'rib_7_right': 'rib_right_7',
    'rib_8_left': 'rib_left_8',
    'rib_8_right': 'rib_right_8',
    'rib_9_left': 'rib_left_9',
    'rib_9_right': 'rib_right_9',
    's1_vertebra': 'vertebrae_S1',
    'sacrum': 'sacrum',
    'scapula_left': 'scapula_left',
    'scapula_right': 'scapula_right',
    'skull': 'skull',
    'small_intestine': 'small_bowel',
    'spinal_cord': 'spinal_cord',
    'spleen': 'spleen',
    'sternum': 'sternum',
    'stomach': 'stomach',
    'subclavian_artery_left': 'subclavian_artery_left',
    'subclavian_artery_right': 'subclavian_artery_right',
    'superior_vena_cava': 'superior_vena_cava',
    't10_vertebra': 'vertebrae_T10',
    't11_vertebra': 'vertebrae_T11',
    't12_vertebra': 'vertebrae_T12',
    't1_vertebra': 'vertebrae_T1',
    't2_vertebra': 'vertebrae_T2',
    't3_vertebra': 'vertebrae_T3',
    't4_vertebra': 'vertebrae_T4',
    't5_vertebra': 'vertebrae_T5',
    't6_vertebra': 'vertebrae_T6',
    't7_vertebra': 'vertebrae_T7',
    't8_vertebra': 'vertebrae_T8',
    't9_vertebra': 'vertebrae_T9',
    'thyroid_gland': 'thyroid_gland',
    'trachea': 'trachea',
    'upper_lobe_of_lung_left': 'lung_upper_lobe_left',
    'upper_lobe_of_lung_right': 'lung_upper_lobe_right',
    'urinary_bladder': 'urinary_bladder',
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
    "dukeseg2": DUKESEG_CLASS_MAP,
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

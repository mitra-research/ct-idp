#!/usr/bin/env python3
"""
Create batch processing CSV for Duke dataset.

Reads case_ids from Duke disease labels CSV and creates a batch CSV
with paths to CT images and segmentations for processing.
"""
from pathlib import Path
import csv
import pandas as pd

# Duke data paths
CT_IMAGES_FOLDER_PATH = Path("/scratch/railabs/ld258/dataset/DUHS/26kPlus400ksubset/26k_subset_abdomen_nifti")
SEG_BASE_PATH = Path("/scratch/railabs/ld258/dataset/DUHS/26kPlus400ksubset/totalseg_segmentations")
SEG_FOLDER_PATH = SEG_BASE_PATH / "total"
BODY_FOLDER_PATH = SEG_BASE_PATH / "body"
CYST_FOLDER_PATH = SEG_BASE_PATH / "kidney_cysts"

# Input: Duke disease labels CSV
LABELS_CSV = Path("/scratch/railabs/ld258/output/ct_triage/macroradiomics/duke/duke_disease_labels.csv")

# Output: Batch CSV for feature extraction
OUT_CSV = Path("/scratch/railabs/ld258/temp/duke_batch.csv")


def stem_niigz(p: Path) -> str:
    """Strip .nii.gz extension to get case_id."""
    return p.name[:-7] if p.name.endswith(".nii.gz") else p.stem


def idx(folder: Path) -> dict:
    """Create a dictionary mapping case_id to full file path."""
    if not folder.exists():
        print(f"⚠ Warning: Folder not found: {folder}")
        return {}
    file_dict = {stem_niigz(p): str(p.resolve()) for p in folder.glob("*.nii.gz")}
    print(f"  Found {len(file_dict)} files in {folder.name}/")
    return file_dict


def main():
    print("=" * 70)
    print("Creating Duke Batch Processing CSV")
    print("=" * 70)

    # 1. Load case_ids from labels CSV
    print(f"\n1. Loading case_ids from labels CSV:")
    print(f"   {LABELS_CSV}")

    if not LABELS_CSV.exists():
        raise FileNotFoundError(f"Labels CSV not found: {LABELS_CSV}")

    df_labels = pd.read_csv(LABELS_CSV)
    if 'case_id' not in df_labels.columns:
        raise ValueError(f"'case_id' column not found in {LABELS_CSV}")

    label_case_ids = set(df_labels['case_id'].astype(str))
    print(f"   Found {len(label_case_ids)} case_ids in labels CSV")

    # 2. Index Duke data folders
    print(f"\n2. Indexing Duke data folders:")
    print(f"   CT images: {CT_IMAGES_FOLDER_PATH}")
    ct_idx = idx(CT_IMAGES_FOLDER_PATH)

    print(f"   Segmentations:")
    print(f"     Total: {SEG_FOLDER_PATH}")
    seg_idx = idx(SEG_FOLDER_PATH)

    print(f"     Body: {BODY_FOLDER_PATH}")
    body_idx = idx(BODY_FOLDER_PATH)

    print(f"     Kidney cysts: {CYST_FOLDER_PATH}")
    cyst_idx = idx(CYST_FOLDER_PATH)

    # 3. Find cases with all required files
    print(f"\n3. Finding cases with all required files...")

    ct_available = set(ct_idx.keys())
    seg_available = set(seg_idx.keys())
    body_available = set(body_idx.keys())
    cyst_available = set(cyst_idx.keys())

    # Cases that have all files
    all_files_available = ct_available & seg_available & body_available & cyst_available

    # Intersection with label case_ids
    common_ids = label_case_ids & all_files_available

    print(f"   Cases in labels CSV: {len(label_case_ids)}")
    print(f"   Cases with CT images: {len(label_case_ids & ct_available)}")
    print(f"   Cases with segmentations: {len(label_case_ids & seg_available)}")
    print(f"   Cases with body masks: {len(label_case_ids & body_available)}")
    print(f"   Cases with cyst masks: {len(label_case_ids & cyst_available)}")
    print(f"   Cases with ALL files: {len(common_ids)}")

    if len(common_ids) == 0:
        print("\n❌ ERROR: No cases found with all required files!")
        print("\nPlease verify:")
        print(f"  1. CT images folder: {CT_IMAGES_FOLDER_PATH}")
        print(f"  2. Segmentation folders under: {SEG_BASE_PATH}")
        print(f"  3. case_id format matches between labels CSV and data files")
        return

    # 4. Create output CSV
    print(f"\n4. Creating batch CSV...")
    case_ids = sorted(common_ids)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "ct_image", "seg_path", "body_path", "cyst_path"])
        w.writeheader()
        for cid in case_ids:
            w.writerow({
                "case_id": cid,
                "ct_image": ct_idx[cid],
                "seg_path": seg_idx.get(cid, ""),
                "body_path": body_idx.get(cid, ""),
                "cyst_path": cyst_idx.get(cid, ""),
            })

    print(f"   ✓ Saved {len(case_ids)} cases to: {OUT_CSV}")

    # 5. Summary
    print("\n" + "=" * 70)
    print("Batch CSV Creation Complete!")
    print("=" * 70)
    print(f"Total cases: {len(case_ids)}")
    print(f"Output file: {OUT_CSV}")
    print("\nYou can now run feature extraction:")
    print(f"  cd /home/ld258/ipredict/macro-radiomics/macro-radiomics/examples")
    print(f"  python simple_batch_example.py \\")
    print(f"      --csv {OUT_CSV} \\")
    print(f"      --output_dir /scratch/railabs/ld258/results/duke_features \\")
    print(f"      --n_workers 64 \\")
    print(f"      --fast \\")
    print(f"      --yes")
    print()


if __name__ == "__main__":
    main()

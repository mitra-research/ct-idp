#!/usr/bin/env python3
from pathlib import Path
import csv

CT_IMAGES_FOLDER_PATH = Path("/scratch/railabs/ld258/dataset/merlin/merlinabdominalctdataset/merlin_data/")
SEG_FOLDER_PATH       = Path("/scratch/railabs/ld258/dataset/merlin/segmentation/total/")
BODY_FOLDER_PATH      = Path("/scratch/railabs/ld258/dataset/merlin/segmentation/body/")
CYST_FOLDER_PATH      = Path("/scratch/railabs/ld258/dataset/merlin/segmentation/kidney_cysts/")
OUT_CSV               = Path("/scratch/railabs/ld258/temp/merlin_batch.csv")

def stem_niigz(p: Path) -> str:
    return p.name[:-7] if p.name.endswith(".nii.gz") else p.stem  # strip .nii.gz

def idx(folder: Path) -> dict:
    return {stem_niigz(p): str(p.resolve()) for p in folder.glob("*.nii.gz")}

ct_idx   = idx(CT_IMAGES_FOLDER_PATH)
seg_idx  = idx(SEG_FOLDER_PATH)
body_idx = idx(BODY_FOLDER_PATH)
cyst_idx = idx(CYST_FOLDER_PATH)

common_ids = set(ct_idx) & set(seg_idx) & set(body_idx) & set(cyst_idx)
case_ids = sorted(common_ids)

with OUT_CSV.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["case_id","ct_image","seg_path","body_path","cyst_path"])
    w.writeheader()
    for cid in case_ids:
        w.writerow({
            "case_id": cid,
            "ct_image": ct_idx[cid],
            "seg_path": seg_idx.get(cid, ""),
            "body_path": body_idx.get(cid, ""),
            "cyst_path": cyst_idx.get(cid, ""),
        })

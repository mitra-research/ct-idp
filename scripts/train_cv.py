#!/usr/bin/env python3
"""CT-IDP 3-Stage Sparse Elastic-Net CV Training Entrypoint (Stage 0 corr prune -> Stage 1 5-fold CV -> Stage 2 SAGA fit)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ct_idp.classification.data.loader import DataLoader, load_dataset_config
from ct_idp.classification.pipeline import Pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description="Train CT-IDP sparse interpretable elastic-net classifiers")
    ap.add_argument("--dataset-config", type=Path, default=Path("configs/datasets/merlin.yaml"))
    ap.add_argument("--hyperparams-config", type=Path, default=Path("configs/hyperparams.yaml"))
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()

    ds_cfg = load_dataset_config(args.dataset_config)
    pipe = Pipeline(dataset_config=ds_cfg, hyperparams_path=args.hyperparams_config, output_dir=args.output_dir)
    pipe.run()


if __name__ == "__main__":
    main()

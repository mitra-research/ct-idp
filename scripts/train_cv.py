#!/usr/bin/env python3
"""CT-IDP 3-Stage Sparse Elastic-Net CV Training Entrypoint (Stage 0 corr prune -> Stage 1 5-fold CV -> Stage 2 SAGA fit)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ct_idp.classification.pipeline import Pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description="Train CT-IDP sparse interpretable elastic-net classifiers")
    ap.add_argument("--dataset-config", type=Path, default=REPO_ROOT / "configs" / "datasets" / "merlin.yaml")
    ap.add_argument("--hyperparams-config", type=Path, default=REPO_ROOT / "configs" / "hyperparams.yaml")
    ap.add_argument("--run-name", type=str, default=None, help="Optional run subdirectory name")
    ap.add_argument("--parent-run-name", type=str, default=None, help="Parent run name for independent_test datasets")
    ap.add_argument("--output-dir", type=Path, default=None, help="Optional explicit output directory")
    args = ap.parse_args()

    pipe = Pipeline(
        dataset_config_path=args.dataset_config,
        hyperparams_path=args.hyperparams_config,
        project_root=REPO_ROOT,
        run_name=args.run_name,
        parent_run_name=args.parent_run_name,
        output_dir=args.output_dir,
    )
    pipe.run_full_pipeline()


if __name__ == "__main__":
    main()

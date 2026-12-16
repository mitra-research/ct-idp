"""
Data loading utilities for the ML pipeline.

Handles loading features, labels, and splits from various dataset configurations.
"""

from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import pandas as pd
import yaml

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_env_vars(obj: Any) -> Any:
    """Recursively expand ${VAR} and ${VAR:-default} in parsed YAML strings."""
    if isinstance(obj, str):
        def _repl(m: re.Match) -> str:
            var, default = m.group(1), m.group(2)
            val = os.environ.get(var)
            if val is not None and val != "":
                return val
            return default if default is not None else m.group(0)
        return os.path.expanduser(_ENV_PATTERN.sub(_repl, obj))
    if isinstance(obj, dict):
        return {k: _expand_env_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env_vars(v) for v in obj]
    return obj


def load_dataset_config(config_path: str | Path) -> Dict[str, Any]:
    """
    Load dataset configuration from YAML file with ${VAR:-default} expansion.

    Args:
        config_path: Path to the dataset YAML configuration file.

    Returns:
        Dictionary containing dataset configuration.
    """
    config_path = Path(config_path)
    with open(config_path) as f:
        config = yaml.safe_load(f)
    return _expand_env_vars(config)


def load_disease_config(config_path: str | Path) -> Dict[str, Any]:
    """
    Dynamically load disease configuration from Python module.

    Args:
        config_path: Path to the disease_config.py file.

    Returns:
        Dictionary with DISEASE_CONFIGS and ALL_DISEASES from the module.
    """
    import sys

    config_path = Path(config_path).resolve()
    module_name = f"disease_config_{config_path.stem}_{id(config_path)}"

    spec = importlib.util.spec_from_file_location(module_name, config_path)
    module = importlib.util.module_from_spec(spec)

    # Register module in sys.modules before executing (required for dataclasses in Python 3.9)
    sys.modules[module_name] = module

    try:
        spec.loader.exec_module(module)
    except Exception as e:
        # Clean up on failure
        sys.modules.pop(module_name, None)
        raise e

    return {
        "DISEASE_CONFIGS": module.DISEASE_CONFIGS,
        "ALL_DISEASES": module.ALL_DISEASES,
        "DiseaseConfig": module.DiseaseConfig,
    }


class DataLoader:
    """
    Dataset-agnostic data loader for the ML pipeline.

    Handles loading features, labels, and train/val/test splits
    from various dataset configurations.
    """

    def __init__(self, dataset_config: Dict[str, Any], project_root: Optional[Path] = None):
        """
        Initialize the data loader.

        Args:
            dataset_config: Dataset configuration dictionary (from YAML).
            project_root: Root directory of the project (for resolving relative paths).
        """
        self.config = dataset_config
        self.project_root = project_root or Path(__file__).resolve().parents[4]
        self.name = dataset_config["name"]
        self.mode = dataset_config.get("mode", "development")

        # Parse paths
        self.paths = dataset_config["paths"]
        self.schema = dataset_config["schema"]

        # Cache for loaded data
        self._features_df: Optional[pd.DataFrame] = None
        self._labels_df: Optional[pd.DataFrame] = None
        self._splits: Optional[Dict[str, List[str]]] = None

    def _resolve_path(self, raw_path: str | Path) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else (self.project_root / p)

    @property
    def case_id_column(self) -> str:
        """Get the case ID column name."""
        return self.schema["case_id_column"]

    @property
    def label_positive(self) -> int:
        """Get the positive label value."""
        return self.schema["label_positive"]

    @property
    def label_negative(self) -> int:
        """Get the negative label value."""
        return self.schema["label_negative"]

    @property
    def label_uncertain(self) -> int:
        """Get the uncertain label value (excluded from training)."""
        return self.schema["label_uncertain"]

    def load_features(self, force_reload: bool = False) -> pd.DataFrame:
        """
        Load features from parquet file.

        Args:
            force_reload: If True, reload even if already cached.

        Returns:
            DataFrame with features indexed by case_id.
        """
        if self._features_df is not None and not force_reload:
            return self._features_df

        parquet_path = self._resolve_path(self.paths["features_parquet"])
        print(f"Loading features from {parquet_path}...")

        df = pd.read_parquet(parquet_path)

        # Ensure case_id is the index
        if self.case_id_column in df.columns:
            df = df.set_index(self.case_id_column)
        elif df.index.name != self.case_id_column:
            # Assume index is already case_id
            df.index.name = self.case_id_column

        self._features_df = df
        print(f"Loaded {len(df)} samples with {len(df.columns)} features.")
        return df

    def load_labels(self, force_reload: bool = False) -> pd.DataFrame:
        """
        Load labels from CSV file.

        Args:
            force_reload: If True, reload even if already cached.

        Returns:
            DataFrame with disease labels indexed by case_id.
        """
        if self._labels_df is not None and not force_reload:
            return self._labels_df

        csv_path = self._resolve_path(self.paths["labels_csv"])
        print(f"Loading labels from {csv_path}...")

        df = pd.read_csv(csv_path)

        # Ensure case_id is the index
        if self.case_id_column in df.columns:
            df = df.set_index(self.case_id_column)

        self._labels_df = df
        print(f"Loaded labels for {len(df)} samples.")
        return df

    def load_splits(self, force_reload: bool = False) -> Dict[str, List[str]]:
        """
        Load train/val/test splits from text files.

        Args:
            force_reload: If True, reload even if already cached.

        Returns:
            Dictionary with 'train', 'val', 'test' keys containing case IDs.
        """
        if self._splits is not None and not force_reload:
            return self._splits

        splits_dir = self._resolve_path(self.paths["splits_dir"])
        print(f"Loading splits from {splits_dir}...")

        splits = {}
        for split_name in ["train", "val", "test"]:
            split_file = splits_dir / f"{split_name}_ids.txt"
            if split_file.exists():
                with open(split_file) as f:
                    ids = [line.strip() for line in f if line.strip()]
                splits[split_name] = ids
                print(f"  {split_name}: {len(ids)} samples")
            else:
                print(f"  Warning: {split_file} not found")
                splits[split_name] = []

        self._splits = splits
        return splits

    def get_split_ids(self, split: str) -> List[str]:
        """
        Get case IDs for a specific split.

        Args:
            split: One of 'train', 'val', 'test', 'dev' (train+val), or 'all'.

        Returns:
            List of case IDs.
        """
        splits = self.load_splits()

        if split == "dev":
            return splits["train"] + splits["val"]
        elif split == "all":
            return splits["train"] + splits["val"] + splits["test"]
        elif split in splits:
            return splits[split]
        else:
            raise ValueError(f"Unknown split: {split}. Use 'train', 'val', 'test', 'dev', or 'all'.")

    def get_features_for_cases(
        self,
        case_ids: List[str],
        feature_names: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Get features for specific cases.

        Args:
            case_ids: List of case IDs to retrieve.
            feature_names: Optional list of feature names to select.
                          If None, returns all features.

        Returns:
            DataFrame with features for the specified cases.
        """
        features_df = self.load_features()

        # Filter to requested case IDs (handle missing gracefully)
        available_ids = [cid for cid in case_ids if cid in features_df.index]
        if len(available_ids) < len(case_ids):
            missing = set(case_ids) - set(available_ids)
            print(f"Warning: {len(missing)} case IDs not found in features.")

        df = features_df.loc[available_ids]

        # Select specific features if requested
        if feature_names is not None:
            available_features = [f for f in feature_names if f in df.columns]
            if len(available_features) < len(feature_names):
                missing_features = set(feature_names) - set(available_features)
                print(f"Warning: {len(missing_features)} features not found: {missing_features}")
            df = df[available_features]

        return df

    def get_labels_for_cases(
        self,
        case_ids: List[str],
        diseases: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Get labels for specific cases.

        Args:
            case_ids: List of case IDs to retrieve.
            diseases: Optional list of disease names to select.
                     If None, returns all disease columns.

        Returns:
            DataFrame with labels for the specified cases.
        """
        labels_df = self.load_labels()

        # Filter to requested case IDs
        available_ids = [cid for cid in case_ids if cid in labels_df.index]
        df = labels_df.loc[available_ids]

        # Select specific diseases if requested
        if diseases is not None:
            available_diseases = [d for d in diseases if d in df.columns]
            df = df[available_diseases]

        return df

    def get_runs_dir(self) -> Path:
        """Get the runs output directory for this dataset."""
        return self._resolve_path(self.paths["runs_dir"])

    def get_disease_config_path(self) -> Path:
        """Get the path to the disease configuration file."""
        disease_config_rel = self.config["disease_config"]
        return self.project_root / disease_config_rel

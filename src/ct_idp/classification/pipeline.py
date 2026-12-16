"""
ML Pipeline Orchestrator.

Coordinates the full ML pipeline:
1. Stage 0: Correlation-based feature pruning
2. Stage 1: CV-based feature selection
3. Stage 2: Final model training and evaluation

Supports both standard (same dataset) and cross-dataset evaluation modes.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional

import numpy as np
import pandas as pd
import yaml

from .data.loader import DataLoader, load_dataset_config, load_disease_config
from .data.stats import FeatureStatsManager
from .preprocessing.normalization import build_feature_matrix
from .feature_selection.correlation_pruning import (
    CorrelationPruner,
    write_pruned_config_file,
)
from .feature_selection.cv_selection import CVFeatureSelector
from .models.elastic_net_lr import ElasticNetTrainer


class Pipeline:
    """
    Main ML pipeline orchestrator.

    Handles the full training pipeline with dataset-agnostic configuration.
    """

    def __init__(
        self,
        dataset_config_path: str | Path,
        hyperparams_path: str | Path,
        project_root: Optional[Path] = None,
        run_name: Optional[str] = None,
        parent_run_name: Optional[str] = None,
        output_dir: Optional[Path] = None,
    ):
        """
        Initialize the pipeline.

        Args:
            dataset_config_path: Path to dataset YAML config.
            hyperparams_path: Path to hyperparameters YAML config.
            project_root: Root directory of the project.
            run_name: Name for this run (used in output directory).
            parent_run_name: Name of parent run to load artifacts from (for independent_test mode).
            output_dir: Optional explicit directory for run outputs.
        """
        self.project_root = project_root or Path(__file__).resolve().parents[3]

        # Load configs
        self.dataset_config = load_dataset_config(dataset_config_path)
        with open(hyperparams_path) as f:
            self.hyperparams = yaml.safe_load(f)

        # Check dataset mode
        self.mode = self.dataset_config.get("mode", "development")
        self.parent_dataset_name = self.dataset_config.get("parent_dataset")

        # Initialize data loader
        self.data_loader = DataLoader(self.dataset_config, self.project_root)

        # Handle parent dataset for independent_test mode
        self.parent_config: Optional[Dict] = None
        self.parent_run_dir: Optional[Path] = None

        if self.mode == "independent_test":
            if not self.parent_dataset_name:
                raise ValueError(
                    f"Dataset '{self.data_loader.name}' has mode=independent_test "
                    "but no parent_dataset specified in config"
                )
            self._load_parent_config(parent_run_name)

        # Load disease config (from parent if independent_test mode with null disease_config)
        disease_config_rel = self.dataset_config.get("disease_config")
        if disease_config_rel and disease_config_rel != "null":
            disease_config_path = self.project_root / disease_config_rel
        elif self.parent_config:
            # Use parent's disease config
            parent_disease_config_rel = self.parent_config.get("disease_config")
            disease_config_path = self.project_root / parent_disease_config_rel
            print(f"Using parent's disease config: {disease_config_path}")
        else:
            disease_config_path = self.data_loader.get_disease_config_path()

        self.disease_module = load_disease_config(disease_config_path)
        self.disease_configs = self.disease_module["DISEASE_CONFIGS"]
        self.all_diseases = self.disease_module["ALL_DISEASES"]

        # Setup run directory
        self.run_name = run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(output_dir) if output_dir is not None else (self.data_loader.get_runs_dir() / self.run_name)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Components (initialized during run)
        self.stats_manager: Optional[FeatureStatsManager] = None
        self.correlation_pruner: Optional[CorrelationPruner] = None
        self.cv_selector: Optional[CVFeatureSelector] = None
        self.trainer: Optional[ElasticNetTrainer] = None

        # Current disease config (evolves through stages)
        self.current_disease_configs = self.disease_configs

        print(f"Pipeline initialized for dataset: {self.data_loader.name}")
        print(f"Mode: {self.mode}")
        if self.parent_dataset_name:
            print(f"Parent dataset: {self.parent_dataset_name}")
        print(f"Run directory: {self.run_dir}")
        print(f"Diseases: {len(self.all_diseases)}")

    def _load_parent_config(self, parent_run_name: Optional[str] = None) -> None:
        """
        Load parent dataset configuration and find its run directory.

        Args:
            parent_run_name: Specific run name to use. If None, uses the latest run.
        """
        # Load parent dataset config
        parent_config_path = self.project_root / "configs" / "datasets" / f"{self.parent_dataset_name}.yaml"
        if not parent_config_path.exists():
            raise ValueError(f"Parent dataset config not found: {parent_config_path}")

        self.parent_config = load_dataset_config(parent_config_path)

        # Find parent run directory
        parent_runs_dir = Path(self.parent_config["paths"]["runs_dir"])

        if parent_run_name:
            self.parent_run_dir = parent_runs_dir / parent_run_name
        else:
            # Find the latest run
            if parent_runs_dir.exists():
                runs = sorted(parent_runs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
                if runs:
                    self.parent_run_dir = runs[0]

        if not self.parent_run_dir or not self.parent_run_dir.exists():
            raise ValueError(
                f"No runs found for parent dataset '{self.parent_dataset_name}'. "
                "Run the parent dataset first to generate feature_stats.json"
            )

        print(f"Using parent run: {self.parent_run_dir}")

    def _get_all_features(self) -> List[str]:
        """Get all unique features across all diseases."""
        all_features = set()
        for disease, config in self.current_disease_configs.items():
            all_features.update(config.scalar_features)
            all_features.update(config.derived_features)
        return list(all_features)

    def _save_run_config(self) -> None:
        """Save run configuration for reproducibility."""
        config = {
            "dataset": self.dataset_config,
            "hyperparams": self.hyperparams,
            "run_name": self.run_name,
            "timestamp": datetime.now().isoformat(),
        }

        with open(self.run_dir / "run_config.json", "w") as f:
            json.dump(config, f, indent=2)

    def load_parent_artifacts(self) -> None:
        """
        Load artifacts (feature_stats, disease_config) from parent run.

        Used for independent_test mode to inherit parent's normalization stats.
        """
        if not self.parent_run_dir:
            raise ValueError("No parent run directory set")

        print(f"\n{'='*60}")
        print(f"Loading Artifacts from Parent: {self.parent_dataset_name}")
        print(f"{'='*60}")

        # Load feature stats from parent
        parent_stats_path = self.parent_run_dir / "feature_stats.json"
        if parent_stats_path.exists():
            self.stats_manager = FeatureStatsManager.load(parent_stats_path)
            print(f"Loaded feature stats from parent: {parent_stats_path}")
        else:
            raise ValueError(f"Parent feature_stats.json not found: {parent_stats_path}")

        # Load final disease config from parent (post-pruning)
        parent_final_config_path = self.parent_run_dir / "disease_config_final.py"
        if parent_final_config_path.exists():
            parent_disease_module = load_disease_config(parent_final_config_path)
            self.current_disease_configs = parent_disease_module["DISEASE_CONFIGS"]
            self.all_diseases = parent_disease_module["ALL_DISEASES"]
            print(f"Loaded pruned disease config from parent: {parent_final_config_path}")
        else:
            print("Warning: Parent disease_config_final.py not found, using base config")

    def compute_feature_stats(self, split: str = "train") -> FeatureStatsManager:
        """
        Compute feature statistics from the specified split.

        For independent_test mode, loads stats from parent instead.

        Args:
            split: Which split to compute stats from ('train', 'dev', 'all').

        Returns:
            FeatureStatsManager with computed statistics.
        """
        # For independent_test mode, load from parent instead of computing
        if self.mode == "independent_test" and self.parent_run_dir:
            self.load_parent_artifacts()
            return self.stats_manager

        print(f"\n{'='*60}")
        print("Computing Feature Statistics")
        print(f"{'='*60}")

        # Get case IDs
        case_ids = self.data_loader.get_split_ids(split)
        print(f"Using {len(case_ids)} samples from '{split}' split")

        # Get all features
        all_features = self._get_all_features()
        print(f"Computing stats for {len(all_features)} features")

        # Load features
        features_df = self.data_loader.get_features_for_cases(case_ids, all_features)

        # Compute stats
        self.stats_manager = FeatureStatsManager()
        self.stats_manager.compute_from_dataframe(features_df, all_features)

        # Save stats
        stats_path = self.run_dir / "feature_stats.json"
        self.stats_manager.save(stats_path)

        return self.stats_manager

    def load_feature_stats(self, path: str | Path) -> FeatureStatsManager:
        """
        Load feature statistics from file (for cross-dataset evaluation).

        Args:
            path: Path to feature_stats.json.

        Returns:
            FeatureStatsManager with loaded statistics.
        """
        self.stats_manager = FeatureStatsManager.load(path)
        return self.stats_manager

    def run_correlation_pruning(self) -> Dict[str, Any]:
        """
        Run Stage 0: Correlation-based feature pruning.

        Returns:
            Dictionary with pruned disease configs.
        """
        print(f"\n{'='*60}")
        print("Stage 0: Correlation Pruning")
        print(f"{'='*60}")

        threshold = self.hyperparams["correlation_pruning"]["threshold"]
        print(f"Correlation threshold: {threshold}")

        # Get dev set features
        dev_ids = self.data_loader.get_split_ids("dev")
        all_features = self._get_all_features()
        features_df = self.data_loader.get_features_for_cases(dev_ids, all_features)

        # Run pruning
        self.correlation_pruner = CorrelationPruner(threshold=threshold)
        pruned_configs = self.correlation_pruner.get_pruned_config(
            self.current_disease_configs, features_df
        )

        # Save report
        self.correlation_pruner.save_report(self.run_dir / "correlation_pruning_report.json")
        self.correlation_pruner.print_summary()

        # Write pruned config file
        write_pruned_config_file(
            pruned_configs,
            self.run_dir / "disease_config_corr_pruned.py",
            header_comment=f"Correlation-pruned config (threshold={threshold})",
        )

        # Update current config
        self.current_disease_configs = {
            disease: type(self.disease_configs[disease])(
                scalar_features=config["scalar_features"],
                derived_features=config["derived_features"],
            )
            for disease, config in pruned_configs.items()
        }

        return pruned_configs

    def run_cv_selection(self) -> Dict[str, List[str]]:
        """
        Run Stage 1: CV-based feature selection.

        Returns:
            Dictionary mapping disease -> selected features.
        """
        print(f"\n{'='*60}")
        print("Stage 1: CV Feature Selection")
        print(f"{'='*60}")

        cv_params = self.hyperparams["cv_selection"]
        elastic_params = self.hyperparams["elastic_net"]

        print(f"CV folds: {cv_params['n_splits']}")
        print(f"Selection threshold: {cv_params['selection_frequency_threshold']}")

        # Ensure stats are computed
        if self.stats_manager is None:
            self.compute_feature_stats("train")

        # Initialize selector
        self.cv_selector = CVFeatureSelector(
            n_splits=cv_params["n_splits"],
            selection_freq_threshold=cv_params["selection_frequency_threshold"],
            min_features=cv_params["min_features"],
            C_grid=elastic_params["C_grid"],
            l1_ratio_grid=elastic_params["l1_ratio_grid"],
            selection_metric=cv_params["selection_metric"],
            max_iter=elastic_params["max_iter"],
            tol=elastic_params["tol"],
            random_state=elastic_params["random_state"],
        )

        # Get dev set data
        dev_ids = self.data_loader.get_split_ids("dev")
        features_df = self.data_loader.load_features()
        labels_df = self.data_loader.load_labels()

        # Filter to dev set
        available_dev_ids = [cid for cid in dev_ids if cid in features_df.index and cid in labels_df.index]
        features_dev = features_df.loc[available_dev_ids]
        labels_dev = labels_df.loc[available_dev_ids]

        # Process each disease
        selected_configs = {}

        for disease in self.all_diseases:
            print(f"\nProcessing {disease}...")

            config = self.current_disease_configs[disease]
            feature_names = list(config.scalar_features) + list(config.derived_features)

            if not feature_names:
                print(f"  No features for {disease}, skipping")
                continue

            # Build feature matrix
            X, valid_mask = build_feature_matrix(
                features_dev, feature_names, self.stats_manager
            )

            # Get labels
            if disease not in labels_dev.columns:
                print(f"  {disease} not in labels, skipping")
                continue

            y = labels_dev[disease].values

            # Run CV selection
            selected = self.cv_selector.select_features_for_disease(
                disease, feature_names, X, y, valid_mask
            )

            # Separate into scalar/derived
            scalar_selected = [f for f in selected if f in config.scalar_features]
            derived_selected = [f for f in selected if f in config.derived_features]

            selected_configs[disease] = {
                "scalar_features": scalar_selected,
                "derived_features": derived_selected,
            }

            print(f"  Selected {len(selected)}/{len(feature_names)} features")

        # Save report
        self.cv_selector.save_report(self.run_dir / "cv_selection_report.json")
        self.cv_selector.print_summary()

        # Write pruned config file
        write_pruned_config_file(
            selected_configs,
            self.run_dir / "disease_config_cv_pruned.py",
            header_comment="CV-selected features",
        )

        # Update current config
        self.current_disease_configs = {
            disease: type(self.disease_configs[disease])(
                scalar_features=config["scalar_features"],
                derived_features=config["derived_features"],
            )
            for disease, config in selected_configs.items()
        }

        return selected_configs

    def run_final_training(
        self,
        test_dataset_loader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        """
        Run Stage 2: Final model training and evaluation.

        Args:
            test_dataset_loader: Optional separate DataLoader for independent test set.
                                If None, uses the same dataset's test split.

        Returns:
            Dictionary with training results per disease.
        """
        print(f"\n{'='*60}")
        print("Stage 2: Final Model Training")
        print(f"{'='*60}")

        elastic_params = self.hyperparams["elastic_net"]

        # Ensure stats are computed
        if self.stats_manager is None:
            self.compute_feature_stats("train")

        # Initialize trainer (use middle values from grid as default)
        self.trainer = ElasticNetTrainer(
            C=elastic_params["C_grid"][len(elastic_params["C_grid"]) // 2],
            l1_ratio=elastic_params["l1_ratio_grid"][len(elastic_params["l1_ratio_grid"]) // 2],
            max_iter=elastic_params["max_iter"],
            tol=elastic_params["tol"],
            random_state=elastic_params["random_state"],
        )

        # Get training data (dev set)
        dev_ids = self.data_loader.get_split_ids("dev")
        features_df = self.data_loader.load_features()
        labels_df = self.data_loader.load_labels()

        available_dev_ids = [cid for cid in dev_ids if cid in features_df.index and cid in labels_df.index]
        features_dev = features_df.loc[available_dev_ids]
        labels_dev = labels_df.loc[available_dev_ids]

        # Get test data
        if test_dataset_loader is not None:
            # Cross-dataset evaluation
            print("Using independent test dataset")
            test_features_df = test_dataset_loader.load_features()
            test_labels_df = test_dataset_loader.load_labels()
            test_ids = list(test_features_df.index)
        else:
            # Same dataset test split
            test_ids = self.data_loader.get_split_ids("test")
            test_features_df = features_df
            test_labels_df = labels_df

        available_test_ids = [
            cid for cid in test_ids
            if cid in test_features_df.index and cid in test_labels_df.index
        ]
        features_test = test_features_df.loc[available_test_ids]
        labels_test = test_labels_df.loc[available_test_ids]

        print(f"Training samples: {len(features_dev)}")
        print(f"Test samples: {len(features_test)}")

        # Process each disease
        for disease in self.all_diseases:
            print(f"\nTraining {disease}...")

            config = self.current_disease_configs[disease]
            feature_names = list(config.scalar_features) + list(config.derived_features)

            if not feature_names:
                print(f"  No features for {disease}, skipping")
                continue

            # Build feature matrices
            X_train, train_valid = build_feature_matrix(
                features_dev, feature_names, self.stats_manager
            )

            # Get labels
            if disease not in labels_dev.columns:
                print(f"  {disease} not in labels, skipping")
                continue

            y_train = labels_dev[disease].values

            # Filter invalid samples
            train_mask = train_valid & (y_train != -1)
            X_train = X_train[train_mask]
            y_train = y_train[train_mask]

            # Test data
            X_test = None
            y_test = None
            if disease in labels_test.columns:
                X_test, test_valid = build_feature_matrix(
                    features_test, feature_names, self.stats_manager
                )
                y_test = labels_test[disease].values

            # Train and evaluate
            self.trainer.train_disease(
                disease, feature_names, X_train, y_train, X_test, y_test
            )

        # Save results
        self.trainer.save_weights(self.run_dir / "model_weights.json")
        self.trainer.save_results(self.run_dir / "final_results.json")
        self.trainer.print_summary()

        # Write final config file
        final_configs = {
            disease: {
                "scalar_features": list(self.current_disease_configs[disease].scalar_features),
                "derived_features": list(self.current_disease_configs[disease].derived_features),
            }
            for disease in self.all_diseases
        }
        write_pruned_config_file(
            final_configs,
            self.run_dir / "disease_config_final.py",
            header_comment="Final model features",
        )

        return self.trainer.results

    def run_full_pipeline(
        self,
        test_dataset_loader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        """
        Run the complete pipeline (all stages).

        Args:
            test_dataset_loader: Optional separate DataLoader for independent test set.

        Returns:
            Dictionary with all results.
        """
        print("\n" + "=" * 70)
        print(f"Running Full Pipeline: {self.data_loader.name}")
        print("=" * 70)

        self._save_run_config()

        # Stage 0: Compute feature stats
        self.compute_feature_stats("train")

        # Stage 1: Correlation pruning
        self.run_correlation_pruning()

        # Stage 2: CV feature selection
        self.run_cv_selection()

        # Stage 3: Final training
        results = self.run_final_training(test_dataset_loader)

        print("\n" + "=" * 70)
        print("Pipeline Complete!")
        print(f"Results saved to: {self.run_dir}")
        print("=" * 70)

        return results

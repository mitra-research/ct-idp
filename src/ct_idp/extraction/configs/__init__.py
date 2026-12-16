"""
Configuration files for feature extractors.
"""

import json
from pathlib import Path
from typing import Dict, Any


def load_config(config_name: str) -> Dict[str, Any]:
    """
    Load configuration file.

    Args:
        config_name: Name of config file (e.g., "organ_morphology_default")

    Returns:
        Dictionary with configuration

    Raises:
        FileNotFoundError: If config file doesn't exist
    """
    config_dir = Path(__file__).parent
    config_file = config_dir / f"{config_name}.json"

    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")

    with open(config_file, 'r') as f:
        return json.load(f)


def load_custom_config(config_path: str) -> Dict[str, Any]:
    """
    Load custom configuration file from path.

    Args:
        config_path: Path to custom config JSON file

    Returns:
        Dictionary with configuration

    Raises:
        FileNotFoundError: If config file doesn't exist
    """
    config_file = Path(config_path)

    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")

    with open(config_file, 'r') as f:
        return json.load(f)

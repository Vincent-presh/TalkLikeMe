"""
Shared utilities for the TextLikeMe project.
"""
import os
import yaml
from pathlib import Path


def load_config(config_path: str = "configs/train_config.yaml") -> dict:
    """Loads YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_project_root() -> Path:
    """Returns the project root directory."""
    return Path(__file__).parent.parent


def ensure_dir(path: str) -> None:
    """Ensures a directory exists."""
    Path(path).mkdir(parents=True, exist_ok=True)

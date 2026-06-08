"""Shared configuration loader."""
from pathlib import Path
import yaml
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config() -> dict:
    """Load the YAML config file."""
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def get_path(key: str) -> Path:
    """Resolve a path from config relative to project root."""
    cfg = load_config()
    return PROJECT_ROOT / cfg["paths"][key]


CONFIG = load_config()
logger.info(f"Loaded config from {CONFIG_PATH}")
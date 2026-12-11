"""Configuration loading (all settings live in config/config.yaml)."""
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None) -> dict:
    """Load YAML config; adds '_root' (project root) for path resolution."""
    path = Path(path) if path else PROJECT_ROOT / "config" / "config.yaml"
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    cfg["_root"] = str(PROJECT_ROOT)
    return cfg


def resolve_path(cfg: dict, relative: str) -> Path:
    """Resolve a config-relative path against the project root."""
    return Path(cfg["_root"]) / relative


def feature_columns(cfg: dict) -> list:
    """The 23 explanatory variables, in source order."""
    c = cfg["columns"]
    return [c["limit"], *c["demographic"], *c["pay"], *c["bill"], *c["pay_amt"]]

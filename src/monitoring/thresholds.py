"""Configurable Amber/Red grading."""
from pathlib import Path
import numpy as np
import yaml
from src.config import PROJECT_ROOT

ORDER = {"GREEN": 0, "AMBER": 1, "RED": 2}


def load_monitoring_config(path=None) -> dict:
    p = Path(path) if path else PROJECT_ROOT / "config" / "monitoring.yaml"
    with open(p) as fh:
        return yaml.safe_load(fh)


def grade(value, amber, red) -> str:
    """GREEN < amber <= AMBER < red <= RED (value is already 'worse = larger'). NaN -> NA."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "NA"
    return "RED" if value >= red else ("AMBER" if value >= amber else "GREEN")


def worst(statuses) -> str:
    s = [x for x in statuses if x in ORDER]
    return max(s, key=ORDER.get) if s else "NA"

import numpy as np
import pandas as pd
import pytest
from src.config import load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture
def toy(cfg):
    """Small synthetic frame with the real schema (not real data)."""
    rng = np.random.default_rng(0)
    n = 400
    c = cfg["columns"]
    d = {c["id"]: np.arange(1, n + 1), c["limit"]: rng.integers(10000, 500000, n),
         "SEX": rng.integers(1, 3, n), "EDUCATION": rng.integers(1, 5, n),
         "MARRIAGE": rng.integers(1, 4, n), "AGE": rng.integers(21, 70, n)}
    for col in c["pay"]: d[col] = rng.integers(-1, 4, n)
    for col in c["bill"]: d[col] = rng.integers(-500, 90000, n)
    for col in c["pay_amt"]: d[col] = rng.integers(0, 5000, n)
    d[cfg["data"]["target_raw"]] = (rng.random(n) < 0.22).astype(int)
    return pd.DataFrame(d)

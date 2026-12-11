import numpy as np
import pandas as pd
from src.database import sql_queries as sq


def tiny_frames(n=60, seed=0):
    """Synthetic customers/scores/indicators (not real data) with all three segments and both scored partitions."""
    rng = np.random.default_rng(seed)
    d = {"ID": np.arange(1, n + 1), "LIMIT_BAL": rng.integers(10, 600, n) * 1000.0, "SEX": rng.integers(1, 3, n), "EDUCATION": rng.integers(1, 5, n),
         "MARRIAGE": rng.integers(1, 4, n), "AGE": rng.integers(21, 70, n)}
    for c in sq.PAY: d[c] = rng.integers(-1, 4, n)
    for c in sq.BILL: d[c] = rng.integers(-100, 90000, n).astype(float)
    for c in sq.PAYAMT: d[c] = rng.integers(0, 5000, n).astype(float)
    p = np.sort(rng.random(n))[::-1]; rng.shuffle(p)
    d["default_next_month"] = (rng.random(n) < p).astype(int); d["EDUCATION_GRP"] = d["EDUCATION"]
    d["partition"] = np.where(np.arange(n) % 2 == 0, "reference", "monitoring")
    cust = pd.DataFrame(d)
    seg = np.where(p >= 0.6, "High", np.where(p >= 0.3, "Medium", "Low"))
    sc = pd.DataFrame({"ID": cust.ID, "partition": cust.partition, "model_name": "m", "model_version": "1.0", "predicted_probability": p,
                       "risk_segment": seg, "predicted_class": (p >= 0.3).astype(int)})
    ind = pd.DataFrame({"run_id": ["r1"] * 3 + ["r2"] * 3, "pillar": ["inputs", "predictions", "performance"] * 2, "indicator": ["a", "b", "c"] * 2,
                        "reference": 0.1, "monitoring": 0.2, "change": 0.1, "amber": 0.1, "red": 0.2,
                        "status": ["GREEN", "AMBER", "GREEN", "GREEN", "GREEN", "RED"], "data_origin": "holdout_comparison"})
    return cust, sc, ind, {"low_medium": 0.3, "medium_high": 0.6}


def tiny_db():
    cust, sc, ind, cuts = tiny_frames()
    conn = sq.connect(":memory:"); sq.load_database(conn, cust, sc, ind, {"note": "test"})
    return conn, cust, sc, ind, cuts

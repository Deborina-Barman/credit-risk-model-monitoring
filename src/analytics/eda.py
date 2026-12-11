"""Helpers for exploratory analysis. EDA that informs modelling uses the development partition only."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.config import load_config, resolve_path
from src.preprocessing.preprocessing import wilson_interval


def load_eda_data(cfg=None):
    """Return (development_df, full_df). Development = partition 'development' only."""
    cfg = cfg or load_config()
    proc = resolve_path(cfg, cfg["paths"]["processed_dir"])
    clean = pd.read_csv(proc / "clean_dataset.csv")
    parts = pd.read_csv(proc / "split_assignments.csv")
    full = clean.merge(parts, on=cfg["columns"]["id"], validate="one_to_one")
    dev = full[full["partition"] == "development"].drop(columns="partition").reset_index(drop=True)
    return dev, full.drop(columns="partition")


def segment_rates(df, segment: pd.Series, target: str, min_n: int = 0) -> pd.DataFrame:
    """Default rate per segment with Wilson 95% CI, n, share of customers and share of all defaults."""
    g = df.groupby(segment, observed=True)[target].agg(n="size", defaults="sum").reset_index()
    g.columns = ["segment", "n", "defaults"]
    g["default_rate"] = g.defaults / g.n
    ci = [wilson_interval(k, n) for k, n in zip(g.defaults, g.n)]
    g["ci_low"], g["ci_high"] = [c[0] for c in ci], [c[1] for c in ci]
    g["share_of_customers"] = g.n / g.n.sum()
    g["share_of_defaults"] = g.defaults / g.defaults.sum()
    return g[g.n >= min_n]


def univariate_auc(df, cols, target) -> pd.Series:
    """Rank-based AUC of each single variable vs the target, oriented to be >= 0.5 (descriptive, no fitting)."""
    out = {c: roc_auc_score(df[target], df[c]) for c in cols}
    return pd.Series({c: max(a, 1 - a) for c, a in out.items()}).sort_values(ascending=False)


def add_ratio_features(df, cfg):
    """Descriptive ratios for EDA only (row-level, no fitted statistics)."""
    d = df.copy()
    lim = d[cfg["columns"]["limit"]]
    d["UTIL_SEP"] = d["BILL_AMT1"] / lim
    d["PAY_RATIO_SEP"] = np.where(d["BILL_AMT1"] > 0, d["PAY_AMT1"] / d["BILL_AMT1"].where(d["BILL_AMT1"] > 0), np.nan)
    d["N_MONTHS_DELINQ"] = (d[cfg["columns"]["pay"]] >= 1).sum(axis=1)
    d["MAX_DELAY"] = d[cfg["columns"]["pay"]].max(axis=1)
    return d

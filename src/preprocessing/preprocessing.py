"""Cleaning (non-destructive) and category-grouping sensitivity analysis.

Cleaning never drops rows and never overwrites original columns: recoded versions are
added as new *_GRP columns plus *_UNDOC flags, and every decision is logged.
"""
import numpy as np
import pandas as pd
from scipy import stats


def apply_grouping(series: pd.Series, mapping: dict) -> pd.Series:
    """Map codes via `mapping`; codes not in the mapping are unchanged."""
    return series.map(lambda v: mapping.get(v, v)).astype(series.dtype)


def clean_dataset(df: pd.DataFrame, cfg: dict):
    """Return (clean_df, decision_log). Rows are never removed; originals are preserved."""
    d, log = df.copy(), []
    raw_t, t = cfg["data"]["target_raw"], cfg["data"]["target"]
    d = d.rename(columns={raw_t: t})
    log.append({"action": "rename_target", "column": raw_t, "new_name": t, "rows_affected": 0,
                "reason": "Shorter identifier; values unchanged."})
    for col in ("EDUCATION", "MARRIAGE"):
        documented = cfg["categories"]["documented"][col]
        choice = cfg["categories"]["selected"][col]
        mapping = cfg["categories"]["groupings"][col][choice]
        d[f"{col}_UNDOC"] = (~d[col].isin(documented)).astype(int)
        d[f"{col}_GRP"] = apply_grouping(d[col], mapping)
        log.append({"action": "add_grouped_column", "column": f"{col}_GRP", "original_preserved": col,
                    "grouping": choice, "mapping": {int(k): int(v) for k, v in mapping.items()},
                    "rows_affected": int(d[f"{col}_UNDOC"].sum()),
                    "reason": "Undocumented codes grouped in a NEW column; chosen after comparison on the "
                              "development partition only (see category_sensitivity)."})
    log.append({"action": "no_change", "columns": "PAY_*, BILL_AMT*, PAY_AMT*, LIMIT_BAL, AGE", "rows_affected": 0,
                "reason": "Undocumented PAY codes (-2, 0), negative bills, over-limit bills and large amounts "
                          "are plausible and are kept unchanged; scaling/capping is deferred to the modelling "
                          "pipeline (fitted on development data only)."})
    log.append({"action": "no_rows_removed", "rows_affected": 0,
                "reason": "Feature-identical records (56 extra rows, 108 involved) are kept; exposure documented in the duplicate investigation."})
    return d, log


def wilson_interval(k, n, z=1.96):
    """Wilson score interval for a proportion."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return (c - h, c + h)


def code_level_table(df, col, target):
    """Per-code count, defaults, default rate and Wilson 95% CI."""
    rows = []
    for code, g in df.groupby(col):
        k, n = int(g[target].sum()), len(g)
        lo, hi = wilson_interval(k, n)
        rows.append({"column": col, "code": int(code), "n": n, "defaults": k,
                     "default_rate": k / n, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def pooled_vs_reference_test(df, col, target, codes, reference_code):
    """Fisher exact test: pooled undocumented codes vs a documented reference code."""
    a, b = df[df[col].isin(codes)][target], df[df[col] == reference_code][target]
    table = [[int(a.sum()), int(len(a) - a.sum())], [int(b.sum()), int(len(b) - b.sum())]]
    odds, p = stats.fisher_exact(table)
    return {"column": col, "pooled_codes": list(codes), "reference_code": reference_code,
            "pooled_n": len(a), "pooled_rate": float(a.mean()), "reference_n": len(b),
            "reference_rate": float(b.mean()), "fisher_p": float(p)}


def _mutual_info_bits(g, y):
    ct = pd.crosstab(g, y).values.astype(float)
    p = ct / ct.sum()
    px, py = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log2(p[nz] / (px @ py)[nz])).sum())


def grouping_sensitivity(df, col, target, groupings: dict) -> pd.DataFrame:
    """Compare alternative groupings on levels, smallest level, information about the target and loss vs raw."""
    rows, raw_mi = [], None
    for name, mapping in groupings.items():
        g = apply_grouping(df[col], mapping)
        mi = _mutual_info_bits(g, df[target])
        raw_mi = mi if name == "raw" else raw_mi
        lv = df.groupby(g)[target].agg(["size", "mean"])
        rows.append({"column": col, "grouping": name, "n_levels": len(lv), "min_level_n": int(lv["size"].min()),
                     "mutual_info_bits": mi,
                     "chi2_p": float(stats.chi2_contingency(pd.crosstab(g, df[target]))[1]),
                     "level_default_rates": {int(k): round(float(v), 4) for k, v in lv["mean"].items()}})
    out = pd.DataFrame(rows)
    out["info_loss_vs_raw_pct"] = 100 * (1 - out["mutual_info_bits"] / raw_mi) if raw_mi else np.nan
    return out


# ---------------------------------------------------------------------------------------------
# Model preprocessing (Stage 5). Everything that learns from data lives inside sklearn pipelines.
# ---------------------------------------------------------------------------------------------
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from src.features.feature_engineering import (PAY_COLS, BILL_COLS, PAY_AMT_COLS, ENGINEERED,
                                              signed_log1p, clip_upper3)


def model_input_columns(drop_pay0=False, engineered=True, include_sex_marriage=False, family="lr"):
    """Names of built columns the model actually uses (SEX/MARRIAGE only when explicitly requested)."""
    pay = [c for c in PAY_COLS if not (drop_pay0 and c == "PAY_0")]
    cols = ["LIMIT_BAL", "AGE_BAND" if family == "lr" else "AGE", "EDUCATION_CAT", *pay, *BILL_COLS, *PAY_AMT_COLS]
    if engineered:
        cols += ENGINEERED
    if include_sex_marriage:
        cols += ["SEX_CAT", "MARRIAGE_CAT"]
    return cols


def build_preprocessor(family="lr", pay_encoding="ordinal", drop_pay0=False, engineered=True,
                       include_sex_marriage=False):
    """ColumnTransformer for the built columns. LR: log+scale numerics, one-hot categoricals.
    XGB: numerics imputed only (trees are scale-invariant). Median imputers are fitted on training data."""
    lr = family == "lr"
    pay = [c for c in PAY_COLS if not (drop_pay0 and c == "PAY_0")]
    imp = lambda: SimpleImputer(strategy="median")
    num = lambda: Pipeline([("imp", imp()), ("sc", StandardScaler())]) if lr else Pipeline([("imp", imp())])
    amounts = ["LIMIT_BAL", *BILL_COLS, *PAY_AMT_COLS]
    t = [("amt", Pipeline([("log", FunctionTransformer(signed_log1p)), *num().steps]) if lr else num(), amounts)]
    if lr and pay_encoding == "categorical":
        t.append(("pay", Pipeline([("clip", FunctionTransformer(clip_upper3)), ("imp", SimpleImputer(strategy="most_frequent")),
                                   ("ohe", OneHotEncoder(handle_unknown="ignore"))]), pay))
    else:
        t.append(("pay", num(), pay))
    eng_num = [c for c in ENGINEERED if c != "OVER_LIMIT"] if engineered else []
    if eng_num:
        t.append(("eng", num(), eng_num))
    if engineered:
        t.append(("flag", Pipeline([("imp", SimpleImputer(strategy="most_frequent"))]), ["OVER_LIMIT"]))
    cats = ["EDUCATION_CAT"] + (["AGE_BAND"] if lr else []) + (["SEX_CAT", "MARRIAGE_CAT"] if include_sex_marriage else [])
    t.append(("cat", OneHotEncoder(handle_unknown="ignore"), cats))
    if not lr:
        t.append(("age", num(), ["AGE"]))
    return ColumnTransformer(t, sparse_threshold=0.0)

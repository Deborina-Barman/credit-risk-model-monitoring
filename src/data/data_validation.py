"""Reusable validation functions. Each returns a dict: {check, status, details, ...}.

Statuses: PASS, WARN (needs a documented decision), FAIL (blocking), INFO (descriptive only).
Nothing here modifies or removes data.
"""
import numpy as np
import pandas as pd

PASS, WARN, FAIL, INFO = "PASS", "WARN", "FAIL", "INFO"


def _res(check, status, details, **extra):
    return {"check": check, "status": status, "details": details, **extra}


def validate_schema(df, expected_columns, expected_rows=None):
    """Columns present/unexpected, row count, all-numeric dtypes."""
    missing = [c for c in expected_columns if c not in df.columns]
    extra = [c for c in df.columns if c not in expected_columns]
    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    rows_ok = expected_rows is None or len(df) == expected_rows
    ok = not (missing or extra or non_numeric) and rows_ok
    return _res("schema", PASS if ok else FAIL,
                f"{len(df)} rows x {df.shape[1]} cols; missing={missing}, unexpected={extra}, non-numeric={non_numeric}",
                n_rows=len(df), n_cols=df.shape[1])


def validate_missing_values(df):
    """Missing-value counts per column."""
    m = df.isna().sum()
    m = m[m > 0]
    return _res("missing_values", PASS if m.empty else WARN,
                f"{int(m.sum())} missing cells", missing_by_column=m.to_dict())


def feature_duplicate_mask(df, feature_cols, keep=False):
    """Boolean mask of rows whose feature vector is repeated (ID and target ignored)."""
    return df.duplicated(subset=feature_cols, keep=keep)


def validate_duplicates(df, id_col, feature_cols):
    """Duplicate IDs, fully duplicated rows, and feature-identical rows."""
    n_id = int(df[id_col].duplicated().sum())
    n_full = int(df.duplicated().sum())
    n_extra = int(feature_duplicate_mask(df, feature_cols, keep="first").sum())
    n_involved = int(feature_duplicate_mask(df, feature_cols).sum())
    status = FAIL if (n_id or n_full) else (WARN if n_extra else PASS)
    return _res("duplicates", status,
                f"dup IDs={n_id}, fully duplicated rows={n_full}, feature-identical extra rows={n_extra} "
                f"({n_involved} rows involved)",
                duplicate_ids=n_id, full_row_duplicates=n_full,
                feature_identical_extra_rows=n_extra, feature_identical_rows_involved=n_involved)


def validate_target(df, target, allowed=(0, 1)):
    """Target is binary, non-null; reports class balance."""
    vals = set(df[target].dropna().unique())
    counts = df[target].value_counts().to_dict()
    ok = vals <= set(allowed) and df[target].notna().all()
    n1 = counts.get(1, 0)
    return _res("target", PASS if ok else FAIL, f"values={sorted(int(v) for v in vals)}, default rate={n1 / len(df):.4f}",
                counts=counts, default_rate=n1 / len(df),
                imbalance_ratio=(counts.get(0, 0) / n1) if n1 else None)


def validate_numeric_ranges(df, rules):
    """rules: {col: (min, max)}, None = unbounded. Counts rows violating each rule."""
    out = {}
    for col, (lo, hi) in rules.items():
        bad = pd.Series(False, index=df.index)
        if lo is not None:
            bad |= df[col] < lo
        if hi is not None:
            bad |= df[col] > hi
        out[col] = {"min": lo, "max": hi, "observed_min": float(df[col].min()),
                    "observed_max": float(df[col].max()), "violations": int(bad.sum())}
    total = sum(v["violations"] for v in out.values())
    return _res("numeric_ranges", PASS if total == 0 else WARN, f"{total} rule violations", by_column=out)


def validate_categorical_values(df, documented, assumed=None):
    """documented: {col: [codes]}; assumed: {col: [codes]} undocumented but conventionally interpreted.

    Observed codes outside the documented list are reported with counts.
    """
    assumed = assumed or {}
    out, n_undoc_cols = {}, 0
    for col, codes in documented.items():
        vc = df[col].value_counts().sort_index()
        undoc = {int(k): int(v) for k, v in vc.items() if k not in codes}
        out[col] = {"documented_codes": codes, "undocumented_observed": undoc,
                    "assumed_interpretation_codes": [c for c in assumed.get(col, []) if c in undoc],
                    "documented_codes_absent": [c for c in codes if c not in vc.index]}
        n_undoc_cols += bool(undoc)
    return _res("categorical_values", WARN if n_undoc_cols else PASS,
                f"{n_undoc_cols} variable groups contain undocumented codes", by_column=out)


def summarize_outliers(df, cols, k=3.0):
    """Tukey-fence outlier counts (k x IQR). Descriptive only - nothing is removed or capped."""
    out = {}
    for c in cols:
        q1, q3 = df[c].quantile([0.25, 0.75])
        lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
        out[c] = {"lower_fence": float(lo), "upper_fence": float(hi), "n_below": int((df[c] < lo).sum()),
                  "n_above": int((df[c] > hi).sum()), "p99_9": float(df[c].quantile(0.999)),
                  "max": float(df[c].max())}
    return _res("outliers", INFO, f"Tukey fences at {k}x IQR; descriptive only", by_column=out)


def validate_domain_consistency(df, limit_col, bill_cols):
    """Negative bills and bills above the credit limit (valid but notable; kept as-is)."""
    neg = {c: int((df[c] < 0).sum()) for c in bill_cols}
    over = {c: int((df[c] > df[limit_col]).sum()) for c in bill_cols}
    return _res("domain_consistency", INFO, "negative bills and bills above limit are kept",
                negative_bills=neg, bills_above_limit=over)


def build_range_rules(cfg):
    """Numeric range rules derived from config column groups."""
    c = cfg["columns"]
    rules = {c["limit"]: (1, None), "AGE": tuple(cfg["validation"]["age_range"])}
    rules.update({col: (0, None) for col in c["pay_amt"]})
    return rules


def run_all_validations(df, cfg):
    """Run every check on the raw dataframe; returns {check_name: result}."""
    c = cfg["columns"]
    feats = [c["limit"], *c["demographic"], *c["pay"], *c["bill"], *c["pay_amt"]]
    expected = [c["id"], *feats, cfg["data"]["target_raw"]]
    cats = cfg["categories"]
    documented = {k: cats["documented"][k] for k in ("SEX", "EDUCATION", "MARRIAGE")}
    documented.update({col: cats["documented"]["PAY"] for col in c["pay"]})
    assumed = {col: cats["assumed_pay_codes"] for col in c["pay"]}
    res = [validate_schema(df, expected, cfg["data"]["expected_rows"]),
           validate_missing_values(df),
           validate_duplicates(df, c["id"], feats),
           validate_target(df, cfg["data"]["target_raw"]),
           validate_numeric_ranges(df, build_range_rules(cfg)),
           validate_categorical_values(df, documented, assumed),
           summarize_outliers(df, [c["limit"], *c["bill"], *c["pay_amt"]],
                              cfg["validation"]["outlier_iqr_multiplier"]),
           validate_domain_consistency(df, c["limit"], c["bill"])]
    return {r["check"]: r for r in res}


def find_feature_duplicate_groups(df, feature_cols, id_col, target_col):
    """Rows sharing an identical feature vector, with a dup_group id."""
    g = df.loc[feature_duplicate_mask(df, feature_cols), [id_col, *feature_cols, target_col]].copy()
    g["dup_group"] = g.groupby(feature_cols).ngroup()
    return g


def assess_cross_partition_duplicates(groups, partitions, id_col, target_col):
    """How feature-identical rows fall across partitions, and how many evaluation rows have a twin in A."""
    g = groups.merge(partitions, on=id_col)
    per = g.groupby("dup_group").agg(n=(id_col, "size"), n_part=("partition", "nunique"),
                                     n_labels=(target_col, "nunique"))
    dev_labels = g[g.partition == "development"].groupby("dup_group")[target_col].agg(set).to_dict()
    sizes = partitions["partition"].value_counts().to_dict()
    ev = {}
    for p in ("reference", "monitoring"):
        rows = g[g.partition == p]
        twin = rows[rows["dup_group"].isin(dev_labels)]
        same = twin.apply(lambda r: r[target_col] in dev_labels[r["dup_group"]], axis=1).sum() if len(twin) else 0
        ev[p] = {"rows": int(sizes[p]), "rows_with_twin_in_development": int(len(twin)),
                 "of_which_same_label": int(same),
                 "share_of_partition": len(twin) / sizes[p]}
    return {"n_groups": int(len(per)), "rows_in_groups": int(len(g)),
            "groups_spanning_partitions": int((per.n_part > 1).sum()),
            "groups_with_conflicting_labels": int((per.n_labels > 1).sum()),
            "group_size_distribution": per.n.value_counts().sort_index().to_dict(),
            "evaluation_exposure": ev}

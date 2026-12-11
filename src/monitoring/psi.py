"""Population Stability Index with frozen reference bins.

PSI = sum_i (a_i - e_i) * ln(a_i / e_i), e = reference share, a = monitoring share.
Bins/categories are learned from the reference (B) ONLY and stored; monitoring data never alters them.
Zero-frequency bins: shares are floored at epsilon and renormalised, so PSI stays finite.
"""
import numpy as np
import pandas as pd

MISSING, OTHER, UNSEEN = "__MISSING__", "__OTHER__", "__UNSEEN__"


def _key(v):
    f = float(v)
    return str(int(f)) if f.is_integer() else repr(f)


def _assign(s, spec):
    """Label every value with its frozen bin (numeric) or category (discrete/categorical)."""
    s = pd.Series(s).reset_index(drop=True)
    out, ok = np.full(len(s), MISSING, dtype=object), s.notna().values
    if spec["kind"] == "numeric":
        idx = np.searchsorted(np.asarray(spec["edges"]), s[ok].astype(float).values, side="left")
        out[ok] = [f"bin_{i:02d}" for i in idx]          # outer bins are open-ended (-inf, +inf)
    else:
        keys = s[ok].map(_key)
        out[ok] = np.where(keys.isin(spec["levels"]), keys, np.where(keys.isin(spec["pooled"]), OTHER, UNSEEN))
    return out


def _props(labels, order):
    vc = pd.Series(labels).value_counts()
    return [float(vc.get(l, 0) / len(labels)) for l in order]


def build_spec(s, categorical=False, n_bins=10, max_discrete=15, min_share=0.01):
    """Freeze bins/categories and reference proportions from one reference series."""
    s = pd.Series(s).reset_index(drop=True)
    n, x = len(s), s.dropna().astype(float)
    spec = {"n_ref": int(n), "ref_missing_rate": float(s.isna().mean()), "ref_min": float(x.min()), "ref_max": float(x.max()),
            "ref_mean": float(x.mean()), "ref_median": float(x.median()), "ref_std": float(x.std(ddof=1))}
    if categorical or x.nunique() <= max_discrete:
        counts = x.map(_key).value_counts()
        levels = sorted([k for k, c in counts.items() if c / n >= min_share], key=float)
        pooled = sorted([k for k, c in counts.items() if c / n < min_share], key=float)
        spec.update(kind="categorical" if categorical else "discrete", levels=levels, pooled=pooled,
                    labels=[*levels, OTHER, UNSEEN, MISSING])
    else:
        edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1]))   # ties merged
        spec.update(kind="numeric", edges=[float(e) for e in edges],
                    labels=[f"bin_{i:02d}" for i in range(len(edges) + 1)] + [MISSING])
    spec["ref_props"] = _props(_assign(s, spec), spec["labels"])
    return spec


def build_baseline(df, columns, categorical=(), **params):
    """Specs for several columns (does not modify df)."""
    return {c: build_spec(df[c], c in categorical, **params) for c in columns}


def psi_value(expected, actual, eps=1e-4):
    """PSI and per-bin contributions from two proportion vectors (zero bins floored at eps, renormalised)."""
    e, a = np.maximum(np.asarray(expected, float), eps), np.maximum(np.asarray(actual, float), eps)
    e, a = e / e.sum(), a / a.sum()
    contrib = (a - e) * np.log(a / e)
    return float(contrib.sum()), contrib


def feature_psi(s, spec, eps=1e-4):
    """(PSI, bin table) of a monitoring series against a frozen reference spec."""
    a = _props(_assign(s, spec), spec["labels"])
    total, contrib = psi_value(spec["ref_props"], a, eps)
    return total, pd.DataFrame({"bin": spec["labels"], "ref_prop": spec["ref_props"], "mon_prop": a, "contribution": contrib})


def expected_null_psi(n_bins, n_ref, n_mon):
    """Approximate PSI from sampling noise alone: (k-1)(1/n_ref + 1/n_mon)."""
    return (n_bins - 1) * (1 / n_ref + 1 / n_mon)

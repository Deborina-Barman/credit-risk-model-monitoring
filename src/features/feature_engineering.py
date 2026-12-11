"""Stateless, row-level feature construction. Nothing is learned from data here (no leakage possible)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
AGE_BINS = [0, 25, 30, 35, 40, 50, 60, 200]                 # bands motivated by the development-set EDA (U-shape)
AGE_LABELS = ["<=25", "26-30", "31-35", "36-40", "41-50", "51-60", "60+"]
ENGINEERED = ["N_MONTHS_DELINQ", "MAX_DELAY", "UTIL_SEP", "OVER_LIMIT", "PAY_RATIO_SEP"]


def signed_log1p(x):
    """sign(x) * log1p(|x|): compresses heavy-tailed amounts while keeping negative bills."""
    return np.sign(x) * np.log1p(np.abs(x))


def clip_upper3(x):
    """Pool repayment delays of 3+ months (sparse above 3 in the data)."""
    return np.minimum(x, 3)


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Adds model-ready columns. Original columns are carried through; selection happens downstream."""

    def __init__(self, education_mapping=None, engineered=True, drop_pay0=False):
        self.education_mapping = education_mapping
        self.engineered = engineered
        self.drop_pay0 = drop_pay0

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        d = X.copy()
        m = self.education_mapping or {}
        d["EDUCATION_CAT"] = d["EDUCATION"].map(lambda v: m.get(v, v)).astype(int).astype(str)
        d["AGE_BAND"] = pd.cut(d["AGE"], AGE_BINS, labels=AGE_LABELS).astype(str)
        d["SEX_CAT"], d["MARRIAGE_CAT"] = d["SEX"].astype(str), d["MARRIAGE"].astype(str)
        if self.engineered:
            pay = [c for c in PAY_COLS if not (self.drop_pay0 and c == "PAY_0")]
            d["N_MONTHS_DELINQ"] = (d[pay] >= 1).sum(axis=1)
            d["MAX_DELAY"] = d[pay].max(axis=1)
            d["UTIL_SEP"] = (d["BILL_AMT1"] / d["LIMIT_BAL"]).clip(-1, 3)
            d["OVER_LIMIT"] = (d["BILL_AMT1"] > d["LIMIT_BAL"]).astype(int)
            pos = d["BILL_AMT1"] > 0           # nothing owed -> ratio defined as 1 (fully covered)
            d["PAY_RATIO_SEP"] = np.where(pos, d["PAY_AMT1"] / d["BILL_AMT1"].where(pos), 1.0).clip(0, 1)
        return d

"""Pipeline construction and leakage-safe cross-validation (development partition only)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from src.features.feature_engineering import FeatureBuilder
from src.preprocessing.preprocessing import build_preprocessor

XGB_BASE = dict(n_estimators=300, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                reg_lambda=1.0, tree_method="hist", eval_metric="logloss", n_jobs=1)


def make_spec(family, weighting, pay_encoding="ordinal", C=1.0, max_depth=3, name=None, **opts):
    """Experiment specification (plain dict so it can be logged to JSON)."""
    s = dict(family=family, weighting=weighting, pay_encoding=pay_encoding, C=C, max_depth=max_depth,
             drop_pay0=False, engineered=True, include_sex_marriage=False, education_grouping="merge_to_others",
             drop_dup_extras_in_train=False)
    s.update(opts)
    w = "unw" if weighting == "none" else "bal"
    s["name"] = name or (f"lr_{pay_encoding[:3]}_{w}_C{C}" if family == "lr" else f"xgb_{w}_d{max_depth}")
    return s


def make_pipeline(spec, cfg, seed=42):
    """FeatureBuilder -> preprocessing -> model, all inside one sklearn Pipeline."""
    mapping = cfg["categories"]["groupings"]["EDUCATION"][spec["education_grouping"]]
    fb = FeatureBuilder(mapping, spec["engineered"], spec["drop_pay0"])
    prep = build_preprocessor(spec["family"], spec["pay_encoding"], spec["drop_pay0"], spec["engineered"],
                              spec["include_sex_marriage"])
    if spec["family"] == "lr":
        model = LogisticRegression(C=spec["C"], max_iter=3000, random_state=seed,
                                   class_weight="balanced" if spec["weighting"] == "balanced" else None)
    else:
        model = XGBClassifier(max_depth=spec["max_depth"], random_state=seed, **XGB_BASE)
    return Pipeline([("features", fb), ("prep", prep), ("model", model)])


def fit_pipeline(spec, cfg, X, y, seed=42):
    """Fit one pipeline; XGBoost class weighting uses n_neg/n_pos of the *training* rows passed in."""
    pipe = make_pipeline(spec, cfg, seed)
    if spec["family"] == "xgb" and spec["weighting"] == "balanced":
        pipe.set_params(model__scale_pos_weight=float((y == 0).sum() / (y == 1).sum()))
    return pipe.fit(X, y)


def make_folds(y, groups, n_splits=5, seed=42):
    """Stratified, group-aware folds: feature-identical records never straddle train/validation."""
    sgk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(sgk.split(np.zeros(len(y)), y, groups))


def run_cv(spec, cfg, X, y, folds, dup_extra=None, seed=42):
    """Return out-of-fold probabilities and fold ids. Preprocessing is refitted inside every fold."""
    oof, fid = np.full(len(y), np.nan), np.full(len(y), -1)
    for k, (tr, va) in enumerate(folds):
        if spec["drop_dup_extras_in_train"] and dup_extra is not None:
            tr = tr[~dup_extra[tr]]
        pipe = fit_pipeline(spec, cfg, X.iloc[tr], y[tr], seed)
        oof[va], fid[va] = pipe.predict_proba(X.iloc[va])[:, 1], k
    return oof, fid

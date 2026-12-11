import numpy as np
import pandas as pd
import pytest
from src.config import feature_columns
from src.features.feature_engineering import FeatureBuilder
from src.models.evaluate import (best_f1_threshold, calibration_summary, ks_statistic, rank_metrics,
                                 threshold_metrics)
from src.models.train import fit_pipeline, make_folds, make_spec, run_cv
from src.preprocessing.preprocessing import model_input_columns


@pytest.fixture
def xy(toy, cfg):
    X = toy[feature_columns(cfg)].copy()
    y = toy[cfg["data"]["target_raw"]].values
    X["PAY_0"] = np.where(y == 1, np.maximum(X["PAY_0"], 2), X["PAY_0"])      # give the toy data some signal
    return X, y


def test_ks_and_rank_metrics():
    y = np.array([0, 0, 1, 1])
    assert ks_statistic(y, np.array([.1, .2, .8, .9])) == 1.0
    m = rank_metrics(y, np.array([.1, .2, .8, .9]))
    assert m["roc_auc"] == 1.0 and m["gini"] == 1.0 and m["pr_auc"] == 1.0 and m["brier"] < 0.05


def test_threshold_metrics_known_counts():
    y, p = np.array([1, 1, 0, 0, 0]), np.array([.9, .4, .6, .2, .1])
    m = threshold_metrics(y, p, 0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 2, 1)
    assert m["precision"] == .5 and m["recall"] == .5 and abs(m["specificity"] - 2 / 3) < 1e-9
    assert abs(best_f1_threshold(y, p) - 0.4) < 1e-9


def test_calibration_summary_perfect_vs_inflated():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.6, 20000)
    y = (rng.random(20000) < p).astype(int)
    good, bad = calibration_summary(y, p), calibration_summary(y, np.clip(p * 1.8, 0, 1))
    assert abs(good["cal_slope"] - 1) < 0.1 and good["ece"] < 0.02 and bad["ece"] > good["ece"]


def test_feature_builder(xy):
    X, _ = xy
    X = X.copy(); X.loc[X.index[0], ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]] = [3, 0, -1, 1, -2, 0]
    full = FeatureBuilder({0: 4}).transform(X).iloc[0]
    no0 = FeatureBuilder({0: 4}, drop_pay0=True).transform(X).iloc[0]
    assert full.N_MONTHS_DELINQ == 2 and full.MAX_DELAY == 3
    assert no0.N_MONTHS_DELINQ == 1 and no0.MAX_DELAY == 1          # PAY_0 removed from derived features too
    before = X.copy(); FeatureBuilder().transform(X); assert before.equals(X)


def test_sex_marriage_excluded_by_default():
    assert not {"SEX_CAT", "MARRIAGE_CAT", "SEX", "MARRIAGE"} & set(model_input_columns())
    assert {"SEX_CAT", "MARRIAGE_CAT"} <= set(model_input_columns(include_sex_marriage=True))
    assert "PAY_0" not in model_input_columns(drop_pay0=True)


@pytest.mark.parametrize("spec_args", [("lr", "none", "ordinal"), ("lr", "balanced", "categorical"),
                                       ("xgb", "none", "ordinal"), ("xgb", "balanced", "ordinal")])
def test_pipelines_predict_probabilities(xy, cfg, spec_args):
    X, y = xy
    pipe = fit_pipeline(make_spec(*spec_args, max_depth=2), cfg, X.iloc[:300], y[:300])
    p = pipe.predict_proba(X.iloc[300:])[:, 1]
    assert p.shape == (100,) and ((p >= 0) & (p <= 1)).all()
    X2 = X.iloc[300:].copy(); X2["EDUCATION"] = 9                     # unseen category must not crash
    assert np.isfinite(pipe.predict_proba(X2)[:, 1]).all()


def test_preprocessing_fitted_on_training_only(xy, cfg):
    X, y = xy
    pipe = fit_pipeline(make_spec("lr", "none"), cfg, X.iloc[:200], y[:200])
    med = pipe.named_steps["prep"].named_transformers_["pay"].named_steps["imp"].statistics_
    assert np.allclose(med, X.iloc[:200][["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]].median().values)


def test_folds_are_group_safe_and_cv_runs(xy, cfg):
    X, y = xy
    groups = np.arange(len(y)) // 2                                    # pairs of 'twins'
    folds = make_folds(y, groups, 4, 42)
    for tr, va in folds:
        assert not set(groups[tr]) & set(groups[va])
    oof, fid = run_cv(make_spec("lr", "none"), cfg, X, y, folds)
    assert np.isfinite(oof).all() and (fid >= 0).all()
    assert rank_metrics(y, oof)["roc_auc"] > 0.55

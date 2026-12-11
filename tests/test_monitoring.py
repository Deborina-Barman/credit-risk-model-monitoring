import json
import numpy as np
import pandas as pd
import pytest
from src.config import resolve_path
from src.monitoring import psi as P
from src.monitoring.data_drift import feature_drift_table, prediction_drift
from src.monitoring.monitoring_report import overall_status, pillar_status
from src.monitoring.performance_drift import compare_performance
from src.monitoring.thresholds import grade, load_monitoring_config, worst

M = load_monitoring_config()


def test_psi_identical_is_zero_and_hand_calculation():
    assert P.psi_value([.5, .5], [.5, .5])[0] == 0
    expected = 0.2 * np.log(1.4) + (-0.2) * np.log(0.6)
    assert abs(P.psi_value([.5, .5], [.7, .3])[0] - expected) < 1e-12


def test_zero_frequency_is_finite_and_large():
    v, c = P.psi_value([.9, .1], [1.0, 0.0])
    assert np.isfinite(v) and v > 0.25 and (c > 0).all()
    assert P.psi_value([.5, .5, 0.0], [.5, .5, 0.0])[0] < 1e-12          # both-zero bin contributes nothing


def test_numeric_spec_bins_ties_open_ends_missing():
    rng = np.random.default_rng(0)
    x = np.r_[np.zeros(400), rng.normal(100, 20, 600)]
    spec = P.build_spec(x, n_bins=10)
    assert spec["kind"] == "numeric" and abs(sum(spec["ref_props"]) - 1) < 1e-12
    assert len(spec["edges"]) == len(set(spec["edges"]))                  # tied edges merged
    lab = P._assign(pd.Series([-1e9, 1e9, np.nan]), spec)
    assert lab[0] == "bin_00" and lab[1] == f"bin_{len(spec['edges']):02d}" and lab[2] == P.MISSING


def test_categorical_pooling_unseen_and_key_equality():
    s = pd.Series([1] * 500 + [2] * 480 + [5] * 5 + [0] * 5 + [3] * 10)
    spec = P.build_spec(s, categorical=True, min_share=0.01)
    assert spec["levels"] == ["1", "2"] and set(spec["pooled"]) == {"0", "3", "5"} or "3" in spec["levels"]
    lab = P._assign(pd.Series([1.0, 2, 5, 9, np.nan]), spec)
    assert lab[0] == "1" and lab[2] in (P.OTHER, "5") and lab[3] == P.UNSEEN and lab[4] == P.MISSING


def test_psi_detects_shift_but_not_random_split():
    rng = np.random.default_rng(1)
    ref, same, shifted = rng.normal(0, 1, 6000), rng.normal(0, 1, 6000), rng.normal(1, 1, 6000)
    spec = P.build_spec(ref)
    assert P.feature_psi(pd.Series(same), spec)[0] < 0.02
    assert P.feature_psi(pd.Series(shifted), spec)[0] > 0.25
    assert abs(P.expected_null_psi(10, 6000, 6000) - 0.003) < 1e-9


def test_build_baseline_does_not_mutate():
    df = pd.DataFrame({"a": np.random.default_rng(0).normal(size=200), "b": np.tile([1, 2], 100)})
    before = df.copy(); P.build_baseline(df, ["a", "b"], categorical=["b"])
    assert before.equals(df)


def test_grade_boundaries_and_worst():
    assert [grade(v, .1, .25) for v in (0.0999, 0.1, 0.2499, 0.25)] == ["GREEN", "AMBER", "AMBER", "RED"]
    assert grade(float("nan"), .1, .25) == "NA" and worst(["GREEN", "RED", "AMBER", "NA"]) == "RED" and worst(["NA"]) == "NA"


def test_threshold_config_is_ordered_and_labelled():
    assert M["psi"]["amber"] < M["psi"]["red"] and M["data_origin"] == "holdout_comparison" and "RANDOM HOLDOUT" in M["labelling"]
    for sec in ("data_quality", "prediction", "performance"):
        for k, v in M[sec].items():
            assert v["amber"] < v["red"], k


def _baseline(df, used):
    feats = {c: {**P.build_spec(df[c], c == "cat"), "used_in_model": True} for c in df.columns}
    return {"features": feats}


def test_feature_drift_flags_missing_unseen_out_of_range_and_shift():
    rng = np.random.default_rng(2)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 5000), "cat": rng.integers(1, 4, 5000)})
    base = _baseline(ref, True)
    mon = pd.DataFrame({"x": rng.normal(0, 1, 5000), "cat": rng.integers(1, 4, 5000)})
    t, _ = feature_drift_table(mon, base, M)
    assert (t.feature_status == "GREEN").all()
    bad = mon.copy(); bad.loc[:600, "x"] = np.nan; bad.loc[700:800, "cat"] = 9; bad.loc[900:1000, "x"] = 50
    t2, bins = feature_drift_table(bad, base, M); r = t2.set_index("feature")
    assert r.loc["x", "missing_status"] == "AMBER" or r.loc["x", "missing_status"] == "RED"
    assert r.loc["x", "out_of_range_status"] in ("AMBER", "RED") and r.loc["cat", "unseen_status"] == "RED"
    assert {"feature", "bin", "contribution"} <= set(bins.columns)


def _seg_baseline(p_ref):
    cut = {"low_medium": 0.15, "medium_high": 0.33}
    from src.models.scorecard import assign_segments
    lab = assign_segments(p_ref, cut)
    return {"score": P.build_spec(p_ref), "cutoffs": cut, "score_mean_ref": float(np.mean(p_ref)),
            "segments": {"labels": ["Low", "Medium", "High"], "ref_props": [float((lab == s).mean()) for s in ("Low", "Medium", "High")]}}


def test_prediction_drift_stable_vs_shifted():
    rng = np.random.default_rng(3)
    ref = rng.beta(2, 6, 6000); base = _seg_baseline(ref)
    stable = prediction_drift(rng.beta(2, 6, 6000), base, M)
    assert all(v[1] == "GREEN" for v in stable["indicators"].values())
    shifted = prediction_drift(np.clip(rng.beta(2, 6, 6000) * 1.6, 0, 1), base, M)
    assert shifted["indicators"]["mean_pd_relative_change"][1] == "RED" and shifted["indicators"]["score_psi"][1] == "RED"
    assert abs(shifted["segments"].mon_share.sum() - 1) < 1e-9


def test_performance_comparison_identical_and_degraded():
    rng = np.random.default_rng(4)
    p = rng.beta(2, 6, 6000); y = (rng.random(6000) < p).astype(int)
    tab, a, b = compare_performance(y, p, y, p, 0.3, M)
    assert (tab.status == "GREEN").all() and (tab.worsening_measure.abs() < 1e-12).all()
    noisy = np.clip(p + rng.normal(0, 0.3, 6000), 0, 1)
    t2, _, _ = compare_performance(y, p, y, noisy, 0.3, M)
    assert t2.set_index("indicator").loc["roc_auc", "status"] == "RED"
    y2 = (rng.random(6000) < 0.3).astype(int)
    assert compare_performance(y, p, y2, p, 0.3, M)[0].set_index("indicator").loc["default_rate", "status"] == "RED"


def test_rollup_worst_of_pillars():
    ind = pd.DataFrame({"pillar": ["inputs", "predictions", "performance", "performance"], "status": ["GREEN", "AMBER", "GREEN", "RED"]})
    pl = pillar_status(ind)
    assert pl == {"inputs": "GREEN", "predictions": "AMBER", "performance": "RED"} and overall_status(pl) == "RED"


def test_saved_psi_baseline_matches_reference_if_present(cfg):
    p = resolve_path(cfg, "models/psi_baseline_v1.0.json")
    if not p.exists():
        pytest.skip("baseline not built yet")
    b = json.load(open(p))
    ref = pd.read_csv(resolve_path(cfg, "data/monitoring/reference_scored.csv"))
    assert b["score"]["n_ref"] == len(ref) == 6000 and abs(sum(b["score"]["ref_props"]) - 1) < 1e-9
    assert abs(b["score_mean_ref"] - ref.predicted_probability.mean()) < 1e-12
    assert all(abs(sum(s["ref_props"]) - 1) < 1e-9 for s in b["features"].values())

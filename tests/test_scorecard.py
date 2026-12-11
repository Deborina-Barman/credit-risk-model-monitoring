import json
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from src.config import resolve_path
from src.data.splitting import load_partition
from src.models.scorecard import assign_segments, bootstrap_ci, build_scorecard, flatten, segment_table

CUTS = {"low_medium": 0.15, "medium_high": 0.33}


def test_assign_segments_boundaries():
    s = assign_segments([0.0, 0.1499, 0.15, 0.3299, 0.33, 0.9], CUTS)
    assert s.tolist() == ["Low", "Low", "Medium", "Medium", "High", "High"]


def _synthetic(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.beta(2, 6, n)
    return (rng.random(n) < p).astype(int), p


def test_bootstrap_ci_brackets_estimate_and_is_reproducible():
    y, p = _synthetic()
    a, b = bootstrap_ci(y, p, 200, 7, other=p * 0.9 + 0.01), bootstrap_ci(y, p, 200, 7, other=p * 0.9 + 0.01)
    assert a == b
    assert a["roc_auc"]["low"] < roc_auc_score(y, p) < a["roc_auc"]["high"]
    assert "d_roc_auc" in a and a["ks"]["se"] > 0


def test_scorecard_fields_and_consistency():
    y, p = _synthetic()
    ci = bootstrap_ci(y, p, 100, 1)
    card = build_scorecard({"name": "m", "version": "1.0", "role": "selected"},
                           {"dataset": "toy", "data_origin": "actual_original"}, y, p, 0.3, "unit-test", ci)
    cm = card["operating_point"]["confusion_matrix"]
    assert sum(cm.values()) == len(y) == card["evaluation"]["n_obs"]
    assert abs(card["ranking"]["gini"] - (2 * card["ranking"]["roc_auc"] - 1)) < 1e-12
    for k in ("brier", "cal_intercept", "cal_slope", "mean_predicted", "observed_rate"):
        assert k in card["probability_quality"]
    row = flatten(card)
    assert row["roc_auc_ci_low"] < row["roc_auc"] < row["roc_auc_ci_high"] and row["tp"] == cm["tp"]
    seg = segment_table(y, p, CUTS)
    assert sum(r["n"] for r in seg) == len(y) and [r["segment"] for r in seg] == ["Low", "Medium", "High"]


def test_load_partition_isolation(cfg):
    if not resolve_path(cfg, "data/processed/clean_dataset.csv").exists():
        pytest.skip("processed data missing")
    ref, dev = load_partition(cfg, "reference"), load_partition(cfg, "development")
    assert len(ref) == 6000 and len(dev) == 18000 and not set(ref.ID) & set(dev.ID)


def test_holdout_evaluation_guard(cfg):
    from scripts.run_reference_evaluation import main
    if not resolve_path(cfg, "data/monitoring/reference_scored.csv").exists():
        pytest.skip("holdout not evaluated yet")
    with pytest.raises(SystemExit):
        main(force=False)                                   # second evaluation attempt must be refused


def test_saved_reference_predictions_match_scorecard(cfg):
    p = resolve_path(cfg, "data/monitoring/reference_scored.csv")
    if not p.exists():
        pytest.skip("holdout not evaluated yet")
    d = pd.read_csv(p)
    ref = load_partition(cfg, "reference")
    assert len(d) == 6000 and d.ID.is_unique and set(d.ID) == set(ref.ID)
    assert d.predicted_probability.between(0, 1).all() and set(d.risk_segment) == {"Low", "Medium", "High"}
    assert (d.merge(ref[["ID", "default_next_month"]], on="ID").eval("actual_default == default_next_month")).all()
    meta = json.load(open(resolve_path(cfg, "models/model_metadata.json")))
    assert (assign_segments(d.predicted_probability, meta["risk_segment_cutoffs"]) == d.risk_segment).all()
    card = json.load(open(resolve_path(cfg, f"reports/model_performance/scorecard_{meta['selected_model']}_v1.0_reference.json")))
    assert abs(roc_auc_score(d.actual_default, d.predicted_probability) - card["ranking"]["roc_auc"]) < 1e-9
    assert card["operating_point"]["threshold"] == meta["decision_threshold"]["f1_optimal"]      # frozen, not re-tuned on B

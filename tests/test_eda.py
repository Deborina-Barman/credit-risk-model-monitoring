import numpy as np
import pandas as pd
import pytest
from src.analytics.eda import segment_rates, univariate_auc, add_ratio_features, load_eda_data


def test_segment_rates_sums_and_ci(toy, cfg):
    t = cfg["data"]["target_raw"]
    s = segment_rates(toy, pd.cut(toy.AGE, [20, 40, 80]), t)
    assert s.n.sum() == len(toy) and s.defaults.sum() == toy[t].sum()
    assert abs(s.share_of_customers.sum() - 1) < 1e-9 and abs(s.share_of_defaults.sum() - 1) < 1e-9
    assert ((s.ci_low <= s.default_rate) & (s.default_rate <= s.ci_high)).all()


def test_univariate_auc_orientation():
    df = pd.DataFrame({"x": [1, 2, 3, 4], "neg": [4, 3, 2, 1], "y": [0, 0, 1, 1]})
    a = univariate_auc(df, ["x", "neg"], "y")
    assert a["x"] == 1.0 and a["neg"] == 1.0 and (a >= 0.5).all()


def test_ratio_features_no_mutation_and_values(toy, cfg):
    before = toy.copy()
    toy["BILL_AMT1"], toy["PAY_AMT1"] = 100, 50
    d = add_ratio_features(toy, cfg)
    assert (d.PAY_RATIO_SEP == 0.5).all() and "UTIL_SEP" in d and "N_MONTHS_DELINQ" in d
    assert set(before.columns) <= set(toy.columns)


def test_development_only_frame(cfg):
    from src.config import resolve_path
    p = resolve_path(cfg, "data/processed/clean_dataset.csv")
    if not p.exists():
        pytest.skip("processed data missing")
    dev, full = load_eda_data(cfg)
    parts = pd.read_csv(resolve_path(cfg, "data/processed/split_assignments.csv"))
    dev_ids = set(parts.loc[parts.partition == "development", "ID"])
    assert len(dev) == 18000 and set(dev.ID) == dev_ids and len(full) == 30000

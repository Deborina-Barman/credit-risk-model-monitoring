import pandas as pd
from src.preprocessing.preprocessing import (apply_grouping, clean_dataset, wilson_interval,
                                             grouping_sensitivity, code_level_table)


def test_clean_preserves_rows_and_originals(toy, cfg):
    toy.loc[:4, "EDUCATION"] = [0, 5, 6, 4, 1]
    toy.loc[5, "MARRIAGE"] = 0
    clean, log = clean_dataset(toy, cfg)
    t = cfg["data"]["target"]
    assert len(clean) == len(toy) and t in clean.columns and cfg["data"]["target_raw"] not in clean.columns
    for col in toy.columns.drop(cfg["data"]["target_raw"]):
        assert (clean[col] == toy[col]).all()                       # originals untouched
    assert (clean[t] == toy[cfg["data"]["target_raw"]]).all()
    assert clean.loc[:4, "EDUCATION_GRP"].tolist() == [4, 4, 4, 4, 1]   # merge_to_others
    assert clean.loc[:4, "EDUCATION_UNDOC"].tolist() == [1, 1, 1, 0, 0]
    assert clean.loc[5, "MARRIAGE_GRP"] == 0 and clean.loc[5, "MARRIAGE_UNDOC"] == 1   # raw kept
    assert all("reason" in x for x in log)                          # every decision documented


def test_input_not_mutated(toy, cfg):
    before = toy.copy()
    clean_dataset(toy, cfg)
    assert before.equals(toy)


def test_apply_grouping_leaves_unmapped():
    s = pd.Series([0, 1, 5, 4])
    assert apply_grouping(s, {0: 4, 5: 4}).tolist() == [4, 1, 4, 4]


def test_wilson_interval_bounds():
    lo, hi = wilson_interval(10, 100)
    assert 0 < lo < 0.10 < hi < 1 and wilson_interval(0, 0)[0] != wilson_interval(0, 0)[0]


def test_grouping_sensitivity_info_loss(toy, cfg):
    toy["y"] = toy[cfg["data"]["target_raw"]]
    toy.loc[:20, "EDUCATION"] = 6
    out = grouping_sensitivity(toy, "EDUCATION", "y", cfg["categories"]["groupings"]["EDUCATION"])
    raw = out[out.grouping == "raw"].iloc[0]
    assert raw.info_loss_vs_raw_pct == 0
    assert (out.info_loss_vs_raw_pct >= -1e-9).all()
    assert code_level_table(toy, "EDUCATION", "y")["n"].sum() == len(toy)

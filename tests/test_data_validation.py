import numpy as np
import pytest
from src.config import feature_columns
from src.data import data_validation as dv
from src.data.splitting import assign_partitions


def test_schema_passes_and_fails(toy, cfg):
    c = cfg["columns"]
    exp = [c["id"], *feature_columns(cfg), cfg["data"]["target_raw"]]
    assert dv.validate_schema(toy, exp, 400)["status"] == dv.PASS
    assert dv.validate_schema(toy.drop(columns="AGE"), exp)["status"] == dv.FAIL


def test_missing_values(toy):
    assert dv.validate_missing_values(toy)["status"] == dv.PASS
    toy.loc[0, "AGE"] = np.nan
    r = dv.validate_missing_values(toy)
    assert r["status"] == dv.WARN and r["missing_by_column"] == {"AGE": 1}


def test_duplicates_feature_identical(toy, cfg):
    feats = feature_columns(cfg)
    toy.loc[1, feats] = toy.loc[0, feats]            # twin with a different ID
    r = dv.validate_duplicates(toy, cfg["columns"]["id"], feats)
    assert r["status"] == dv.WARN and r["feature_identical_extra_rows"] == 1
    assert r["duplicate_ids"] == 0 and r["full_row_duplicates"] == 0
    toy.loc[2, "ID"] = toy.loc[3, "ID"]
    assert dv.validate_duplicates(toy, "ID", feats)["status"] == dv.FAIL


def test_target(toy, cfg):
    t = cfg["data"]["target_raw"]
    assert dv.validate_target(toy, t)["status"] == dv.PASS
    toy.loc[0, t] = 2
    assert dv.validate_target(toy, t)["status"] == dv.FAIL


def test_numeric_ranges(toy, cfg):
    toy.loc[0, "AGE"] = 150
    toy.loc[1, "PAY_AMT1"] = -5
    r = dv.validate_numeric_ranges(toy, dv.build_range_rules(cfg))
    assert r["by_column"]["AGE"]["violations"] == 1 and r["by_column"]["PAY_AMT1"]["violations"] == 1


def test_categorical_undocumented(toy):
    toy.loc[0, "EDUCATION"] = 6
    r = dv.validate_categorical_values(toy, {"EDUCATION": [1, 2, 3, 4]})
    assert r["status"] == dv.WARN
    assert r["by_column"]["EDUCATION"]["undocumented_observed"] == {6: 1}


def test_validators_do_not_modify_data(toy, cfg):
    before = toy.copy()
    dv.run_all_validations(toy, cfg)
    assert before.equals(toy)


def test_split_disjoint_stratified_reproducible(toy, cfg):
    t = cfg["data"]["target_raw"]
    a = assign_partitions(toy, "ID", t, cfg["split"], 42)
    b = assign_partitions(toy, "ID", t, cfg["split"], 42)
    assert a.equals(b) and a["ID"].is_unique and a["partition"].notna().all()
    assert a["partition"].value_counts().to_dict() == {"development": 240, "reference": 80, "monitoring": 80}
    rates = toy.merge(a).groupby("partition")[t].mean()
    assert rates.max() - rates.min() < 0.02
    with pytest.raises(ValueError):
        assign_partitions(toy, "ID", t, {"development": .5, "reference": .5, "monitoring": .5}, 1)


def test_cross_partition_duplicates(toy, cfg):
    feats, t = feature_columns(cfg), cfg["data"]["target_raw"]
    parts = assign_partitions(toy, "ID", t, cfg["split"], 42)
    dev_id = parts[parts.partition == "development"]["ID"].iloc[0]
    ref_id = parts[parts.partition == "reference"]["ID"].iloc[0]
    toy.loc[toy.ID == ref_id, feats + [t]] = toy.loc[toy.ID == dev_id, feats + [t]].values[0]
    g = dv.find_feature_duplicate_groups(toy, feats, "ID", t)
    r = dv.assess_cross_partition_duplicates(g, parts, "ID", t)
    assert r["groups_spanning_partitions"] == 1
    assert r["evaluation_exposure"]["reference"]["rows_with_twin_in_development"] == 1
    assert r["evaluation_exposure"]["reference"]["of_which_same_label"] == 1

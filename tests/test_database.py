import sqlite3
import pandas as pd
import pytest
from db_fixtures import tiny_db, tiny_frames
from src.database import sql_queries as sq


def test_load_counts_metadata_and_validation():
    conn, cust, sc, ind, cuts = tiny_db()
    assert conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 60 and conn.execute("SELECT COUNT(*) FROM scores").fetchone()[0] == 60
    assert dict(conn.execute("SELECT key, value FROM db_metadata").fetchall())["note"] == "test"
    assert "2005" in dict(conn.execute("SELECT key, value FROM db_metadata").fetchall())["data_basis"]
    res = sq.validate_database(conn, cuts, 60, 60)
    assert all(r["passed"] for r in res)


def test_reload_is_idempotent_and_duplicates_are_rejected():
    conn, cust, sc, ind, cuts = tiny_db()
    sq.load_database(conn, cust, sc, ind)                                  # second load must not duplicate rows
    assert conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 60 and conn.execute("SELECT COUNT(*) FROM monitoring_indicators").fetchone()[0] == 6
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO scores SELECT * FROM scores LIMIT 1")
    dup = pd.concat([cust, cust.head(1)])
    with pytest.raises(sqlite3.IntegrityError):
        sq.load_database(conn, dup, sc, ind)
    assert conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 60       # failed load rolled back, data intact


def test_constraints_reject_bad_rows():
    conn, cust, sc, ind, cuts = tiny_db()
    bad = sc.copy(); bad.loc[0, "predicted_probability"] = 1.5
    with pytest.raises(sqlite3.IntegrityError):
        sq.load_database(conn, cust, bad, ind)
    orphan = sc.copy(); orphan.loc[0, "ID"] = 9999
    with pytest.raises(sqlite3.IntegrityError):
        sq.load_database(conn, cust, orphan, ind)
    badc = cust.copy(); badc.loc[0, "default_next_month"] = 2
    with pytest.raises(sqlite3.IntegrityError):
        sq.load_database(conn, badc, sc, ind)
    with pytest.raises(ValueError):
        sq.load_database(conn, cust.drop(columns="AGE"), sc, ind)
    assert conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 60 and conn.execute("SELECT COUNT(*) FROM scores").fetchone()[0] == 60


def test_validation_detects_inconsistency():
    conn, *_ = tiny_db()
    res = {r["check"]: r["passed"] for r in sq.validate_database(conn, {"low_medium": 0.2, "medium_high": 0.9}, 61, 60)}
    assert not res["scores: segments consistent with frozen cutoffs"] and not res["customers: expected row count"]


def test_segment_band_boundaries():
    cust, sc, ind, _ = tiny_frames()
    cust.loc[0, ["AGE", "LIMIT_BAL"]] = [25, 50000]; cust.loc[1, ["AGE", "LIMIT_BAL"]] = [26, 50001]; cust.loc[2, ["AGE", "LIMIT_BAL"]] = [61, 270001]
    conn = sq.connect(":memory:"); sq.load_database(conn, cust, sc, ind)
    r = {i: conn.execute("SELECT age_group, limit_segment FROM v_customers_enriched WHERE ID = ?", (i,)).fetchone() for i in (1, 2, 3)}
    assert r[1] == ("21-25", "<=50k") and r[2] == ("26-30", "50-100k") and r[3] == ("61+", ">270k")


def test_headline_and_segment_queries_match_pandas():
    conn, cust, sc, ind, cuts = tiny_db()
    assert sq.fetch(conn, "q01_total_customers").iloc[0, 0] == 60
    assert sq.fetch(conn, "q02_total_defaults").iloc[0, 0] == cust.default_next_month.sum()
    assert abs(sq.fetch(conn, "q03_overall_default_rate").iloc[0, 0] - cust.default_next_month.mean()) < 1e-12
    dist = sq.fetch(conn, "q07_customer_distribution_by_segment")
    assert abs(dist.share_of_customers.sum() - 1) < 1e-12 and dist.customers.sum() == 60
    hi = sq.fetch(conn, "q08_high_risk_percentage").iloc[0]
    assert abs(hi.high_risk_pct - 100 * (sc.risk_segment == "High").mean()) < 1e-9
    con = sq.fetch(conn, "q09_default_concentration_by_segment").set_index("risk_segment")
    assert abs(con.share_of_defaults.sum() - 1) < 1e-12
    assert ((con.share_of_customers * con.lift) - con.share_of_defaults).abs().max() < 1e-12      # lift identity
    m = cust.merge(sc[["ID", "risk_segment"]]).groupby("risk_segment").default_next_month.mean()
    assert all(abs(con.actual_default_rate[s] - m[s]) < 1e-12 for s in m.index)


def test_group_queries_cover_all_customers():
    conn, *_ = tiny_db()
    for q in ("q04_default_by_limit_segment", "q05_default_by_age_group", "q06_default_by_repayment_status"):
        assert sq.fetch(conn, q).customers.sum() == 60


def test_decile_gains_monotone_and_complete():
    conn, *_ = tiny_db()
    g = sq.fetch(conn, "b03_decile_gains")
    assert len(g) == 10 and g.cum_share_of_defaults.is_monotonic_increasing and abs(g.cum_share_of_defaults.iloc[-1] - 1) < 1e-12
    assert g.cum_share_of_defaults.iloc[0] >= g.cum_share_of_customers.iloc[0] - 1e-9          # model beats random on this synthetic data


def test_monitoring_summary_uses_latest_run_only():
    conn, *_ = tiny_db()
    s = sq.fetch(conn, "q10_monitoring_indicator_summary")
    assert set(s.run_id) == {"r2"} and s.indicators.sum() == 3 and int(s.red.sum()) == 1 and set(s.data_origin) == {"holdout_comparison"}


def test_registry_and_sql_export(tmp_path):
    with pytest.raises(KeyError):
        sq.fetch(sqlite3.connect(":memory:"), "nope")
    p = tmp_path / "q.sql"; sq.export_sql_file(p)
    txt = p.read_text()
    assert all(k in txt for k in sq.QUERIES) and "2005" in txt and len(sq.QUERIES) >= 16

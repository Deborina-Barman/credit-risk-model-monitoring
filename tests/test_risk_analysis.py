import json
import pytest
from db_fixtures import tiny_db
from src.analytics import risk_analysis as ra
from src.config import resolve_path


def test_add_ci_brackets_rate():
    conn, *_ = tiny_db()
    R = ra.collect(conn)
    for k, r in (("q04_default_by_limit_segment", "default_rate"), ("q09_default_concentration_by_segment", "actual_default_rate")):
        t = R[k]
        assert ((t[r + "_ci_low"] <= t[r]) & (t[r] <= t[r + "_ci_high"])).all()


def test_figures_and_report_labelling(tmp_path):
    conn, *_ = tiny_db()
    R = ra.collect(conn); med = ra.medians(conn)
    figs = ra.make_figures(R, tmp_path)
    assert len(figs) == 5 and all((tmp_path / f).stat().st_size > 1000 for f in figs)
    rep = ra.render_report(R, med, {"model": "m", "version": "1.0", "cutoffs": {"low_medium": 0.3, "medium_high": 0.6}})
    assert "2005" in rep and "not production" in rep and "no losses, exposure or provisions are estimated" in rep
    assert "Predicted risk" in rep and "actual default" in rep and "## 8. Limitations" in rep


def test_saved_results_are_labelled_and_consistent(cfg):
    p = resolve_path(cfg, "reports/risk_analytics/risk_analytics_results.json")
    if not p.exists():
        pytest.skip("risk analytics not run")
    j = json.load(open(p))
    assert j["no_loss_or_exposure_estimates"] and "2005" in j["data_basis"] and j["populations"]["model_based_scored_customers"] == 12000
    seg = {r["risk_segment"]: r for r in j["tables"]["q09_default_concentration_by_segment"]}
    assert sum(r["customers"] for r in seg.values()) == 12000 and abs(sum(r["share_of_defaults"] for r in seg.values()) - 1) < 1e-6
    assert all(c["passed"] for c in j["validation"])

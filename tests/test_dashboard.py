import pytest
from streamlit.testing.v1 import AppTest
from dashboard import data as D, ui
from dashboard.data import DashboardDataError

APP = str(D.ROOT / "dashboard" / "app.py")
REQUIRED = ["models/model_metadata.json", "reports/model_performance/selection_decision.json", "reports/monitoring/monitoring_summary.json",
            "reports/monitoring/monitoring_indicators.csv", "reports/monitoring/feature_drift.csv", "reports/risk_analytics/risk_analytics_results.json",
            "reports/data_quality/data_quality_report.json", "data/monitoring/reference_scored.csv", "reports/risk_analytics/sql_results/q09_default_concentration_by_segment.csv"]


def _have_outputs():
    return all((D.ROOT / r).exists() for r in REQUIRED)


def test_loaders_raise_clear_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "ROOT", tmp_path)
    with pytest.raises(DashboardDataError, match="Missing output file"):
        D.read_json("nope.json")
    with pytest.raises(DashboardDataError):
        D.read_csv("nope.csv")
    assert D.optional_json("nope.json") is None
    (tmp_path / "bad.json").write_text("{not json")
    with pytest.raises(DashboardDataError, match="not valid JSON"):
        D.read_json("bad.json")


def test_ui_helpers():
    assert ui.status_text("RED").startswith("🔴") and ui.status_text("weird").startswith("⚪")
    assert ui.pct(0.2212, 2) == "22.12%" and ui.num(0.77764, 3) == "0.778" and ui.pct(None) == "n/a"
    assert len(ui.PAGES) == 5 and "not a live production system" in ui.BASIS and "none have been run" in ui.NO_SIM


@pytest.mark.skipif(not _have_outputs(), reason="project outputs not present")
@pytest.mark.parametrize("page", ui.PAGES)
def test_every_page_renders_without_exception(page):
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert at.title[0].value == page and len(at.metric) > 0


@pytest.mark.skipif(not _have_outputs(), reason="project outputs not present")
def test_labelling_and_kpis_come_from_saved_outputs():
    at = AppTest.from_file(APP, default_timeout=120).run()
    text = " ".join(x.value for x in [*at.info, *at.warning])
    assert "not a live production system" in text and "random holdout" in text and "none have been run" in text
    import json
    card = json.load(open(D.ROOT / f"reports/model_performance/scorecard_{D.model_names()['selected']}_v1.0_reference.json"))
    vals = {m.label: m.value for m in at.metric}
    assert vals["ROC-AUC (holdout B)"] == f"{card['ranking']['roc_auc']:.3f}"
    assert vals["Customers (2005 dataset)"] == "30,000"


def test_missing_outputs_show_error_not_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "ROOT", tmp_path)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception and at.error and "unavailable" in at.error[0].value

"""Stage 8: build the SQLite database, run SQL analytics, risk analytics, figures and report. Reads frozen artifacts only."""
import hashlib, json
import pandas as pd
from src.analytics import risk_analysis as ra
from src.config import resolve_path, load_config
from src.database import sql_queries as sq
from src.logging_utils import get_logger

log = get_logger("stage8")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    cfg = load_config(); P = lambda r: resolve_path(cfg, r)
    out = P("reports/risk_analytics"); (out / "sql_results").mkdir(parents=True, exist_ok=True)
    meta_m = json.load(open(P("models/model_metadata.json"))); summ = json.load(open(P("reports/monitoring/monitoring_summary.json")))
    clean, parts = pd.read_csv(P("data/processed/clean_dataset.csv")), pd.read_csv(P("data/processed/split_assignments.csv"))
    customers = clean.merge(parts, on="ID", validate="one_to_one")
    scored = pd.concat([pd.read_csv(P("data/monitoring/reference_scored.csv")), pd.read_csv(P("data/monitoring/monitoring_scored.csv"))], ignore_index=True)
    scores = scored.rename(columns={"predicted_class_at_threshold": "predicted_class"})
    ind = pd.read_csv(P("reports/monitoring/monitoring_indicators.csv")); ind.insert(0, "run_id", summ["run_utc"])
    customers = customers.rename(columns={cfg["data"]["target"]: "default_next_month"})

    db = P("data/processed/credit_risk.db"); conn = sq.connect(db)
    srcs = {"clean_dataset_sha256": sha(P("data/processed/clean_dataset.csv")), "reference_scored_sha256": sha(P("data/monitoring/reference_scored.csv")),
            "monitoring_scored_sha256": sha(P("data/monitoring/monitoring_scored.csv")), "model_name": meta_m["selected_model"]}
    sq.load_database(conn, customers, scores, ind, srcs)
    checks = sq.validate_database(conn, meta_m["risk_segment_cutoffs"], 30000, 12000)
    chk_df = pd.read_sql_query("SELECT s.ID, c.default_next_month AS db_default FROM scores s JOIN customers c ON c.ID = s.ID", conn).merge(scored[["ID", "actual_default"]], on="ID")
    checks.append({"check": "scored files' actual_default equals customers.default_next_month", "passed": bool((chk_df.db_default == chk_df.actual_default).all()), "detail": f"{len(chk_df)} rows"})
    checks.append({"check": "customers default count equals source CSV", "passed": int(conn.execute("SELECT SUM(default_next_month) FROM customers").fetchone()[0]) == int(clean[cfg["data"]["target"]].sum()), "detail": ""})
    if not all(c["passed"] for c in checks):
        raise SystemExit(f"Database validation failed: {[c for c in checks if not c['passed']]}")

    R = ra.collect(conn); med = ra.medians(conn)
    for k, df in R.items():
        df.to_csv(out / "sql_results" / f"{k}.csv", index=False)
    med.to_csv(out / "sql_results" / "b01b_segment_medians.csv", index=False)
    sq.export_sql_file(out / "sql" / "analytics_queries.sql")
    figs = ra.make_figures(R, out / "figures")
    meta = {"model": meta_m["selected_model"], "version": "1.0", "cutoffs": meta_m["risk_segment_cutoffs"]}
    (out / "risk_analytics_report.md").write_text(ra.render_report(R, med, meta))
    (out / "risk_analytics_results.json").write_text(json.dumps({
        "data_basis": "2005 UCI Default of Credit Card Clients (Taiwan); not production data", "populations": {"descriptive_all_customers": 30000, "model_based_scored_customers": 12000},
        "predicted_vs_actual_note": "predicted_* and risk_segment are model outputs; default / actual_default_rate are observed outcomes",
        "no_loss_or_exposure_estimates": True, "model": meta, "sources": srcs, "validation": checks,
        "tables": {k: df.round(6).to_dict("records") for k, df in R.items()}, "segment_medians": med.round(4).to_dict("records")}, indent=1, default=float))
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print("VALIDATION", all(c["passed"] for c in checks), len(checks), "checks | db", db.name, f"{db.stat().st_size / 1e6:.1f} MB")
    for k in R:
        print(f"\n== {k}"); print(R[k].round(4).to_string(index=False))
    print("\n== medians"); print(med.round(3).to_string(index=False)); print("figures:", figs)


if __name__ == "__main__":
    main()

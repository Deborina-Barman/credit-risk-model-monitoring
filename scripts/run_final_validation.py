"""Stage 10: full test run plus integrity and reproducibility checks. Writes reports/qa/final_validation.json.
Read-only with respect to all earlier artifacts (only reports/qa is written)."""
import datetime as dt, hashlib, json, re, subprocess, sys, zipfile
from pathlib import Path
import joblib, numpy as np, pandas as pd
from src.config import feature_columns, load_config, resolve_path
from src.data.data_loader import load_raw_data, sha256_file
from src.data.splitting import assign_partitions, load_partition
from src.database import sql_queries as sq
from src.preprocessing.preprocessing import clean_dataset

REQUIRED = """README.md requirements.txt pytest.ini .gitignore config/config.yaml config/monitoring.yaml docs/PROJECT_COMPLETION_REPORT.md
data/raw/default\\ of\\ credit\\ card\\ clients.xls data/processed/clean_dataset.csv data/processed/split_assignments.csv data/processed/credit_risk.db
data/monitoring/reference_scored.csv data/monitoring/monitoring_scored.csv models/xgb_v1.0.joblib models/lr_v1.0.joblib models/model_metadata.json models/psi_baseline_v1.0.json
notebooks/01_data_audit.ipynb notebooks/02_exploratory_analysis.ipynb notebooks/03_credit_risk_modelling.ipynb notebooks/04_model_monitoring.ipynb
dashboard/app.py dashboard/data.py dashboard/ui.py dashboard/requirements.txt dashboard/views/overview.py dashboard/views/performance.py dashboard/views/monitoring.py dashboard/views/risk.py dashboard/views/quality.py
src/config.py src/data/data_loader.py src/data/data_validation.py src/data/splitting.py src/preprocessing/preprocessing.py src/features/feature_engineering.py
src/models/train.py src/models/evaluate.py src/models/scorecard.py src/monitoring/psi.py src/monitoring/data_drift.py src/monitoring/performance_drift.py src/monitoring/monitoring_report.py
src/monitoring/thresholds.py src/analytics/eda.py src/analytics/risk_analysis.py src/database/sql_queries.py
scripts/run_data_audit.py scripts/run_model_development.py scripts/run_reference_evaluation.py scripts/run_holdout_monitoring.py scripts/run_risk_analytics.py scripts/run_final_validation.py
tests/test_data_loader.py tests/test_data_validation.py tests/test_preprocessing.py tests/test_eda.py tests/test_model.py tests/test_scorecard.py tests/test_monitoring.py tests/test_database.py tests/test_risk_analysis.py tests/test_dashboard.py
reports/data_quality/data_quality_report.json reports/eda/eda_findings.md reports/model_performance/model_evaluation_report.md reports/model_performance/scorecards.csv
reports/monitoring/monitoring_report.md reports/monitoring/monitoring_summary.json reports/risk_analytics/risk_analytics_report.md reports/risk_analytics/risk_analytics_results.json
reports/risk_analytics/sql/analytics_queries.sql""".replace("\\ ", "\x00").split()
REQUIRED = [r.replace("\x00", " ") for r in REQUIRED]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    cfg = load_config(); R = lambda r: resolve_path(cfg, r); checks = []
    add = lambda n, ok, d="": checks.append({"check": n, "passed": bool(ok), "detail": str(d)})
    # 1. full test suite
    pr = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], capture_output=True, text=True, cwd=cfg["_root"])
    tail = pr.stdout.strip().splitlines()[-1]; passed = int((re.search(r"(\d+) passed", tail) or [0, 0])[1]); failed = int((re.search(r"(\d+) failed", tail) or [0, 0])[1])
    tests = {"passed": passed, "failed": failed, "total": passed + failed, "summary_line": tail}
    add("full pytest suite passes", pr.returncode == 0 and failed == 0, tail)
    # 2. files and artifacts
    missing = [f for f in REQUIRED if not R(f).exists()]
    add(f"{len(REQUIRED)} required project files present", not missing, missing or "all present")
    meta = json.load(open(R("models/model_metadata.json"))); sel = json.load(open(R("reports/model_performance/selection_decision.json")))
    nx, nl = meta["selected_model"], sel["best_lr"]
    for kind, name in (("xgb", nx), ("lr", nl)):
        card = json.load(open(R(f"reports/model_performance/scorecard_{name}_v1.0_reference.json")))
        add(f"{kind} model artifact SHA-256 equals its scorecard", sha(R(f"models/{kind}_v1.0.joblib")) == card["model"]["artifact_sha256"])
        joblib.load(R(f"models/{kind}_v1.0.joblib"))
    add("raw dataset SHA-256 equals config", sha256_file(R(cfg["paths"]["raw_file"])) == cfg["paths"]["raw_sha256"])
    base = json.load(open(R("models/psi_baseline_v1.0.json")))
    add("PSI baseline built from the current reference predictions", base["built_from"]["reference_scored_sha256"] == sha(R("data/monitoring/reference_scored.csv")))
    ref = pd.read_csv(R("data/monitoring/reference_scored.csv")); card = json.load(open(R(f"reports/model_performance/scorecard_{nx}_v1.0_reference.json")))
    from sklearn.metrics import roc_auc_score
    add("frozen reference ROC-AUC reproduced from saved predictions", abs(roc_auc_score(ref.actual_default, ref.predicted_probability) - card["ranking"]["roc_auc"]) < 1e-9, f"{card['ranking']['roc_auc']:.6f}")
    mon = json.load(open(R("reports/monitoring/monitoring_summary.json")))
    add("monitoring thresholds unchanged since scoring C", sha(R("config/monitoring.yaml")) == mon["thresholds_sha256"])
    # 3. data integrity and reproducibility
    clean = pd.read_csv(R("data/processed/clean_dataset.csv")); parts = pd.read_csv(R("data/processed/split_assignments.csv"))
    add("cleaned dataset is 30,000 x 29; partitions 18,000/6,000/6,000", clean.shape == (30000, 29) and parts.partition.value_counts().to_dict() == {"development": 18000, "reference": 6000, "monitoring": 6000}, clean.shape)
    raw = load_raw_data(R(cfg["paths"]["raw_file"]), cfg["data"]["header_row"], cfg["paths"]["raw_sha256"])
    again = assign_partitions(raw, cfg["columns"]["id"], cfg["data"]["target_raw"], cfg["split"], cfg["project"]["seed"])
    add("split reproduces exactly from raw data and seed", again.merge(parts, on="ID", suffixes=("_new", "_saved")).eval("partition_new == partition_saved").all())
    new_clean, _ = clean_dataset(raw, cfg)
    try:
        pd.testing.assert_frame_equal(new_clean.reset_index(drop=True), clean, check_dtype=False); ok = True
    except AssertionError as e:
        ok = False; print(e)
    add("cleaned dataset reproduces exactly from raw data", ok)
    pipe = joblib.load(R("models/xgb_v1.0.joblib")); C = load_partition(cfg, "monitoring"); sc = pd.read_csv(R("data/monitoring/monitoring_scored.csv")).set_index("ID")
    p = pipe.predict_proba(C[feature_columns(cfg)])[:, 1]
    add("holdout C scores reproduce from the frozen model", np.allclose(p, sc.loc[C.ID, "predicted_probability"].values, atol=1e-9))
    conn = sq.connect(R("data/processed/credit_risk.db")); dbres = sq.validate_database(conn, meta["risk_segment_cutoffs"], 30000, 12000)
    add("SQLite database passes all integrity checks", all(r["passed"] for r in dbres), f"{len(dbres)} checks")
    # 4. earlier stages intact (compare with the Stage 6 backup manifest when available)
    bz = Path("/mnt/user-data/outputs/credit-risk-model-monitoring-stage-06-backup.zip"); changed = []
    if bz.exists():
        man = zipfile.ZipFile(bz).read("credit-risk-model-monitoring/BACKUP_MANIFEST.txt").decode().splitlines()[1:]
        for line in man:
            h, _, rel = line.split("  ", 2)
            if not R(rel).exists() or sha(R(rel)) != h: changed.append(rel)
        add(f"Stages 1-6 files identical to the Stage 6 backup ({len(man)} files compared)", not changed, changed or "none changed")
    else:
        add("Stage 6 backup available for comparison", False, "backup zip not found; comparison skipped")
    # 5. secrets and documentation
    pat = re.compile(r"(api[_-]?key|secret|passw(or)?d|token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{8,}|sk-ant-|AKIA[0-9A-Z]{12,}", re.I); hits = []
    for f in Path(cfg["_root"]).rglob("*"):
        if f.is_file() and f.suffix in {".py", ".yaml", ".yml", ".md", ".json", ".txt", ".sql", ".ini"} and ".pytest_cache" not in f.parts and "oof" not in f.parts and f.name != "run_final_validation.py":  # the scanner's own pattern would match itself
            if pat.search(f.read_text(errors="ignore")): hits.append(str(f.relative_to(cfg["_root"])))
    add("no secrets or credentials found in text files", not hits, hits or "none")
    readme = R("README.md").read_text(); heads = ["Business problem", "Dataset and limitations", "Architecture", "Technologies", "Installation", "How to run the pipeline", "How to launch the dashboard",
                                                    "Model performance", "Monitoring results", "SQL analytics", "Testing", "Limitations and future improvements"]
    add("README contains all required sections", all(f"## {h}" in readme for h in heads), [h for h in heads if f"## {h}" not in readme])
    nums = {int(x) for x in re.findall(r"(\d+) automated tests", readme)} | {int(x) for x in re.findall(r"(\d+) automated tests", R("docs/PROJECT_COMPLETION_REPORT.md").read_text())}
    add("documented test count equals the actual count", nums == {passed}, f"documented {sorted(nums)} vs actual {passed}")
    # 6. artifact manifest
    qa = R("reports/qa"); qa.mkdir(parents=True, exist_ok=True)
    keep = [p for d in ("models", "config", "data/processed", "data/monitoring", "reports") for p in R(d).rglob("*") if p.is_file() and "qa" not in p.parts and "oof" not in p.parts]
    (qa / "artifact_manifest.json").write_text(json.dumps({str(p.relative_to(cfg["_root"])): sha(p) for p in sorted(keep)}, indent=1))
    out = {"run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "tests": tests, "checks": checks, "changed_vs_stage6_backup": changed,
           "all_checks_passed": all(c["passed"] for c in checks), "python": sys.version.split()[0]}
    (qa / "final_validation.json").write_text(json.dumps(out, indent=1))
    for c in checks: print(("PASS" if c["passed"] else "FAIL"), "|", c["check"], "|", c["detail"][:110])
    print("TESTS:", tail, "| ALL CHECKS PASSED:", out["all_checks_passed"])


if __name__ == "__main__":
    main()

"""Stage 7: holdout monitoring, reference B vs random holdout C. Reads frozen artifacts; trains and tunes nothing."""
import datetime as dt, hashlib, json
import joblib, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from src.config import feature_columns, load_config, resolve_path
from src.data.splitting import load_partition
from src.features.feature_engineering import ENGINEERED
from src.logging_utils import get_logger
from src.models.scorecard import assign_segments, bootstrap_ci
from src.monitoring import psi as P
from src.monitoring.data_drift import feature_drift_table, prediction_drift
from src.monitoring.monitoring_report import overall_status, pillar_status, render_report
from src.monitoring.performance_drift import compare_performance
from src.monitoring.thresholds import grade, load_monitoring_config, worst

log = get_logger("stage7")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    cfg, M = load_config(), load_monitoring_config()
    c, out = cfg["columns"], resolve_path(cfg, "reports/monitoring"); out.mkdir(parents=True, exist_ok=True)
    mp, mon_dir = resolve_path(cfg, "reports/model_performance"), resolve_path(cfg, "data/monitoring")
    meta = json.load(open(resolve_path(cfg, "models/model_metadata.json")))
    name = meta["selected_model"]; card = json.load(open(mp / f"scorecard_{name}_v1.0_reference.json"))
    ref_path = mon_dir / "reference_scored.csv"; ref = pd.read_csv(ref_path)
    thr, cuts = meta["decision_threshold"]["f1_optimal"], meta["risk_segment_cutoffs"]

    # ---- 1. baseline integrity (read-only) ---------------------------------------------------------------
    B = load_partition(cfg, "reference")
    checks = {
        "reference predictions: 6,000 unique IDs": len(ref) == 6000 and ref.ID.is_unique,
        "reference IDs match scorecard provenance hash": hashlib.sha256(",".join(map(str, sorted(ref.ID))).encode()).hexdigest() == card["provenance"]["reference_ids_sha256"],
        "reference IDs equal partition B": set(ref.ID) == set(B[c["id"]]),
        "ROC-AUC recomputed from saved predictions equals scorecard": abs(roc_auc_score(ref.actual_default, ref.predicted_probability) - card["ranking"]["roc_auc"]) < 1e-9,
        "model artifact SHA-256 equals scorecard": sha(resolve_path(cfg, meta["artifact"])) == card["model"]["artifact_sha256"],
        "frozen threshold equals scorecard threshold": card["operating_point"]["threshold"] == thr,
        "saved segments consistent with frozen cutoffs": bool((assign_segments(ref.predicted_probability, cuts) == ref.risk_segment).all())}
    if not all(checks.values()):
        raise SystemExit(f"Baseline integrity failed: {checks}")
    pipe = joblib.load(resolve_path(cfg, meta["artifact"]))

    # ---- 2. frozen PSI baseline from B only (built once, never rebuilt from C) -----------------------------------
    bpath = resolve_path(cfg, "models/psi_baseline_v1.0.json")
    if not bpath.exists():
        built = pipe.named_steps["features"].transform(B[feature_columns(cfg)])
        monitored = feature_columns(cfg) + ENGINEERED
        Pm = M["psi"]; kw = dict(n_bins=Pm["n_bins"], max_discrete=Pm["max_discrete_levels"], min_share=Pm["min_category_share"])
        feats = P.build_baseline(built, monitored, categorical=("SEX", "EDUCATION", "MARRIAGE"), **kw)
        used = set(meta["model_features_used"])
        for k, s in feats.items():
            s["used_in_model"] = k in used or (k == "EDUCATION" and "EDUCATION_CAT" in used)
        labels = ["Low", "Medium", "High"]
        base = {"model_name": name, "model_version": "1.0", "built_from": {"partition": "reference", "rows": len(ref), "reference_scored_sha256": sha(ref_path)},
                "psi_parameters": Pm, "features": feats, "score": P.build_spec(ref.predicted_probability, **kw),
                "score_mean_ref": float(ref.predicted_probability.mean()), "cutoffs": cuts, "threshold": thr,
                "segments": {"labels": labels, "ref_props": [float((ref.risk_segment == s).mean()) for s in labels]},
                "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
        bpath.write_text(json.dumps(base, indent=1))
    base = json.load(open(bpath))
    checks["PSI baseline built from the current reference predictions"] = base["built_from"]["reference_scored_sha256"] == sha(ref_path)
    assert checks["PSI baseline built from the current reference predictions"]

    # ---- 3. score C with the frozen model ------------------------------------------------------------------------
    C = load_partition(cfg, "monitoring"); assert len(C) == 6000 and not set(C[c["id"]]) & set(ref.ID)
    Xc = C[feature_columns(cfg)]; p = pipe.predict_proba(Xc)[:, 1]; y = C[cfg["data"]["target"]].values
    scored = pd.DataFrame({"ID": C[c["id"]], "partition": "monitoring", "predicted_probability": p, "risk_segment": assign_segments(p, cuts),
                           "predicted_class_at_threshold": (p >= thr).astype(int), "actual_default": y, "model_name": name, "model_version": "1.0",
                           "data_origin": M["data_origin"]})
    scored.to_csv(mon_dir / "monitoring_scored.csv", index=False)
    built_c = pipe.named_steps["features"].transform(Xc)

    # ---- 4. monitors -----------------------------------------------------------------------------------------------
    feat, bins = feature_drift_table(built_c, base, M)
    pdr = prediction_drift(p, base, M)
    perf, a, b = compare_performance(ref.actual_default.values, ref.predicted_probability.values, y, p, thr, M)
    Pm = M["psi"]; used = feat[feat.used_in_model]
    rows = [("inputs", "max_feature_psi (model-used)", np.nan, used.psi.max(), used.psi.max(), Pm["amber"], Pm["red"], grade(used.psi.max(), Pm["amber"], Pm["red"])),
            ("inputs", "max_missing_rate_increase_pp", np.nan, used.missing_change_pp.max(), used.missing_change_pp.max(), *M["data_quality"]["missing_rate_increase_pp"].values(), grade(used.missing_change_pp.max(), **M["data_quality"]["missing_rate_increase_pp"])),
            ("inputs", "max_unseen_category_share", np.nan, used.unseen_share.max(), used.unseen_share.max(), *M["data_quality"]["unseen_category_share"].values(), grade(used.unseen_share.max(), **M["data_quality"]["unseen_category_share"])),
            ("inputs", "max_out_of_range_share", np.nan, used.out_of_range_share.max(), used.out_of_range_share.max(), *M["data_quality"]["out_of_range_share"].values(), grade(used.out_of_range_share.max(), **M["data_quality"]["out_of_range_share"]))]
    pcfg, hi = M["prediction"], base["segments"]["labels"].index("High")
    hi_mon = float(pdr["segments"].mon_share[hi])
    for k, (v, st) in pdr["indicators"].items():
        ref_v, mon_v = {"mean_pd_relative_change": (pdr["mean_ref"], pdr["mean_mon"]), "high_risk_share_change_pp": (base["segments"]["ref_props"][hi], hi_mon)}.get(k, (np.nan, np.nan))
        am, rd = (Pm["amber"], Pm["red"]) if "psi" in k else tuple(pcfg[k].values())
        rows.append(("predictions", k, ref_v, mon_v, v, am, rd, st))
    for r in perf.itertuples():
        rows.append(("performance", r.indicator, r.reference, r.monitoring, r.worsening_measure, r.amber, r.red, r.status))
    ind = pd.DataFrame(rows, columns=["pillar", "indicator", "reference", "monitoring", "change", "amber", "red", "status"])
    ind.insert(0, "data_origin", M["data_origin"])
    pillars = pillar_status(ind); overall = overall_status(pillars)
    ci = bootstrap_ci(y, p, 1000, 42)
    ex = ind[ind.status.isin(["AMBER", "RED"])]
    summary = {"run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "data_origin": M["data_origin"], "labelling": M["labelling"],
               "model": {"name": name, "version": "1.0"}, "n_reference": len(ref), "n_monitoring": len(C), "threshold": thr,
               "overall_status": overall, "pillars": pillars, "baseline_checks": checks, "thresholds_sha256": sha(resolve_path(cfg, "config/monitoring.yaml")),
               "psi_counts": feat.psi_status.value_counts().to_dict(), "max_missing_pp": float(used.missing_change_pp.max()),
               "max_unseen": float(used.unseen_share.max()), "max_oor": float(used.out_of_range_share.max()),
               "expected_null_psi": P.expected_null_psi(Pm["n_bins"], len(ref), len(C)),
               "reference_metrics": a, "monitoring_metrics": b, "c_ci": {k: [round(ci[k]["low"], 4), round(ci[k]["high"], 4)] for k in ("roc_auc", "ks")},
               "exceptions": ex[["pillar", "indicator", "status"]].to_dict("records"), "unseen_detail": {r.feature: int(round(r.unseen_share * len(C))) for r in feat[feat.unseen_share > 0].itertuples()}, "indicators": ind.drop(columns="data_origin").to_dict("records")}
    summary["exec_sentence"] = (f"All {len(ind)} grouped indicators are GREEN; differences between B and C are consistent with sampling noise, as expected "
                                "for two random partitions of the same snapshot." if ex.empty else
                                f"{len(ex)} indicator(s) are AMBER/RED: " + "; ".join(f"{r.indicator} ({r.status})" for r in ex.itertuples()) + ".")
    feat.to_csv(out / "feature_drift.csv", index=False); bins.to_csv(out / "psi_bin_details.csv", index=False)
    pdr["segments"].to_csv(out / "prediction_segments.csv", index=False); perf.to_csv(out / "performance_comparison.csv", index=False)
    ind.to_csv(out / "monitoring_indicators.csv", index=False)
    (out / "monitoring_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    ind_r = ind.rename(columns={})
    (out / "monitoring_report.md").write_text(render_report(summary, feat, perf, pdr, ind_r))
    pd.set_option("display.width", 220)
    print("CHECKS", all(checks.values()), "| OVERALL", overall, pillars)
    print(feat.sort_values("psi", ascending=False).head(8)[["feature", "used_in_model", "psi", "psi_status", "std_mean_shift", "feature_status"]].round(4).to_string(index=False))
    print("psi counts", summary["psi_counts"], "| max miss pp", summary["max_missing_pp"], "unseen", summary["max_unseen"], "oor", round(summary["max_oor"], 4), "| null psi", round(summary["expected_null_psi"], 4))
    print(ind.drop(columns="data_origin").round(4).to_string(index=False)); print(pdr["segments"].round(4).to_string(index=False))
    print(perf[["indicator", "reference", "monitoring", "worsening_measure", "status"]].round(4).to_string(index=False)); print("C CI", summary["c_ci"], "| C cm", {k: b[k] for k in ("tp", "fp", "tn", "fn")}, "| B cm", {k: a[k] for k in ("tp", "fp", "tn", "fn")})


if __name__ == "__main__":
    main()

"""Stage 6: ONE-TIME evaluation of the frozen models on reference partition B. No tuning, no refitting.
Partition C is never loaded."""
import argparse, hashlib, json
import joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.metrics import roc_auc_score
from src.config import feature_columns, load_config, resolve_path
from src.data.splitting import load_partition
from src.logging_utils import get_logger
from src.models.evaluate import best_f1_threshold, calibration_summary, ks_threshold, rank_metrics, threshold_metrics
from src.models.scorecard import assign_segments, bootstrap_ci, build_scorecard, flatten, segment_table

log = get_logger("stage6")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main(force=False):
    cfg = load_config(); t = cfg["data"]["target"]; c = cfg["columns"]
    out, mon = resolve_path(cfg, "reports/model_performance"), resolve_path(cfg, "data/monitoring")
    guard = mon / "reference_scored.csv"
    if guard.exists() and not force:
        raise SystemExit("Reference holdout already evaluated once; refusing to re-run (use --force only for reproducibility checks).")
    meta = json.load(open(resolve_path(cfg, "models/model_metadata.json")))
    sel = json.load(open(out / "selection_decision.json"))
    names = {"xgb": meta["selected_model"], "lr": sel["best_lr"]}
    pipes = {f: joblib.load(resolve_path(cfg, f"models/{f}_v1.0.joblib")) for f in names}
    B = load_partition(cfg, "reference"); X, y = B[feature_columns(cfg)], B[t].values
    assert len(B) == 6000 and B[c["id"]].is_unique
    P = {f: pipes[f].predict_proba(X)[:, 1] for f in pipes}                 # the single evaluation pass on B

    oof = {f: pd.read_csv(out / "oof" / f"{names[f]}.csv") for f in names}  # development out-of-fold results
    thr = {"xgb": meta["decision_threshold"]["f1_optimal"], "lr": best_f1_threshold(oof["lr"].y, oof["lr"].p)}
    ks_dev = meta["decision_threshold"]["ks_optimal"]
    cuts = meta["risk_segment_cutoffs"]
    rng_seed = 42
    ci = {"xgb": bootstrap_ci(y, P["xgb"], 1000, rng_seed, other=P["lr"]), "lr": bootstrap_ci(y, P["lr"], 1000, rng_seed)}
    cfg_hash = sha(resolve_path(cfg, "config/config.yaml"))
    prov = {"raw_sha256": cfg["paths"]["raw_sha256"], "config_sha256": cfg_hash, "seed": rng_seed,
            "bootstrap": {"resamples": 1000, "method": "row bootstrap, percentile 95% CI"},
            "reference_ids_sha256": hashlib.sha256(",".join(map(str, sorted(B[c["id"]]))).encode()).hexdigest(),
            "partition_use_statement": "B is both the final holdout evaluation set and the PSI/baseline reference population "
                                       "(two uses of one partition). No model, feature, threshold or hyperparameter choice used B."}
    cards, dev_cmp = {}, {}
    for f in ("xgb", "lr"):
        d = oof[f]; dm = rank_metrics(d.y, d.p); dc = calibration_summary(d.y, d.p)
        dop = threshold_metrics(d.y, d.p, thr[f])
        dev_cmp[f] = {"roc_auc": dm["roc_auc"], "ks": dm["ks"], "pr_auc": dm["pr_auc"], "brier": dm["brier"],
                      "cal_slope": dc["cal_slope"], "cal_intercept": dc["cal_intercept"], "mean_predicted": dc["mean_predicted"],
                      "precision": dop["precision"], "recall": dop["recall"], "f1": dop["f1"], "specificity": dop["specificity"]}
        art = f"models/{f}_v1.0.joblib"
        model = {"name": names[f], "version": "1.0", "type": "XGBoost" if f == "xgb" else "Logistic Regression",
                 "role": "selected" if f == "xgb" else "comparison", "artifact": art, "artifact_sha256": sha(resolve_path(cfg, art)),
                 "excluded_features": meta["excluded_from_primary_model"]}
        ev = {"dataset": "reference_holdout_B", "partition": "reference", "data_origin": "actual_original"}
        extra = {"development_cv_reference": {"basis": "pooled development out-of-fold predictions, same threshold", **dev_cmp[f]},
                 "provenance": prov}
        if f == "xgb":
            p = P["xgb"]
            extra["risk_segments"] = {"cutoffs": cuts, "rule": meta["segment_rule"], "table": segment_table(y, p, cuts)}
            extra["diagnostics"] = {
                "ks_optimal_threshold_frozen_from_development": threshold_metrics(y, p, ks_dev),
                "ks_optimal_threshold_observed_on_B_informational_only": threshold_metrics(y, p, ks_threshold(y, p)),
                "paired_difference_vs_comparison_lr": {"d_roc_auc": float(roc_auc_score(y, p) - roc_auc_score(y, P["lr"])),
                                                       "ci": ci["xgb"]["d_roc_auc"], "d_ks_ci": ci["xgb"]["d_ks"]},
                "note": "Diagnostics only. No threshold was selected or changed using B."}
        cards[f] = build_scorecard(model, ev, y, P[f], thr[f],
                                   "frozen: F1-optimal on development out-of-fold scores" if f == "xgb"
                                   else "frozen: F1-optimal on development out-of-fold scores of this model", ci[f], extra)
        (out / f"scorecard_{names[f]}_v1.0_reference.json").write_text(json.dumps(cards[f], indent=2))
    rows = [flatten(cards["xgb"]), flatten(cards["lr"])]
    diag = cards["xgb"]["diagnostics"]["ks_optimal_threshold_frozen_from_development"]
    dcard = flatten(cards["xgb"]); dcard.update({k: diag[k] for k in ("threshold", "precision", "recall", "f1", "specificity", "tp", "fp", "tn", "fn")})
    dcard.update({"role": "diagnostic_ks_threshold", "threshold_source": "frozen development KS-optimal (diagnostic)"})
    rows.append(dcard); pd.DataFrame(rows).to_csv(out / "scorecards.csv", index=False)

    # ---- saved reference predictions (baseline for monitoring) --------------------------------------------------
    pred = pd.DataFrame({"ID": B[c["id"]], "partition": "reference", "predicted_probability": P["xgb"],
                         "risk_segment": assign_segments(P["xgb"], cuts), "predicted_class_at_threshold": (P["xgb"] >= thr["xgb"]).astype(int),
                         "actual_default": y, "model_name": names["xgb"], "model_version": "1.0", "comparison_lr_probability": P["lr"]})
    mon.mkdir(parents=True, exist_ok=True); pred.to_csv(guard, index=False)

    # ---- dev vs reference comparison + non-tuning investigation --------------------------------------------------
    cmp_rows = []
    for f in ("xgb", "lr"):
        r = cards[f]; rk, op, pq = r["ranking"], r["operating_point"], r["probability_quality"]
        for m, bval, lo, hi in (("roc_auc", rk["roc_auc"], *rk["roc_auc_ci95"]), ("ks", rk["ks"], *rk["ks_ci95"]), ("pr_auc", rk["pr_auc"], *rk["pr_auc_ci95"]),
                                ("brier", pq["brier"], np.nan, np.nan), ("cal_slope", pq["cal_slope"], np.nan, np.nan), ("cal_intercept", pq["cal_intercept"], np.nan, np.nan),
                                ("mean_predicted", pq["mean_predicted"], np.nan, np.nan), ("precision", op["precision"], np.nan, np.nan),
                                ("recall", op["recall"], np.nan, np.nan), ("f1", op["f1"], np.nan, np.nan), ("specificity", op["specificity"], np.nan, np.nan)):
            dv = dev_cmp[f][m]
            cmp_rows.append({"model": names[f], "metric": m, "development_oof": dv, "reference_B": bval, "difference": bval - dv,
                             "B_ci_low": lo, "B_ci_high": hi, "dev_inside_B_ci": (lo <= dv <= hi) if not np.isnan(lo) else None})
    cmp = pd.DataFrame(cmp_rows); cmp.to_csv(out / "dev_vs_reference_comparison.csv", index=False)

    d = oof["xgb"]; q = [.05, .25, .5, .75, .95]
    inv = {"default_rate": {"development": float(d.y.mean()), "reference": float(y.mean())},
           "score_quantiles": {"development_oof": d.p.quantile(q).round(4).tolist(), "reference": pd.Series(P["xgb"]).quantile(q).round(4).tolist()},
           "mean_pred_vs_observed_B": [float(P["xgb"].mean()), float(y.mean())],
           "auc_by_september_status_B": {k: float(roc_auc_score(y[m], P["xgb"][m])) for k, m in
                                        (("PAY_0<=0", (B.PAY_0 <= 0).values), ("PAY_0>=1", (B.PAY_0 >= 1).values))},
           "cross_partition_duplicate_rows_in_B": 10,
           "expected_auc_sd_at_n6000_bootstrap": ci["xgb"]["roc_auc"]["se"]}
    (out / "reference_investigation.json").write_text(json.dumps(inv, indent=2))
    cal_dec = pd.DataFrame({"p": P["xgb"], "y": y}); cal_dec["decile"] = pd.qcut(cal_dec.p, 10, labels=False, duplicates="drop")
    cal_dec.groupby("decile").agg(n=("y", "size"), mean_predicted=("p", "mean"), observed=("y", "mean")).to_csv(out / "reference_calibration_deciles.csv")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for f, col in (("xgb", "#c0504d"), ("lr", "#3b6ea5")):
        fpr, tpr, _ = roc_curve(y, P[f]); ax[0].plot(fpr, tpr, c=col, label=f"{names[f]} AUC {cards[f]['ranking']['roc_auc']:.3f}")
    ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].set(title="Reference B: ROC", xlabel="FPR", ylabel="TPR"); ax[0].legend(fontsize=7)
    g = pd.read_csv(out / "reference_calibration_deciles.csv"); ax[1].plot([0, .8], [0, .8], "k--", lw=.8); ax[1].plot(g.mean_predicted, g.observed, "o-", c="#c0504d")
    ax[1].set(title="Reference B: calibration (XGB deciles)", xlabel="Mean predicted PD", ylabel="Observed default rate")
    for k, col in ((0, "#3b6ea5"), (1, "#c0504d")): ax[2].hist(P["xgb"][y == k], bins=40, alpha=.6, color=col, density=True, label=["No default", "Default"][k])
    ax[2].axvline(thr["xgb"], c="k", ls="--", label=f"threshold {thr['xgb']:.3f}"); ax[2].set(title="Reference B: score distribution", xlabel="Predicted PD"); ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "figures" / "reference_holdout_evaluation.png", dpi=130); plt.close(fig)

    pd.set_option("display.width", 200)
    print(json.dumps({k: cards["xgb"][k] for k in ("ranking", "operating_point", "probability_quality")}, indent=1))
    print(json.dumps(cards["xgb"]["risk_segments"]["table"], indent=0)); print(json.dumps(cards["xgb"]["diagnostics"], indent=0)[:1800])
    print(json.dumps({k: cards["lr"][k] for k in ("ranking", "operating_point")}, indent=0)[:1400]); print(cmp[cmp.model == names["xgb"]].round(4).to_string(index=False))
    print(json.dumps(inv, indent=0)); print("LR thr", thr["lr"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true"); main(ap.parse_args().force)

"""Stage 5 runner: development-partition CV, ablations, selection, refit, persistence.
Reference (B) and monitoring (C) partitions are never loaded here."""
import datetime as dt, hashlib, json, platform
import joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, sklearn, xgboost
from sklearn.metrics import precision_recall_curve, roc_curve
from src.analytics.eda import load_eda_data
from src.config import feature_columns, load_config, resolve_path
from src.logging_utils import get_logger
from src.models.evaluate import (best_f1_threshold, calibration_summary, confusion_counts, ks_threshold,
                                 metrics_from_counts, rank_metrics, threshold_metrics)
from src.models.train import fit_pipeline, make_folds, make_spec, run_cv
from src.preprocessing.preprocessing import model_input_columns

log = get_logger("stage5")
ABLATIONS = {"no_pay0": {"drop_pay0": True}, "with_sex_marriage": {"include_sex_marriage": True},
             "no_engineered": {"engineered": False}, "edu_raw": {"education_grouping": "raw"},
             "edu_separate_undoc": {"education_grouping": "separate_undocumented"},
             "train_no_dup_extras": {"drop_dup_extras_in_train": True}}
RANK = ["roc_auc", "pr_auc", "ks", "brier"]


def cv_threshold_metrics(df):
    """Per fold, the F1-optimal threshold is chosen on the OTHER folds' out-of-fold scores, then applied."""
    cnt, thr = dict(tp=0, fp=0, tn=0, fn=0), []
    for k in sorted(df.fold.unique()):
        tr, va = df[df.fold != k], df[df.fold == k]
        thr.append(best_f1_threshold(tr.y, tr.p))
        for key, v in confusion_counts(va.y, va.p, thr[-1]).items():
            cnt[key] += v
    return {**metrics_from_counts(cnt), "threshold_mean": float(np.mean(thr))}


def fold_metrics(name, df, mask=None):
    d = df if mask is None else df[mask]
    return pd.DataFrame([{"experiment": name, "fold": k, **rank_metrics(g.y, g.p)} for k, g in d.groupby("fold")])


def summarize(spec, df, fm):
    row = {"experiment": spec["name"], "family": spec["family"], "weighting": spec["weighting"],
           "pay_encoding": spec["pay_encoding"] if spec["family"] == "lr" else "ordinal",
           "C_or_depth": spec["C"] if spec["family"] == "lr" else spec["max_depth"]}
    for m in RANK:
        row[f"{m}_mean"], row[f"{m}_sd"] = fm[m].mean(), fm[m].std(ddof=1)
    row.update(calibration_summary(df.y, df.p))
    row.update({f"thr_{k}": v for k, v in cv_threshold_metrics(df).items()})
    return row


def paired_delta(fm_a, fm_b):
    """Mean and SD of per-fold differences (a - b) on the same folds."""
    out = {}
    for m in RANK:
        d = fm_a.sort_values("fold")[m].values - fm_b.sort_values("fold")[m].values
        out[f"d_{m}"], out[f"d_{m}_sd"] = d.mean(), d.std(ddof=1)
    return out


def pick_best(grid, family):
    """Highest mean CV ROC-AUC; among variants within 0.001 prefer unweighted (keeps probabilities interpretable)."""
    sub = grid[grid.family == family]
    cand = sub[sub.roc_auc_mean >= sub.roc_auc_mean.max() - 0.001]
    pool = cand[cand.weighting == "none"] if (cand.weighting == "none").any() else cand
    return pool.sort_values("roc_auc_mean", ascending=False).iloc[0]


def main():
    cfg, seed = load_config(), 42
    dev, _ = load_eda_data(cfg)                                  # development partition only
    c = cfg["columns"]; t = cfg["data"]["target"]
    X, y = dev[feature_columns(cfg)].reset_index(drop=True), dev[t].values
    ids = dev[c["id"]].values
    groups = X.groupby(list(X.columns)).ngroup().values        # feature-identical records share a group
    folds = make_folds(y, groups, 5, seed)
    dup_extra, dup_inv = X.duplicated(keep="first").values, X.duplicated(keep=False).values
    out = resolve_path(cfg, "reports/model_performance"); oof_dir = out / "oof"; oof_dir.mkdir(parents=True, exist_ok=True)
    cache, specs = {}, {}

    def run(spec):
        specs[spec["name"]] = spec; p = oof_dir / f"{spec['name']}.csv"
        if p.exists():
            df = pd.read_csv(p)
        else:
            log.info("CV %s", spec["name"]); oof, fid = run_cv(spec, cfg, X, y, folds, dup_extra, seed)
            df = pd.DataFrame({"ID": ids, "fold": fid, "y": y, "p": oof}); df.to_csv(p, index=False)
        cache[spec["name"]] = df
        return df

    # ---- 1. grid: family x weighting x encoding x regularisation / depth ------------------------------
    grid_specs = [make_spec("lr", w, e, C) for e in ("ordinal", "categorical") for w in ("none", "balanced") for C in (0.01, 0.1, 1.0)]
    grid_specs += [make_spec("xgb", w, max_depth=d) for w in ("none", "balanced") for d in (3, 5)]
    fms, rows = {}, []
    for s in grid_specs:
        df = run(s); fms[s["name"]] = fold_metrics(s["name"], df); rows.append(summarize(s, df, fms[s["name"]]))
    grid = pd.DataFrame(rows); grid.to_csv(out / "model_comparison.csv", index=False)
    best = {f: pick_best(grid, f) for f in ("lr", "xgb")}

    # ---- 2. ablations on each family's best configuration ---------------------------------------------
    arows, base_fm = [], {}
    for f, b in best.items():
        base = specs[b.experiment]; base_fm[f] = fms[base["name"]]
        for key, ov in ABLATIONS.items():
            s = {**base, **ov, "name": f"{base['name']}__{key}"}; df = run(s)
            fm = fold_metrics(s["name"], df); fms[s["name"]] = fm
            arows.append({"family": f, "base": base["name"], "ablation": key, "roc_auc": fm.roc_auc.mean(), "pr_auc": fm.pr_auc.mean(),
                          "ks": fm.ks.mean(), "brier": fm.brier.mean(), **paired_delta(fm, base_fm[f])})
        m = fold_metrics(base["name"] + "__eval_excl_dup_rows", cache[base["name"]], mask=~dup_inv)   # evaluation without twins
        arows.append({"family": f, "base": base["name"], "ablation": "eval_excluding_dup_rows", "roc_auc": m.roc_auc.mean(),
                      "pr_auc": m.pr_auc.mean(), "ks": m.ks.mean(), "brier": m.brier.mean(), **paired_delta(m, base_fm[f])})
    abl = pd.DataFrame(arows); abl.to_csv(out / "ablation_results.csv", index=False)
    pd.concat(fms.values()).to_csv(out / "cv_fold_metrics.csv", index=False)

    # ---- 3. selection (rule fixed in Stage 2) ----------------------------------------------------------
    d = paired_delta(base_fm["xgb"], base_fm["lr"])
    checks = {"auc_gain_ge_0.005": d["d_roc_auc"] >= 0.005, "auc_gain_gt_1_paired_sd": d["d_roc_auc"] > d["d_roc_auc_sd"],
              "pr_auc_not_worse": d["d_pr_auc"] >= 0, "ks_not_worse": d["d_ks"] >= 0, "brier_not_worse": d["d_brier"] <= 0}
    sel_f = "xgb" if all(checks.values()) else "lr"
    sel_spec, sel_row = specs[best[sel_f].experiment], best[sel_f]
    log.info("selected %s", sel_spec["name"])

    # ---- 4. refit finalists on the full development partition, persist ------------------------------------
    mdir = resolve_path(cfg, "models"); mdir.mkdir(exist_ok=True)
    paths = {}
    for f, b in best.items():
        pipe = fit_pipeline(specs[b.experiment], cfg, X, y, seed); paths[f] = f"models/{f}_v1.0.joblib"
        joblib.dump(pipe, resolve_path(cfg, paths[f]))
    so = cache[sel_spec["name"]]
    final_thr = {"f1_optimal": best_f1_threshold(so.y, so.p), "ks_optimal": ks_threshold(so.y, so.p)}
    cutoffs = {"low_medium": float(so.p.quantile(0.5)), "medium_high": float(so.p.quantile(0.8))}
    fin = pd.DataFrame([{"model": best[f].experiment, "role": ("selected" if f == sel_f else "comparison"),
                         **{k: best[f][f"thr_{k}"] for k in ("precision", "recall", "f1", "specificity", "tp", "fp", "tn", "fn", "threshold_mean")}}
                        for f in best])
    fin.to_csv(out / "finalist_threshold_metrics.csv", index=False)
    dev_hash = hashlib.sha256(",".join(map(str, sorted(ids))).encode()).hexdigest()
    meta = {"model_version": "1.0", "selected_model": sel_spec["name"], "selected_family": sel_f, "artifact": paths[sel_f],
            "comparison_artifact": paths["xgb" if sel_f == "lr" else "lr"], "spec": sel_spec,
            "input_columns_required": feature_columns(cfg),
            "model_features_used": model_input_columns(sel_spec["drop_pay0"], sel_spec["engineered"], sel_spec["include_sex_marriage"], sel_f),
            "excluded_from_primary_model": cfg["model"]["excluded_features"],
            "decision_threshold": final_thr, "threshold_rule": "F1-optimal on pooled development out-of-fold scores",
            "risk_segment_cutoffs": cutoffs, "segment_rule": "50th and 80th percentile of development out-of-fold scores (rank-based tiers)",
            "cv": {"folds": 5, "scheme": "StratifiedGroupKFold (feature-identical groups kept together)", "seed": seed},
            "cv_summary": {k: float(sel_row[k]) for k in ("roc_auc_mean", "roc_auc_sd", "pr_auc_mean", "ks_mean", "brier_mean", "mean_predicted", "observed_rate", "cal_slope", "cal_intercept", "ece", "brier_skill")},
            "trained_on": {"partition": "development", "rows": int(len(X)), "ids_sha256": dev_hash},
            "reference_and_monitoring_partitions_used": False, "raw_sha256": cfg["paths"]["raw_sha256"],
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "xgboost": xgboost.__version__}}
    (mdir / "model_metadata.json").write_text(json.dumps(meta, indent=2))
    decision = {"selected": sel_spec["name"], "paired_xgb_minus_lr": d, "checks": {k: bool(v) for k, v in checks.items()},
                "best_lr": best["lr"].experiment, "best_xgb": best["xgb"].experiment,
                "duplicates_in_development": {"extra_rows": int(dup_extra.sum()), "rows_involved": int(dup_inv.sum())}}
    (out / "selection_decision.json").write_text(json.dumps(decision, indent=2, default=float))

    # ---- 5. figures ---------------------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for f, col in (("lr", "#3b6ea5"), ("xgb", "#c0504d")):
        df = cache[best[f].experiment]; fpr, tpr, _ = roc_curve(df.y, df.p); pr, rc, _ = precision_recall_curve(df.y, df.p)
        ax[0].plot(fpr, tpr, c=col, label=f"{best[f].experiment} (AUC {best[f].roc_auc_mean:.3f})"); ax[1].plot(rc, pr, c=col, label=f"PR-AUC {best[f].pr_auc_mean:.3f}")
    ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].set(title="Out-of-fold ROC (development)", xlabel="FPR", ylabel="TPR"); ax[0].legend(fontsize=7)
    ax[1].set(title="Out-of-fold precision-recall", xlabel="Recall", ylabel="Precision"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "figures" / "roc_pr_oof.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.5, 5)); ax.plot([0, .8], [0, .8], "k--", lw=.8)
    for (f, w), g in grid.groupby(["family", "weighting"]):
        r = g.sort_values("roc_auc_mean").iloc[-1]; df = cache[r.experiment]
        b = pd.qcut(df.p, 10, duplicates="drop"); gg = df.groupby(b, observed=True).agg(p=("p", "mean"), y=("y", "mean"))
        ax.plot(gg.p, gg.y, "o-", label=f"{r.experiment}")
    ax.set(title="Calibration (development out-of-fold)", xlabel="Mean predicted PD", ylabel="Observed default rate"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "figures" / "calibration_oof.png", dpi=130); plt.close(fig)

    # ---- 6. report ----------------------------------------------------------------------------------------
    pm = lambda r, m: f"{getattr(r, m + '_mean'):.4f} ± {getattr(r, m + '_sd'):.4f}"
    gt = pd.DataFrame([{"experiment": r.experiment, "ROC-AUC": pm(r, "roc_auc"), "PR-AUC": pm(r, "pr_auc"), "KS": pm(r, "ks"), "Brier": pm(r, "brier"),
                        "mean pred PD": f"{r.mean_predicted:.3f}", "cal slope": f"{r.cal_slope:.2f}", "ECE": f"{r.ece:.3f}"} for r in grid.itertuples()])
    at = abl.assign(**{k: abl[k].map("{:+.4f}".format) for k in ("d_roc_auc", "d_pr_auc", "d_ks", "d_brier")})[["family", "ablation", "roc_auc", "d_roc_auc", "d_roc_auc_sd", "d_pr_auc", "d_ks", "d_brier"]]
    at[["roc_auc", "d_roc_auc_sd"]] = at[["roc_auc", "d_roc_auc_sd"]].round(4)
    rep = ["# Model Development Report (Stage 5)", "",
           "Development partition only (18,000 rows); 5-fold StratifiedGroupKFold (feature-identical records kept together); seed 42. "
           "Reference (B) and monitoring (C) partitions were **not** used. Mean ± SD over folds.", "", "## Grid (all variants)", gt.to_markdown(index=False), "",
           "## Ablations (paired fold deltas vs each family's best configuration)", at.to_markdown(index=False), "",
           "## Finalist threshold metrics (threshold per fold chosen on other folds' out-of-fold scores, F1-optimal)",
           fin.round(4).to_markdown(index=False), "", "## Selection", f"Paired XGBoost − LR (per-fold): " + ", ".join(f"{k}={v:+.4f}" for k, v in d.items()),
           f"Checks: {decision['checks']}", f"**Selected: {sel_spec['name']}**", f"Final threshold: {final_thr}; segment cutoffs: {cutoffs}"]
    (out / "model_development_report.md").write_text("\n".join(rep))
    print((out / "model_development_report.md").read_text())


if __name__ == "__main__":
    main()

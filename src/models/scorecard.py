"""Model performance scorecard: reusable for the reference baseline and, later, monitoring cohorts."""
import datetime as dt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from src.models.evaluate import calibration_summary, ks_statistic, rank_metrics, threshold_metrics


def assign_segments(p, cutoffs):
    """Rank-based tiers from frozen cutoffs: Low < low_medium <= Medium < medium_high <= High."""
    p = np.asarray(p)
    return np.where(p >= cutoffs["medium_high"], "High", np.where(p >= cutoffs["low_medium"], "Medium", "Low"))


def bootstrap_ci(y, p, n_boot=1000, seed=42, other=None):
    """Percentile 95% CIs (ROC-AUC, KS, PR-AUC) from row bootstrap. With `other` scores, also the paired
    difference (p minus other) using the same resamples."""
    y, p = np.asarray(y), np.asarray(p)
    rng, n = np.random.default_rng(seed), len(y)
    out = {"roc_auc": [], "ks": [], "pr_auc": []}
    dd = {"d_roc_auc": [], "d_ks": []}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        yb = y[i]
        if yb.min() == yb.max():
            continue
        out["roc_auc"].append(roc_auc_score(yb, p[i])); out["ks"].append(ks_statistic(yb, p[i]))
        out["pr_auc"].append(average_precision_score(yb, p[i]))
        if other is not None:
            dd["d_roc_auc"].append(out["roc_auc"][-1] - roc_auc_score(yb, other[i]))
            dd["d_ks"].append(out["ks"][-1] - ks_statistic(yb, other[i]))
    res = {k: {"low": float(np.percentile(v, 2.5)), "high": float(np.percentile(v, 97.5)), "se": float(np.std(v, ddof=1))}
           for k, v in out.items()}
    if other is not None:
        res.update({k: {"mean": float(np.mean(v)), "low": float(np.percentile(v, 2.5)), "high": float(np.percentile(v, 97.5))}
                    for k, v in dd.items()})
    return res


def segment_table(y, p, cutoffs):
    seg = pd.Series(assign_segments(p, cutoffs))
    g = pd.DataFrame({"s": seg, "y": np.asarray(y)}).groupby("s").agg(n=("y", "size"), defaults=("y", "sum"))
    g = g.reindex(["Low", "Medium", "High"])
    g["share_of_customers"], g["default_rate"] = g.n / g.n.sum(), g.defaults / g.n
    g["share_of_defaults"] = g.defaults / g.defaults.sum()
    return g.reset_index().rename(columns={"s": "segment"}).to_dict("records")


def build_scorecard(model, evaluation, y, p, threshold, threshold_source, ci, extra=None):
    """Assemble one structured scorecard (JSON-serialisable dict).
    model/evaluation: identity dicts; ci: bootstrap_ci output; extra: additional sections."""
    y, p = np.asarray(y), np.asarray(p)
    rm, cal = rank_metrics(y, p), calibration_summary(y, p)
    op = threshold_metrics(y, p, threshold)
    card = {
        "scorecard_version": "1.0", "model": model,
        "evaluation": {**evaluation, "n_obs": int(len(y)), "n_defaults": int(y.sum()), "default_rate": float(y.mean()),
                       "evaluation_date_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
        "ranking": {"roc_auc": rm["roc_auc"], "roc_auc_ci95": [ci["roc_auc"]["low"], ci["roc_auc"]["high"]],
                    "gini": rm["gini"], "ks": rm["ks"], "ks_ci95": [ci["ks"]["low"], ci["ks"]["high"]],
                    "pr_auc": rm["pr_auc"], "pr_auc_ci95": [ci["pr_auc"]["low"], ci["pr_auc"]["high"]]},
        "operating_point": {"threshold": op["threshold"], "threshold_source": threshold_source,
                            "precision": op["precision"], "recall": op["recall"], "f1": op["f1"], "specificity": op["specificity"],
                            "flagged_share": (op["tp"] + op["fp"]) / len(y),
                            "confusion_matrix": {"tp": op["tp"], "fp": op["fp"], "tn": op["tn"], "fn": op["fn"]}},
        "probability_quality": {"brier": rm["brier"], **cal,
                                "note": "Calibration is reported, not assumed; see the evaluation report."},
    }
    card.update(extra or {})
    return card


def flatten(card):
    """One flat CSV row from a scorecard dict."""
    r = {"model_name": card["model"]["name"], "model_version": card["model"]["version"], "role": card["model"]["role"],
         "dataset": card["evaluation"]["dataset"], "data_origin": card["evaluation"]["data_origin"],
         "evaluation_date_utc": card["evaluation"]["evaluation_date_utc"], "n_obs": card["evaluation"]["n_obs"],
         "n_defaults": card["evaluation"]["n_defaults"], "default_rate": card["evaluation"]["default_rate"]}
    for k, v in card["ranking"].items():
        if k.endswith("_ci95"):
            r[k.replace("_ci95", "_ci_low")], r[k.replace("_ci95", "_ci_high")] = v
        else:
            r[k] = v
    op = card["operating_point"]
    r.update({k: op[k] for k in ("threshold", "threshold_source", "precision", "recall", "f1", "specificity", "flagged_share")})
    r.update({k: v for k, v in op["confusion_matrix"].items()})
    r.update(card["probability_quality"].copy())
    r.pop("note", None)
    return r

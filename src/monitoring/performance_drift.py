"""Labelled performance comparison: reference B versus monitoring C at the frozen threshold."""
import numpy as np
import pandas as pd
from src.models.evaluate import rank_metrics, threshold_metrics
from src.monitoring.thresholds import grade


def metric_set(y, p, threshold):
    r, t = rank_metrics(y, p), threshold_metrics(y, p, threshold)
    return {**{k: r[k] for k in ("roc_auc", "ks", "pr_auc", "brier")},
            **{k: t[k] for k in ("precision", "recall", "specificity", "f1", "tp", "fp", "tn", "fn")},
            "default_rate": float(np.mean(y)), "n_obs": int(len(y)), "mean_predicted": float(np.mean(p))}


def compare_performance(y_ref, p_ref, y_mon, p_mon, threshold, mcfg):
    """Return (metric table with statuses, reference metrics, monitoring metrics)."""
    cfg = mcfg["performance"]
    a, b = metric_set(y_ref, p_ref, threshold), metric_set(y_mon, p_mon, threshold)
    spec = [("roc_auc", a["roc_auc"] - b["roc_auc"], "drop", "roc_auc_drop"), ("ks", a["ks"] - b["ks"], "drop", "ks_drop"),
            ("pr_auc", a["pr_auc"] - b["pr_auc"], "drop", "pr_auc_drop"), ("brier", b["brier"] - a["brier"], "increase", "brier_increase"),
            ("precision", a["precision"] - b["precision"], "drop", "precision_drop"), ("recall", a["recall"] - b["recall"], "drop", "recall_drop"),
            ("default_rate", abs(b["default_rate"] - a["default_rate"]) * 100, "abs change (pp)", "default_rate_change_pp")]
    rows = [{"indicator": m, "reference": a[m], "monitoring": b[m], "signed_change": b[m] - a[m], "worsening_measure": w,
             "definition": d, "amber": cfg[k]["amber"], "red": cfg[k]["red"], "status": grade(w, **cfg[k])} for m, w, d, k in spec]
    return pd.DataFrame(rows), a, b

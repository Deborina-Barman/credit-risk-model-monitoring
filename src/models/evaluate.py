"""Metric functions (pure, no fitting of models)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve,
                             roc_auc_score, roc_curve)


def ks_statistic(y, p):
    """Max separation between cumulative score distributions of defaulters and non-defaulters."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def rank_metrics(y, p):
    """Threshold-free metrics."""
    auc = roc_auc_score(y, p)
    return {"roc_auc": float(auc), "gini": float(2 * auc - 1), "pr_auc": float(average_precision_score(y, p)),
            "ks": ks_statistic(y, p), "brier": float(brier_score_loss(y, p))}


def confusion_counts(y, p, thr):
    y, pred = np.asarray(y).astype(bool), np.asarray(p) >= thr
    return {"tp": int((y & pred).sum()), "fp": int((~y & pred).sum()),
            "tn": int((~y & ~pred).sum()), "fn": int((y & ~pred).sum())}


def metrics_from_counts(c):
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {**c, "precision": prec, "recall": rec, "specificity": tn / (tn + fp) if tn + fp else 0.0,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}


def threshold_metrics(y, p, thr):
    """Precision, recall, F1, specificity and confusion counts at a probability threshold."""
    return {"threshold": float(thr), **metrics_from_counts(confusion_counts(y, p, thr))}


def best_f1_threshold(y, p):
    """Threshold maximising F1 (chosen on development out-of-fold scores only)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(thr[int(np.argmax(f1))])


def ks_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[int(np.argmax(tpr - fpr))])


def calibration_summary(y, p, bins=10):
    """Mean predicted vs observed rate, calibration intercept/slope (logit scale), ECE, Brier skill."""
    y, p = np.asarray(y), np.asarray(p)
    q = np.clip(p, 1e-6, 1 - 1e-6)
    lg = np.log(q / (1 - q)).reshape(-1, 1)
    lr = LogisticRegression(penalty=None, max_iter=1000).fit(lg, y)
    b = pd.qcut(p, bins, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": p, "b": b}).groupby("b", observed=True).agg(n=("y", "size"), y=("y", "mean"), p=("p", "mean"))
    ece = float((g.n / g.n.sum() * (g.p - g.y).abs()).sum())
    brier, ref = brier_score_loss(y, p), brier_score_loss(y, np.full(len(y), y.mean()))
    return {"mean_predicted": float(p.mean()), "observed_rate": float(y.mean()), "cal_intercept": float(lr.intercept_[0]),
            "cal_slope": float(lr.coef_[0, 0]), "ece": ece, "brier_skill": float(1 - brier / ref)}

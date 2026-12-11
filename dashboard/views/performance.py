import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from sklearn.metrics import roc_curve
from dashboard import data as D, ui


def _roc(ref, name_x, name_l):
    fig, ax = plt.subplots(figsize=(4.6, 4))
    for col, lab, c in (("predicted_probability", name_x, ui.RED), ("comparison_lr_probability", name_l, ui.BLUE)):
        f, t, _ = roc_curve(ref.actual_default, ref[col]); ax.plot(f, t, c=c, label=lab)
    ax.plot([0, 1], [0, 1], "k--", lw=.8); ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC on reference holdout B"); ax.legend(fontsize=7); return fig


def _cm(cm, thr):
    fig, ax = plt.subplots(figsize=(4.2, 3.6)); m = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    ax.imshow(m, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{m[i, j]:,}", ha="center", va="center", color="white" if m[i, j] > m.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred no default", "Pred default"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Actual no default", "Actual default"])
    ax.set_title(f"Confusion matrix at frozen threshold {thr:.3f}"); return fig


def render():
    nm = D.model_names(); names = {"XGBoost (selected)": nm["selected"], "Logistic Regression (comparison)": nm["comparison"]}
    st.info("Results below are **actual** results from the 2005 dataset: development cross-validation (18,000 customers) and one-time evaluation on reference holdout B (6,000 customers). No simulated data.")
    choice = st.radio("Model", list(names), horizontal=True); name = names[choice]; card = D.scorecard(name)
    rk, op, pq, ev = card["ranking"], card["operating_point"], card["probability_quality"], card["evaluation"]
    st.caption(f"Evaluation dataset: {ev['dataset']} · n = {ev['n_obs']:,} · defaults = {ev['n_defaults']:,} ({ui.pct(ev['default_rate'], 2)}) · evaluated {ev['evaluation_date_utc'][:10]}")
    st.subheader("Ranking performance (threshold-free)")
    ui.kpis([("ROC-AUC", ui.num(rk["roc_auc"], 4), f"95% CI {rk['roc_auc_ci95'][0]:.3f} to {rk['roc_auc_ci95'][1]:.3f}"), ("Gini", ui.num(rk["gini"], 4), "2 x AUC - 1"),
             ("KS", ui.num(rk["ks"], 4), f"95% CI {rk['ks_ci95'][0]:.3f} to {rk['ks_ci95'][1]:.3f}"), ("PR-AUC", ui.num(rk["pr_auc"], 4), f"95% CI {rk['pr_auc_ci95'][0]:.3f} to {rk['pr_auc_ci95'][1]:.3f}"),
             ("Brier", ui.num(pq["brier"], 4), "Lower is better.")])
    st.subheader("Operating point (threshold frozen on development data)")
    ui.kpis([("Threshold", ui.num(op["threshold"], 3), op["threshold_source"]), ("Precision", ui.num(op["precision"], 3), "Share of flagged customers who defaulted."),
             ("Recall", ui.num(op["recall"], 3), "Share of defaulters caught."), ("F1", ui.num(op["f1"], 3), None), ("Specificity", ui.num(op["specificity"], 3), "Share of non-defaulters not flagged."),
             ("Flagged", ui.pct(op["flagged_share"]), "Share of customers flagged.")])
    ref = D.read_csv("data/monitoring/reference_scored.csv"); c1, c2 = st.columns(2)
    with c1: ui.show(_cm(op["confusion_matrix"], op["threshold"]))
    with c2: ui.show(_roc(ref, nm["selected"], nm["comparison"]))
    st.subheader("Calibration (reported, not assumed)")
    ui.kpis([("Mean predicted PD", ui.pct(pq["mean_predicted"], 2), None), ("Observed default rate", ui.pct(pq["observed_rate"], 2), None),
             ("Calibration intercept", ui.num(pq["cal_intercept"], 3), "Ideal 0"), ("Calibration slope", ui.num(pq["cal_slope"], 3), "Ideal 1; below 1 = slightly over-dispersed"),
             ("ECE", ui.num(pq["ece"], 3), None)])
    if name == nm["selected"]:
        cal = D.read_csv("reports/model_performance/reference_calibration_deciles.csv")
        fig, ax = plt.subplots(figsize=(4.6, 3.6)); ax.plot([0, .8], [0, .8], "k--", lw=.8); ax.plot(cal.mean_predicted, cal.observed, "o-", c=ui.RED)
        ax.set(xlabel="Mean predicted PD (decile)", ylabel="Observed default rate", title="Calibration by decile, holdout B"); ui.show(fig)
    st.subheader("Development cross-validation versus reference holdout")
    cmp = D.read_csv("reports/model_performance/dev_vs_reference_comparison.csv"); cmp = cmp[cmp.model == name].drop(columns="model")
    st.dataframe(cmp.round(4), hide_index=True, width="stretch")
    st.caption("`dev_inside_B_ci` = whether the development value lies inside B's 95% bootstrap interval (declared rule for a material difference).")
    with st.expander("Model selection evidence (development CV, 16 variants) and ablations"):
        grid = D.read_csv("reports/model_performance/model_comparison.csv")
        st.dataframe(grid[["experiment", "family", "weighting", "pay_encoding", "roc_auc_mean", "roc_auc_sd", "pr_auc_mean", "ks_mean", "brier_mean", "mean_predicted", "cal_slope"]].round(4), hide_index=True, width="stretch")
        st.dataframe(D.read_csv("reports/model_performance/ablation_results.csv").round(4), hide_index=True, width="stretch")
    st.download_button("Download scorecards (CSV)", D.read_csv("reports/model_performance/scorecards.csv").to_csv(index=False), "scorecards.csv", "text/csv")

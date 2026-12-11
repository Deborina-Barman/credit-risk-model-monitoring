import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from dashboard import data as D, ui


def render():
    s = D.read_json("reports/monitoring/monitoring_summary.json"); ind = D.read_csv("reports/monitoring/monitoring_indicators.csv")
    feat = D.read_csv("reports/monitoring/feature_drift.csv"); bins = D.read_csv("reports/monitoring/psi_bin_details.csv")
    st.warning(s["labelling"]); st.info(ui.NO_SIM)
    st.caption(f"Run (UTC): {s['run_utc']} · model {s['model']['name']} v{s['model']['version']} · B = {s['n_reference']:,} rows, C = {s['n_monitoring']:,} rows · data origin: `{s['data_origin']}`")
    ui.kpis([("Overall status", ui.status_text(s["overall_status"]), "Worst of the three pillars.")] + [(k.capitalize(), ui.status_text(v), None) for k, v in s["pillars"].items()])
    if s["exceptions"]:
        st.markdown("**Exceptions:** " + "; ".join(f"{e['pillar']} / {e['indicator']} ({e['status']})" for e in s["exceptions"]))
        if s.get("unseen_detail"):
            st.caption("Unseen-category rows (value never seen in B): " + ", ".join(f"{k}: {v}" for k, v in s["unseen_detail"].items()) + ". Sparse repayment-status codes; the strict threshold was fixed before C was scored.")
    t1, t2, t3, t4 = st.tabs(["Indicators", "Feature drift (PSI)", "Prediction drift", "Performance B vs C"])
    with t1:
        st.dataframe(ui.with_status_icons(ind.drop(columns="data_origin")).round(5), hide_index=True, width="stretch")
        st.caption("Thresholds are indicative internal limits set before C was scored (config/monitoring.yaml), not regulatory standards.")
    with t2:
        only = st.checkbox("Model-used features only", value=False)
        f = feat[feat.used_in_model] if only else feat
        f = f.sort_values("psi")
        fig, ax = plt.subplots(figsize=(7, max(3, 0.24 * len(f))))
        ax.barh(f.feature, f.psi, color=[{"GREEN": "#4c9f70", "AMBER": "#e0a030", "RED": ui.RED}.get(x, ui.GREY) for x in f.psi_status])
        ax.axvline(0.10, ls="--", c="#e0a030"); ax.axvline(0.25, ls="--", c=ui.RED); ax.set_xlim(0, 0.30)
        ax.set(xlabel=f"PSI (amber 0.10, red 0.25; expected noise floor ~{s['expected_null_psi']:.4f})", title="Feature-level PSI, C vs B"); ui.show(fig)
        st.dataframe(f.sort_values("psi", ascending=False)[["feature", "kind", "used_in_model", "psi", "psi_status", "missing_change_pp", "unseen_share", "out_of_range_share", "std_mean_shift"]].round(5), hide_index=True, width="stretch")
        pick = st.selectbox("Distribution comparison for feature", list(feat.feature))
        b = bins[bins.feature == pick]; x = np.arange(len(b)); fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.bar(x - .2, b.ref_prop, .4, label="Reference B", color=ui.BLUE); ax.bar(x + .2, b.mon_prop, .4, label="Holdout C", color=ui.RED)
        ax.set_xticks(x); ax.set_xticklabels(b.bin, rotation=60, fontsize=7); ax.set_ylabel("Share"); ax.legend(); ui.show(fig)
    with t3:
        seg = D.read_csv("reports/monitoring/prediction_segments.csv"); ref = D.read_csv("data/monitoring/reference_scored.csv"); mon = D.read_csv("data/monitoring/monitoring_scored.csv")
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(4.6, 3.4)); x = np.arange(3)
            ax.bar(x - .2, seg.ref_share, .4, label="B", color=ui.BLUE); ax.bar(x + .2, seg.mon_share, .4, label="C", color=ui.RED)
            ax.set_xticks(x); ax.set_xticklabels(seg.segment); ax.set_title("Predicted segment mix"); ax.legend(); ui.show(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(4.6, 3.4)); bb = np.linspace(0, 1, 41)
            ax.hist(ref.predicted_probability, bb, alpha=.6, density=True, label="B", color=ui.BLUE); ax.hist(mon.predicted_probability, bb, alpha=.6, density=True, label="C", color=ui.RED)
            ax.set_title("Predicted probability distribution"); ax.legend(); ui.show(fig)
        st.dataframe(ui.with_status_icons(ind[ind.pillar == "predictions"].drop(columns="data_origin")).round(5), hide_index=True, width="stretch")
    with t4:
        perf = D.read_csv("reports/monitoring/performance_comparison.csv")
        st.dataframe(ui.with_status_icons(perf.drop(columns="definition")).round(4), hide_index=True, width="stretch")
        st.caption(f"C bootstrap 95% CI: ROC-AUC {s['c_ci']['roc_auc']}, KS {s['c_ci']['ks']} (context only). Confusion counts at the frozen threshold: "
                   f"B {{tp {s['reference_metrics']['tp']}, fp {s['reference_metrics']['fp']}, tn {s['reference_metrics']['tn']}, fn {s['reference_metrics']['fn']}}}; "
                   f"C {{tp {s['monitoring_metrics']['tp']}, fp {s['monitoring_metrics']['fp']}, tn {s['monitoring_metrics']['tn']}, fn {s['monitoring_metrics']['fn']}}}.")
    with st.expander("Investigation guidance (from the monitoring report)"):
        st.markdown("AMBER: investigate data pipeline, drill into flagged features, report to the model owner. RED: escalate to model risk / validation. "
                    "A threshold breach never triggers automatic retraining; establish cause, materiality and effect on labelled performance first.")

import matplotlib.pyplot as plt
import streamlit as st
from dashboard import data as D, ui


def render():
    names = D.model_names(); card = D.scorecard(names["selected"]); mon = D.read_json("reports/monitoring/monitoring_summary.json")
    st.info(ui.BASIS)
    n = int(D.sql_result("q01_total_customers").iloc[0, 0]); rate = float(D.sql_result("q03_overall_default_rate").iloc[0, 0])
    hi = D.sql_result("q08_high_risk_percentage").iloc[0]
    st.subheader("Key indicators")
    ui.kpis([("Customers (2005 dataset)", f"{n:,}", "All customers in the dataset (actual outcomes)."),
             ("Actual default rate", ui.pct(rate, 2), "Observed next-month default across all customers."),
             ("ROC-AUC (holdout B)", ui.num(card["ranking"]["roc_auc"], 3), f"95% CI {card['ranking']['roc_auc_ci95'][0]:.3f} to {card['ranking']['roc_auc_ci95'][1]:.3f}"),
             ("KS statistic (holdout B)", ui.num(card["ranking"]["ks"], 3), f"95% CI {card['ranking']['ks_ci95'][0]:.3f} to {card['ranking']['ks_ci95'][1]:.3f}"),
             ("High-risk share (scored)", f"{hi.high_risk_pct:.1f}%", f"{int(hi.high_risk_customers):,} of {int(hi.scored_customers):,} out-of-sample scored customers (predicted tier, not actual default).")])
    ui.kpis([("Model", f"{names['selected']}", "Frozen model; not retrained after selection."),
             ("Monitoring status (holdout comparison)", ui.status_text(mon["overall_status"]), "Worst of three pillars; random-holdout comparison, not production."),
             ("Pillars", " · ".join(f"{k}: {ui.ICON[v]}" for k, v in mon["pillars"].items()), None),
             ("Operating threshold", ui.num(card["operating_point"]["threshold"], 3), card["operating_point"]["threshold_source"])], cols=4)
    st.warning(ui.HOLDOUT)
    left, right = st.columns(2)
    seg = D.sql_result("q09_default_concentration_by_segment")
    with left:
        st.markdown("**Actual default rate by predicted risk segment** (12,000 out-of-sample scored customers)")
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ax.bar(seg.risk_segment, seg.actual_default_rate, color=[ui.SEG_COLOR[s] for s in seg.risk_segment],
               yerr=[seg.actual_default_rate - seg.actual_default_rate_ci_low, seg.actual_default_rate_ci_high - seg.actual_default_rate], capsize=4)
        ax.axhline(rate, ls="--", c=ui.GREY); ax.set_ylabel("Actual default rate"); ui.show(fig)
    with right:
        st.markdown("**Where actual defaults sit**")
        t = seg[["risk_segment", "customers", "share_of_customers", "share_of_defaults", "actual_default_rate", "lift"]].copy()
        for c in ("share_of_customers", "share_of_defaults", "actual_default_rate"):
            t[c] = t[c].map(ui.pct)
        t["lift"] = t["lift"].map(lambda x: f"{x:.2f}x")
        st.dataframe(t, hide_index=True, width="stretch")
        st.caption("Predicted segments are model output; default rates and shares of defaults are observed outcomes.")
    st.subheader("Scope and data lineage")
    st.dataframe({"Area": ["Portfolio descriptives", "Model development", "Final holdout evaluation (B)", "Monitoring comparison (B vs C)", "Risk analytics / SQL"],
                  "Population": ["30,000 customers", "18,000 development customers (CV)", "6,000 reference customers", "6,000 holdout customers vs reference", "12,000 out-of-sample scored customers"],
                  "Data origin": ["actual_original", "actual_original", "actual_original", "holdout_comparison", "actual_original (model-scored)"]}, hide_index=True, width="stretch")
    st.info(ui.NO_SIM)

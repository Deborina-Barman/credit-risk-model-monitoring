import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from dashboard import data as D, ui


def render():
    st.info("Risk analytics on the **2005 dataset**. Predicted risk (model tiers) is separate from actual default. Credit limits are granted lines, not exposure; no losses or exposure are estimated.")
    seg, prof = D.sql_result("q09_default_concentration_by_segment"), D.sql_result("b01_segment_profile")
    gains, hv = D.sql_result("b03_decile_gains"), D.sql_result("b04_high_risk_vs_rest")
    cols = st.columns(3)
    for c, r in zip(cols, seg.itertuples()):
        c.metric(f"{r.risk_segment} tier", f"{r.customers:,} customers", f"actual default {ui.pct(r.actual_default_rate)} · {ui.pct(r.share_of_defaults)} of defaults", delta_color="off")
    t1, t2, t3, t4 = st.tabs(["Segments & concentration", "Segment profiles", "High-risk characteristics", "Portfolio patterns (all 30,000)"])
    with t1:
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(5, 3.6)); x = np.arange(3)
            ax.bar(x - .2, seg.mean_predicted_pd, .4, label="Mean PREDICTED PD", color="#8da0cb"); ax.bar(x + .2, seg.actual_default_rate, .4, label="ACTUAL default rate", color="#fc8d62")
            ax.set_xticks(x); ax.set_xticklabels(seg.risk_segment); ax.legend(fontsize=8); ax.set_title("Predicted vs actual by segment"); ui.show(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(5, 3.6)); ax.plot(np.r_[0, gains.cum_share_of_customers], np.r_[0, gains.cum_share_of_defaults], "o-", c=ui.RED, label="Model deciles")
            ax.plot([0, 1], [0, 1], "k--", lw=.8, label="No discrimination"); ax.set(xlabel="Share of customers (highest predicted PD first)", ylabel="Share of actual defaults", title="Cumulative gains"); ax.legend(fontsize=8); ui.show(fig)
        t = seg.copy()
        for c in ("share_of_customers", "share_of_defaults", "actual_default_rate", "mean_predicted_pd"):
            t[c] = t[c].map(ui.pct)
        st.dataframe(t[["risk_segment", "customers", "defaults", "share_of_customers", "share_of_defaults", "actual_default_rate", "mean_predicted_pd", "lift"]].round(3), hide_index=True, width="stretch")
        st.dataframe(D.sql_result("b02_segment_by_partition").round(4), hide_index=True, width="stretch"); st.caption("Consistency check between reference B and holdout C.")
    with t2:
        st.dataframe(prof.round(3), hide_index=True, width="stretch")
        st.dataframe(D.sql_result("b01b_segment_medians").round(3), hide_index=True, width="stretch")
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
        for a, (c, tt) in zip(ax, (("avg_credit_limit", "Average credit limit (NT$)"), ("pct_late_in_sep", "% late in September"), ("pct_zero_payment_sep", "% paid nothing in September"))):
            a.bar(prof.risk_segment, prof[c], color=[ui.SEG_COLOR[s] for s in prof.risk_segment]); a.set_title(tt, fontsize=9)
        ui.show(fig)
    with t3:
        st.dataframe(hv.round(3), hide_index=True, width="stretch")
        keys = ["pct_late_in_sep", "pct_over_limit", "pct_zero_payment_sep", "pct_limit_up_to_50k", "pct_age_up_to_25"]; h = hv.set_index("grp")
        fig, ax = plt.subplots(figsize=(7, 3.4)); x = np.arange(len(keys))
        ax.bar(x - .2, h.loc["High", keys], .4, label="High tier", color=ui.RED); ax.bar(x + .2, h.loc["Not High", keys], .4, label="All other scored", color="#8da0cb")
        ax.set_xticks(x); ax.set_xticklabels(["late in Sep", "over limit", "paid nothing", "limit <= 50k", "age <= 25"]); ax.set_ylabel("% of customers"); ax.legend(); ui.show(fig)
        with st.expander("Subgroup context (descriptive associations only)"):
            st.dataframe(D.sql_result("b06_subgroup_context").round(3), hide_index=True, width="stretch")
            st.caption("SEX and MARRIAGE are not model inputs. Differences are associations, not evidence about causes or fairness of decisions.")
    with t4:
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
        for a, (q, x, tt) in zip(ax, (("q04_default_by_limit_segment", "limit_segment", "Credit limit (NT$)"), ("q05_default_by_age_group", "age_group", "Age group"), ("q06_default_by_repayment_status", "september_status", "September status"))):
            d = D.sql_result(q); a.bar(d[x].astype(str), d.default_rate, color=ui.BLUE, yerr=[d.default_rate - d.default_rate_ci_low, d.default_rate_ci_high - d.default_rate], capsize=3)
            a.set_title(f"Actual default rate by {tt}", fontsize=9); a.tick_params(axis="x", rotation=30)
        ui.show(fig)
    st.markdown("Read the full narrative in `reports/risk_analytics/risk_analytics_report.md`.")

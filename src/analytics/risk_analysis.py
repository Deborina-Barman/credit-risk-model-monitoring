"""Risk analytics on the frozen model's predicted segments (2005 UCI dataset; descriptive, not production)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.database.sql_queries import QUERIES, fetch
from src.preprocessing.preprocessing import wilson_interval

BANNER = ("**Basis: the 2005 UCI Default of Credit Card Clients dataset (Taiwan). Educational portfolio project, not production banking work. "
          "Predicted risk (model score and tiers) is kept separate from actual default (observed next-month outcome). Credit limits are granted lines, "
          "not exposure; no losses, exposure or provisions are estimated.**")
COL = {"Low": "#4c9f70", "Medium": "#e0a030", "High": "#c0504d"}
SEG = ["Low", "Medium", "High"]


def add_ci(df, n_col, k_col, rate_col="default_rate"):
    """Add 95% Wilson interval columns for an observed rate."""
    out = df.copy()
    ci = [wilson_interval(k, n) for k, n in zip(out[k_col], out[n_col])]
    out[rate_col + "_ci_low"], out[rate_col + "_ci_high"] = [c[0] for c in ci], [c[1] for c in ci]
    return out


def collect(conn):
    """Run every named query; add confidence intervals where defaults are counted."""
    R = {k: fetch(conn, k) for k in QUERIES}
    for k, n, d, r in (("q04_default_by_limit_segment", "customers", "defaults", "default_rate"),
                       ("q05_default_by_age_group", "customers", "defaults", "default_rate"),
                       ("q06_default_by_repayment_status", "customers", "defaults", "default_rate"),
                       ("q09_default_concentration_by_segment", "customers", "defaults", "actual_default_rate")):
        R[k] = add_ci(R[k], n, d, r)
    return R


def medians(conn):
    d = pd.read_sql_query("SELECT risk_segment, LIMIT_BAL, AGE, months_delinquent, utilisation_sep FROM v_scored", conn)
    m = d.groupby("risk_segment")[["LIMIT_BAL", "AGE", "months_delinquent", "utilisation_sep"]].median().reindex(SEG)
    return m.rename(columns=lambda c: "median_" + c.lower()).reset_index()


def _bar_ci(ax, df, x, y, lo, hi, title, color="#3b6ea5"):
    ax.bar(df[x].astype(str), df[y], color=color, yerr=[df[y] - df[lo], df[hi] - df[y]], capsize=3)
    ax.set_title(title, fontsize=10); ax.tick_params(axis="x", rotation=30)


def make_figures(R, fig_dir):
    from pathlib import Path
    fig_dir = Path(fig_dir); fig_dir.mkdir(parents=True, exist_ok=True)
    s, base = R["q09_default_concentration_by_segment"], R["q03_overall_default_rate"].default_rate[0]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(s.risk_segment, s.actual_default_rate, color=[COL[x] for x in s.risk_segment],
              yerr=[s.actual_default_rate - s.actual_default_rate_ci_low, s.actual_default_rate_ci_high - s.actual_default_rate], capsize=4)
    ax[0].axhline(base, ls="--", c="grey", label=f"overall (all 30,000): {base:.1%}"); ax[0].legend(fontsize=8)
    ax[0].set(title="ACTUAL default rate by predicted segment (12,000 scored)", ylabel="Actual default rate")
    w = 0.38; x = np.arange(3)
    ax[1].bar(x - w / 2, s.mean_predicted_pd, w, label="Mean PREDICTED PD", color="#8da0cb"); ax[1].bar(x + w / 2, s.actual_default_rate, w, label="ACTUAL default rate", color="#fc8d62")
    ax[1].set_xticks(x); ax[1].set_xticklabels(s.risk_segment); ax[1].legend(fontsize=8); ax[1].set_title("Predicted vs actual by segment", fontsize=10)
    fig.tight_layout(); fig.savefig(fig_dir / "segment_default_rates.png", dpi=130); plt.close(fig)

    g = R["b03_decile_gains"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4)); w = 0.38
    ax[0].bar(x - w / 2, s.share_of_customers, w, label="Share of customers", color="#8da0cb"); ax[0].bar(x + w / 2, s.share_of_defaults, w, label="Share of actual defaults", color="#c0504d")
    ax[0].set_xticks(x); ax[0].set_xticklabels(s.risk_segment); ax[0].legend(fontsize=8); ax[0].set_title("Risk concentration by predicted segment", fontsize=10)
    ax[1].plot(np.r_[0, g.cum_share_of_customers], np.r_[0, g.cum_share_of_defaults], "o-", c="#c0504d", label="Model (deciles of predicted PD)")
    ax[1].plot([0, 1], [0, 1], "k--", lw=.8, label="No discrimination"); ax[1].legend(fontsize=8)
    ax[1].set(title="Cumulative gains (actual defaults captured)", xlabel="Share of customers (highest predicted PD first)", ylabel="Share of actual defaults")
    fig.tight_layout(); fig.savefig(fig_dir / "risk_concentration.png", dpi=130); plt.close(fig)

    p = R["b01_segment_profile"]
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    for a, (c, t) in zip(ax.ravel(), (("avg_credit_limit", "Average credit limit (NT$)"), ("pct_late_in_sep", "% late in September (status >= 1)"),
                                       ("avg_months_delinquent", "Avg delinquent months (of 6)"), ("pct_zero_payment_sep", "% paying nothing in September (bill > 0)"))):
        a.bar(p.risk_segment, p[c], color=[COL[x] for x in p.risk_segment]); a.set_title(t, fontsize=10)
    fig.suptitle("Behaviour by PREDICTED segment (2005 dataset)", fontsize=11); fig.tight_layout(); fig.savefig(fig_dir / "segment_profiles.png", dpi=130); plt.close(fig)

    h = R["b04_high_risk_vs_rest"].set_index("grp")
    cols = ["pct_late_in_sep", "pct_over_limit", "pct_zero_payment_sep", "pct_limit_up_to_50k", "pct_age_up_to_25"]
    fig, ax = plt.subplots(figsize=(8, 4)); x2 = np.arange(len(cols))
    ax.bar(x2 - w / 2, h.loc["High", cols], w, label="High segment", color=COL["High"]); ax.bar(x2 + w / 2, h.loc["Not High", cols], w, label="All other scored", color="#8da0cb")
    ax.set_xticks(x2); ax.set_xticklabels(["late in Sep", "over limit", "paid nothing Sep", "limit <= 50k", "age <= 25"]); ax.set_ylabel("% of customers"); ax.legend(); ax.set_title("High-risk customer characteristics", fontsize=10)
    fig.tight_layout(); fig.savefig(fig_dir / "high_risk_characteristics.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    _bar_ci(ax[0], R["q04_default_by_limit_segment"], "limit_segment", "default_rate", "default_rate_ci_low", "default_rate_ci_high", "Actual default by credit limit (all 30,000)")
    _bar_ci(ax[1], R["q05_default_by_age_group"], "age_group", "default_rate", "default_rate_ci_low", "default_rate_ci_high", "Actual default by age group")
    _bar_ci(ax[2], R["q06_default_by_repayment_status"], "september_status", "default_rate", "default_rate_ci_low", "default_rate_ci_high", "Actual default by September status")
    for a in ax: a.axhline(base, ls="--", c="grey")
    fig.tight_layout(); fig.savefig(fig_dir / "portfolio_default_patterns.png", dpi=130); plt.close(fig)
    return sorted(p.name for p in fig_dir.glob("*.png"))


def render_report(R, med, meta):
    pc = lambda v, d=1: f"{v * 100:.{d}f}%"
    n, d, r = int(R["q01_total_customers"].iloc[0, 0]), int(R["q02_total_defaults"].iloc[0, 0]), float(R["q03_overall_default_rate"].iloc[0, 0])
    lim, age, st = R["q04_default_by_limit_segment"], R["q05_default_by_age_group"], R["q06_default_by_repayment_status"]
    seg = R["q09_default_concentration_by_segment"].set_index("risk_segment"); prof = R["b01_segment_profile"].set_index("risk_segment")
    gains = R["b03_decile_gains"].set_index("decile"); hv = R["b04_high_risk_vs_rest"].set_index("grp"); part = R["b02_segment_by_partition"]
    mx = lambda df, c: df.loc[df[c].idxmax()]; mn = lambda df, c: df.loc[df[c].idxmin()]
    pw = part.pivot(index="risk_segment", columns="partition", values="actual_default_rate").reindex(SEG)
    gap = float((pw["reference"] - pw["monitoring"]).abs().max())
    hi, lo = seg.loc["High"], seg.loc["Low"]
    top1, top2 = gains.loc[1, "cum_share_of_defaults"], gains.loc[2, "cum_share_of_defaults"]
    L = ["# Banking Risk Analytics Report (Stage 8)", "", BANNER, "",
         f"Model: {meta['model']} v{meta['version']} (frozen; not retrained). Frozen thresholds: tiers Low < {meta['cutoffs']['low_medium']:.3f} ≤ Medium < {meta['cutoffs']['medium_high']:.3f} ≤ High "
         "(rank-based tiers: the 50th and 80th percentiles of development out-of-fold scores).", "",
         "**Populations.** Section 1 uses all 30,000 customers (actual outcomes only). Sections 2-4 use the 12,000 customers in partitions B and C, "
         "the only customers with saved out-of-sample scores. C is a random holdout, not a later period.", "",
         "## 1. Portfolio default patterns (actual, all customers)",
         f"{n:,} customers, {d:,} defaults next month: an overall default rate of {pc(r, 2)}.", "",
         "| Credit limit (NT$) | Customers | Default rate |", "|---|---|---|", *[f"| {x.limit_segment} | {x.customers:,} | {pc(x.default_rate)} |" for x in lim.itertuples()], "",
         "| Age group | Customers | Default rate |", "|---|---|---|", *[f"| {x.age_group} | {x.customers:,} | {pc(x.default_rate)} |" for x in age.itertuples()], "",
         "| September status | Customers | Default rate |", "|---|---|---|", *[f"| {x.september_status} | {x.customers:,} | {pc(x.default_rate)} |" for x in st.itertuples()], "",
         f"Default is highest for credit limits {mx(lim, 'default_rate').limit_segment} ({pc(mx(lim, 'default_rate').default_rate)}) and lowest for {mn(lim, 'default_rate').limit_segment} "
         f"({pc(mn(lim, 'default_rate').default_rate)}); by age it is highest for {mx(age, 'default_rate').age_group} ({pc(mx(age, 'default_rate').default_rate)}) and lowest for "
         f"{mn(age, 'default_rate').age_group} ({pc(mn(age, 'default_rate').default_rate)}). Repayment status separates customers most sharply "
         f"({pc(st.set_index('september_status').default_rate.iloc[:6].min())} to {pc(st.default_rate.max())} across statuses). Groups with few customers (e.g. status 3+) have wide intervals (see CSV).", "",
         "## 2. Predicted risk segments versus actual default (12,000 scored customers)",
         "| Segment | Customers | Share of customers | Mean predicted PD | Actual default rate | Share of all actual defaults | Lift |", "|---|---|---|---|---|---|---|",
         *[f"| {s} | {int(seg.loc[s, 'customers']):,} | {pc(seg.loc[s, 'share_of_customers'])} | {pc(seg.loc[s, 'mean_predicted_pd'])} | {pc(seg.loc[s, 'actual_default_rate'])} | {pc(seg.loc[s, 'share_of_defaults'])} | {seg.loc[s, 'lift']:.2f}x |" for s in SEG], "",
         f"The High tier is {pc(hi.share_of_customers)} of scored customers but holds {pc(hi.share_of_defaults)} of actual defaults (lift {hi.lift:.1f}x); the Low tier is "
         f"{pc(lo.share_of_customers)} of customers and {pc(lo.share_of_defaults)} of defaults. By decile, the top 10% of customers by predicted PD capture {pc(top1)} of actual defaults and the top 20% capture {pc(top2)}. "
         f"Tier default rates are similar in B and C (largest gap {gap * 100:.1f} percentage points), so the pattern is not specific to one partition. High-risk customers are {R['q08_high_risk_percentage'].high_risk_pct[0]:.1f}% of scored customers. "
         "Mean predicted PD tracks the actual rate within each tier, but predicted PD is a model score and not a measured loss probability.", "",
         "## 3. Segment profiles (repayment behaviour and credit lines)",
         prof[["customers", "avg_credit_limit", "avg_age", "pct_late_in_sep", "avg_months_delinquent", "pct_over_limit", "avg_utilisation_sep", "pct_zero_payment_sep"]].reset_index().to_markdown(index=False, floatfmt=".2f"), "",
         med.to_markdown(index=False, floatfmt=".2f"), "",
         f"Credit limits fall as predicted risk rises (average NT$ {prof.loc['Low', 'avg_credit_limit']:,.0f} in Low vs NT$ {prof.loc['High', 'avg_credit_limit']:,.0f} in High). "
         f"{prof.loc['High', 'pct_late_in_sep']:.1f}% of High-tier customers were late in September versus {prof.loc['Low', 'pct_late_in_sep']:.1f}% in Low.", "",
         "## 4. High-risk customer characteristics (High vs all other scored customers)",
         hv.reset_index().to_markdown(index=False, floatfmt=".2f"), "",
         f"Compared with other scored customers, High-tier customers are more often late in September ({hv.loc['High', 'pct_late_in_sep']:.1f}% vs {hv.loc['Not High', 'pct_late_in_sep']:.1f}%), "
         f"more often over their limit ({hv.loc['High', 'pct_over_limit']:.1f}% vs {hv.loc['Not High', 'pct_over_limit']:.1f}%), and more often paid nothing in September "
         f"({hv.loc['High', 'pct_zero_payment_sep']:.1f}% vs {hv.loc['Not High', 'pct_zero_payment_sep']:.1f}%). These are associations in this dataset, not causes.", "",
         "## 5. Monitoring indicator summary (holdout comparison, not production)",
         R["q10_monitoring_indicator_summary"].to_markdown(index=False), "",
         "## 6. What the results mean",
         "- Behaviour dominates: recent repayment status, number of late months and payment of the September bill separate risk far more than balances or demographics (see Stage 4 single-variable AUC).",
         f"- Risk is concentrated: roughly one in five scored customers (High tier) accounts for about {pc(hi.share_of_defaults, 0)} of actual defaults, while the Low tier holds about half of customers but about {pc(lo.share_of_defaults, 0)} of defaults.",
         f"- Lower credit limits ({pc(lim.default_rate.iloc[0])} default at {lim.limit_segment.iloc[0]}) and the youngest and oldest age groups ({pc(age.default_rate.iloc[0])} at {age.age_group.iloc[0]}, {pc(age.default_rate.iloc[-1])} at {age.age_group.iloc[-1]}) show higher observed default (a U-shape by age). Average age is almost identical across tiers ({prof.avg_age.min():.1f} to {prof.avg_age.max():.1f}), so the tiers do not separate customers by age on average; they separate them by repayment behaviour and credit limit.", "",
         "## 7. What a hypothetical risk analytics team could investigate",
         "- Early-warning rules for customers one to two months late and for those paying nothing against a positive bill; check lead time versus the one-month outcome window.",
         "- Whether the Medium tier (between Low and High) contains customers moving towards High, and whether tier migration over several months would add information (not testable here: single snapshot).",
         "- Why lower credit limits default more: past underwriting, product type or customer mix; limits are issuer decisions and may reflect earlier risk views.",
         "- The age pattern and the SEX/MARRIAGE/EDUCATION context tables for proxy effects and subgroup error rates, with governance review; no fairness conclusion is drawn here.",
         "- Review thresholds against capacity and cost trade-offs using the business's own cost data (none exists in this dataset).", "",
         "## 8. Limitations",
         "- Single 2005 snapshot from Taiwan; no time dimension, no production banking experience is implied, and the findings may not transfer to other portfolios or periods.",
         "- Tiers are rank-based; predicted PD is not claimed to be a calibrated loss probability (only the Stage 6 checks exist).",
         "- Credit limits are lines granted, not outstanding exposure; no exposure at default, loss given default, losses or provisions are estimated.",
         "- Only 12,000 customers have out-of-sample scores; development customers are excluded from model-based tables to avoid in-sample optimism.",
         "- Observed group differences (including SEX, MARRIAGE, age) are descriptive associations and not evidence about causes or about the fairness of decisions.",
         "- Small groups have wide uncertainty; the default definition and exact prediction time are not documented by UCI."]
    return "\n".join(L)

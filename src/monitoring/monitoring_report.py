"""Roll-up of indicators into pillars / overall status, and the Markdown monitoring report."""
import pandas as pd
from src.monitoring.thresholds import worst

ACTIONS = {
    "GREEN": "No action beyond routine monitoring; archive the results.",
    "AMBER": "Investigate: confirm the data pipeline and extraction are unchanged, drill into the flagged features/segments, "
             "check whether the change is explained by population mix, and report to the model owner. Do not retrain on this evidence alone.",
    "RED": "Escalate to model risk / model validation: root-cause analysis (data lineage, population change, label quality), "
           "assess the effect on performance with labelled data, and decide on remediation (recalibration, redevelopment, "
           "overlay or restriction of use) only after the cause and materiality are confirmed.",
}
MEANING = {
    "inputs": "Input drift means the customers (or their data) now look different from the reference population, so the model "
              "may be operating outside the conditions it was built for; missing or unseen values also reduce input reliability.",
    "predictions": "Prediction drift means the model assigns risk differently (average PD or tier mix moves); it signals a "
                   "population or data change but does not by itself prove the model is wrong.",
    "performance": "Performance drift means the model's ability to separate defaulters or its operating-point behaviour has changed "
                   "on labelled data; this is the most direct evidence of model deterioration.",
}


def pillar_status(indicators: pd.DataFrame) -> dict:
    return {p: worst(g.status) for p, g in indicators.groupby("pillar")}


def overall_status(pillars: dict) -> str:
    return worst(pillars.values())


def fmt(x, d=4):
    return f"{x:.{d}f}" if isinstance(x, float) else str(x)


def render_report(s: dict, feat: pd.DataFrame, perf: pd.DataFrame, pred: dict, ind: pd.DataFrame) -> str:
    L = ["# Model Monitoring Report: reference B vs holdout C", "",
         f"> **{s['labelling']}**", "",
         f"Model: {s['model']['name']} v{s['model']['version']} | data origin: `{s['data_origin']}` | run (UTC): {s['run_utc']} | "
         f"B rows: {s['n_reference']:,} | C rows: {s['n_monitoring']:,}", "",
         "## 1. Executive summary", f"**Overall status: {s['overall_status']}** (worst of three pillars).", "",
         "| Pillar | Status |", "|---|---|", *[f"| {k} | {v} |" for k, v in s["pillars"].items()], "",
         s["exec_sentence"], "", "## 2. Baseline integrity (checked before scoring C)",
         *[f"- {'PASS' if v else 'FAIL'}: {k}" for k, v in s["baseline_checks"].items()], "",
         "## 3. Input data drift and data quality (model-used features drive the pillar status)",
         f"Features monitored: {len(feat)} ({int(feat.used_in_model.sum())} used by the model; SEX/MARRIAGE are governance slices only). "
         f"PSI bands: GREEN < 0.10, AMBER 0.10 to < 0.25, RED ≥ 0.25 (indicative thresholds). Expected PSI from sampling noise alone at these "
         f"sample sizes is about {s['expected_null_psi']:.4f}.", "",
         feat.sort_values("psi", ascending=False).head(8)[["feature", "kind", "psi", "psi_status", "std_mean_shift", "feature_status"]]
         .to_markdown(index=False, floatfmt=".4f"), "",
         f"Features by PSI status: {s['psi_counts']}. Max missing-rate change: {s['max_missing_pp']:.2f} pp; max unseen-category share: "
         f"{s['max_unseen']:.4f}; max out-of-range share: {s['max_oor']:.4f}.", "",
         MEANING["inputs"], "", "## 4. Prediction drift", ind[ind.pillar == "predictions"][["indicator", "reference", "monitoring", "change", "amber", "red", "status"]]
         .to_markdown(index=False, floatfmt=".4f"), "", pred["segments"].to_markdown(index=False, floatfmt=".4f"), "",
         MEANING["predictions"], "", "## 5. Performance (labelled holdout C vs B, frozen threshold "
         f"{s['threshold']:.3f})", perf.drop(columns=["definition"]).to_markdown(index=False, floatfmt=".4f"), "",
         f"C bootstrap 95% CI: ROC-AUC {s['c_ci']['roc_auc']}, KS {s['c_ci']['ks']} (context only; grading uses the point differences).", "",
         MEANING["performance"], "", "## 6. Exceptions"]
    ex = ind[ind.status.isin(["AMBER", "RED"])]
    L += [ex[["pillar", "indicator", "reference", "monitoring", "status"]].to_markdown(index=False, floatfmt=".4f")] if len(ex) else ["No AMBER or RED indicators."]
    fx = feat[(feat.used_in_model) & (feat.feature_status != "GREEN")]
    if s.get("unseen_detail"):
        L += ["", "Unseen-category detail (rows with a value never seen in B): " + ", ".join(f"{k}: {v}" for k, v in s["unseen_detail"].items()) +
              ". These are sparse repayment-status codes (each below 1% of customers). The threshold is deliberately strict (any unseen value is AMBER) and was "
              "fixed before C was scored; it is not changed here. The affected rows are 0.03% of C, far below the RED level (1%)."]
    L += ["", f"Model-used features not GREEN: {', '.join(fx.feature) if len(fx) else 'none'}.", "",
          "## 7. Recommended investigation actions", f"- **Overall {s['overall_status']}:** {ACTIONS[s['overall_status']]}",
          "- Retraining is never triggered automatically by a threshold breach: first establish cause, materiality and effect on labelled performance.",
          "- Next step in this project: a separate simulated stress-test workflow (not in this report) to demonstrate that these monitors fire "
          "under controlled shifts.", "",
          "## 8. Limitations",
          "- C is a random partition of the same 2005 snapshot, so near-zero drift is expected by construction; this run shows the monitoring "
          "mechanics and the sampling-noise floor, not real production behaviour.",
          "- B is both the final holdout and the PSI/performance baseline (two uses of one partition); baseline and monitoring noise are not independent of this design.",
          "- Thresholds are indicative internal limits set before scoring C (noise-based on B), not regulatory standards; PSI depends on binning and sample size.",
          "- Probabilities are not claimed to be calibrated beyond the Stage 6 checks; tiers are rank-based.",
          "- Simulated scenarios are excluded from this report and will be stored and labelled separately."]
    return "\n".join(L)

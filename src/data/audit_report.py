"""Render the data-quality report (JSON-ready dict -> Markdown)."""

NOTES = """## Documented assumptions and limitations
1. **Prediction time.** We assume September 2005 information (PAY_0, BILL_AMT1, PAY_AMT1) is available before \
predicting the *following month's* default. UCI documents the April-September history and the target name \
("default payment next month") but does **not** establish the precise operational prediction timestamp, nor how \
"default" is defined.
2. **Partition B has two uses.** It is (i) the final one-time holdout evaluation set and (ii) the PSI/baseline \
reference population. These are two uses of the *same* partition, not two independent validation datasets; \
the baseline scorecard and the monitoring reference therefore share sampling noise.
3. **Monitoring partition C is not later in time.** It is a random partition of one 2005 snapshot; no \
chronological or production drift can be inferred from it.
4. **Undocumented codes.** EDUCATION 0/5/6, MARRIAGE 0 and PAY -2/0 are not defined by UCI. Interpretations are \
assumptions. Originals are preserved; grouped versions are separate columns.
5. **Fairness.** SEX and MARRIAGE are excluded from the primary model's inputs (config) and kept for subgroup \
analysis. Exclusion does not guarantee fair outcomes: remaining variables (e.g. AGE, EDUCATION, LIMIT_BAL, \
repayment history) can act as proxies, and subgroup differences in default rates or error rates may still arise. \
This project makes no claim of legal or regulatory compliance.
"""


def render_markdown(r: dict) -> str:
    v = r["validation"]
    L = ["# Data Quality Report (Stage 3)", "",
         f"Raw file SHA-256: `{r['raw_sha256']}` (matches config). Seed: {r['seed']}.", "", "## Validation results",
         "| Check | Status | Details |", "|---|---|---|"]
    L += [f"| {k} | {x['status']} | {x['details']} |" for k, x in v.items()]
    d = r["duplicates"]
    L += ["", "## Feature-identical records", f"{d['rows_in_groups']} rows in {d['n_groups']} groups "
          f"(sizes {d['group_size_distribution']}); groups spanning partitions: {d['groups_spanning_partitions']}; "
          f"groups with conflicting labels: {d['groups_with_conflicting_labels']}.", "",
          "| Eval partition | Rows | With twin in development | Same label | Share |", "|---|---|---|---|---|"]
    L += [f"| {p} | {e['rows']} | {e['rows_with_twin_in_development']} | {e['of_which_same_label']} | "
          f"{e['share_of_partition']:.3%} |" for p, e in d["evaluation_exposure"].items()]
    L += ["", r["duplicate_impact"], "", "## Cleaning decisions"]
    L += [f"- **{x['action']}**: {x.get('reason', '')} (rows affected: {x['rows_affected']})" for x in r["cleaning_log"]]
    L += ["", "## Partitions", "| Partition | Rows | Defaults | Default rate |", "|---|---|---|---|"]
    L += [f"| {p} | {s['rows']} | {s['defaults']} | {s['default_rate']:.4f} |" for p, s in r["partitions"].items()]
    L += ["", "## Category sensitivity (development partition only)", r["category_decision"], "",
          f"Final cleaned dataset: {r['clean_shape'][0]} rows x {r['clean_shape'][1]} columns.", "", NOTES]
    return "\n".join(L)

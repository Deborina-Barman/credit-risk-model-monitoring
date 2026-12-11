import streamlit as st
from dashboard import data as D, ui


def render():
    st.info("Data quality and QA/QC records for the 2005 dataset and the project pipeline. All values are read from saved reports.")
    dq = D.read_json("reports/data_quality/data_quality_report.json")
    t1, t2, t3, t4 = st.tabs(["Data validation", "Duplicates & category treatment", "Database & monitoring baseline", "Test & verification record"])
    with t1:
        v = dq["validation"]; miss = v["missing_values"]; dup = v["duplicates"]
        ui.kpis([("Rows x columns", f"{v['schema']['n_rows']:,} x {v['schema']['n_cols']}", None), ("Missing cells", f"{sum(miss['missing_by_column'].values()) if miss['missing_by_column'] else 0}", None),
                 ("Duplicate IDs", f"{dup['duplicate_ids']}", None), ("Feature-identical extra rows", f"{dup['feature_identical_extra_rows']}", f"{dup['feature_identical_rows_involved']} rows involved"),
                 ("Default rate", ui.pct(v["target"]["default_rate"], 2), None)])
        st.dataframe({"Check": list(v), "Status": [ui.status_text(x["status"]) for x in v.values()], "Details": [x["details"] for x in v.values()]}, hide_index=True, width="stretch")
        st.dataframe({"Partition": list(dq["partitions"]), "Rows": [p["rows"] for p in dq["partitions"].values()], "Defaults": [p["defaults"] for p in dq["partitions"].values()],
                      "Default rate": [ui.pct(p["default_rate"], 2) for p in dq["partitions"].values()]}, hide_index=True, width="stretch")
    with t2:
        d = dq["duplicates"]
        st.markdown(f"**Feature-identical records:** {d['rows_in_groups']} rows in {d['n_groups']} groups; {d['groups_spanning_partitions']} span partitions; {d['groups_with_conflicting_labels']} have conflicting labels.")
        st.dataframe({"Evaluation partition": list(d["evaluation_exposure"]), "Rows": [e["rows"] for e in d["evaluation_exposure"].values()],
                      "With twin in development": [e["rows_with_twin_in_development"] for e in d["evaluation_exposure"].values()],
                      "Share": [ui.pct(e["share_of_partition"], 3) for e in d["evaluation_exposure"].values()]}, hide_index=True, width="stretch")
        st.caption(dq["duplicate_impact"])
        st.markdown("**Category sensitivity (development partition only)**"); st.dataframe(D.read_csv("reports/data_quality/category_sensitivity.csv").round(4), hide_index=True, width="stretch")
        with st.expander("Cleaning decisions"):
            for x in dq["cleaning_log"]:
                st.markdown(f"- **{x['action']}**: {x.get('reason', '')}")
    with t3:
        res = D.read_json("reports/risk_analytics/risk_analytics_results.json"); mon = D.read_json("reports/monitoring/monitoring_summary.json")
        st.markdown("**SQLite database validation**")
        st.dataframe({"Check": [c["check"] for c in res["validation"]], "Result": [ui.status_text("PASS" if c["passed"] else "FAIL") for c in res["validation"]], "Detail": [c["detail"] for c in res["validation"]]}, hide_index=True, width="stretch")
        st.markdown("**Reference baseline integrity (checked before scoring the holdout)**")
        st.dataframe({"Check": list(mon["baseline_checks"]), "Result": [ui.status_text("PASS" if x else "FAIL") for x in mon["baseline_checks"].values()]}, hide_index=True, width="stretch")
    with t4:
        qa = D.optional_json("reports/qa/final_validation.json")
        if qa is None:
            st.warning("No final validation record found. Run `python -m scripts.run_final_validation` to create it.")
        else:
            ui.kpis([("Tests passed", f"{qa['tests']['passed']} / {qa['tests']['total']}", f"run {qa['run_utc'][:19]} UTC"), ("Failed", f"{qa['tests']['failed']}", None),
                     ("File checks passed", f"{sum(c['passed'] for c in qa['checks'])} / {len(qa['checks'])}", None)])
            st.dataframe({"Check": [c["check"] for c in qa["checks"]], "Result": [ui.status_text("PASS" if c["passed"] else "FAIL") for c in qa["checks"]], "Detail": [c.get("detail", "") for c in qa["checks"]]}, hide_index=True, width="stretch")
            st.caption("This record was produced by the validation script at the time of the final run; the dashboard only displays it.")
    st.markdown("**Documented assumptions:** September 2005 information is assumed available before predicting next-month default (UCI does not establish the operational prediction timestamp or the default definition). "
                "B is both the final holdout and the monitoring reference (two uses of one partition). C is a random holdout, not a later period.")

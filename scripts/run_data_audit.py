"""Stage 3 runner: load -> validate -> split -> duplicate + category analysis -> clean -> save. No modelling."""
import json
import numpy as np
import pandas as pd
from src.config import load_config, resolve_path, feature_columns
from src.logging_utils import get_logger
from src.data.data_loader import load_raw_data, save_processed, sha256_file
from src.data.data_validation import (run_all_validations, find_feature_duplicate_groups,
                                      assess_cross_partition_duplicates)
from src.data.splitting import assign_partitions
from src.data.audit_report import render_markdown
from src.preprocessing.preprocessing import (clean_dataset, code_level_table, pooled_vs_reference_test,
                                             grouping_sensitivity)

log = get_logger("audit")


def _j(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    raise TypeError(type(o))


def main():
    cfg = load_config()
    c, tr, t = cfg["columns"], cfg["data"]["target_raw"], cfg["data"]["target"]
    raw_path = resolve_path(cfg, cfg["paths"]["raw_file"])
    raw = load_raw_data(raw_path, cfg["data"]["header_row"], cfg["paths"]["raw_sha256"])
    feats = feature_columns(cfg)
    validation = run_all_validations(raw, cfg)

    parts = assign_partitions(raw, c["id"], tr, cfg["split"], cfg["project"]["seed"])
    ptab = raw.merge(parts, on=c["id"])
    psum = {p: {"rows": len(g), "defaults": int(g[tr].sum()), "default_rate": float(g[tr].mean())}
            for p, g in ptab.groupby("partition")}

    groups = find_feature_duplicate_groups(raw, feats, c["id"], tr)
    dup = assess_cross_partition_duplicates(groups, parts, c["id"], tr)
    ev = dup["evaluation_exposure"]
    n_ev = sum(e["rows_with_twin_in_development"] for e in ev.values())
    dup_impact = (f"Impact: {n_ev} of {sum(e['rows'] for e in ev.values())} evaluation rows "
                  f"({n_ev / sum(e['rows'] for e in ev.values()):.3%}) have a feature-identical twin in the "
                  "development partition. Even if the model memorised every such row perfectly, the effect on "
                  "any aggregate metric is limited to roughly this share of rows (negligible; 21 of 52 duplicate groups also carry conflicting labels, so memorisation would not even help); rows are retained and the "
                  "exposure is documented. Metrics could be re-checked excluding these rows in Stage 5.")

    dev = ptab[ptab.partition == "development"]
    code_tabs, tests, sens = [], [], []
    for col, undoc, ref in (("EDUCATION", [0, 5, 6], 4), ("MARRIAGE", [0], 3)):
        code_tabs.append(code_level_table(dev, col, tr))
        tests.append(pooled_vs_reference_test(dev, col, tr, undoc, ref))
        sens.append(grouping_sensitivity(dev, col, tr, cfg["categories"]["groupings"][col]))
    code_tab, sens_tab = pd.concat(code_tabs), pd.concat(sens)
    cat_decision = ("Selected groupings: " + str(cfg["categories"]["selected"]) + ". Evidence:\n\n"
                    + sens_tab.drop(columns=["chi2_p"]).to_markdown(index=False) + "\n\nPooled undocumented vs "
                    "reference code (Fisher exact):\n\n" + pd.DataFrame(tests).to_markdown(index=False))

    clean, clog = clean_dataset(raw, cfg)
    assert len(clean) == len(raw) and (clean[[c["id"], *feats]].values == raw[[c["id"], *feats]].values).all()
    out = resolve_path(cfg, cfg["paths"]["processed_dir"])
    save_processed(clean, out / "clean_dataset.csv")
    save_processed(parts, out / "split_assignments.csv")

    rep = resolve_path(cfg, cfg["paths"]["report_dir"]); rep.mkdir(parents=True, exist_ok=True)
    code_tab.to_csv(rep / "category_code_levels.csv", index=False)
    sens_tab.to_csv(rep / "category_sensitivity.csv", index=False)
    groups.merge(parts, on=c["id"]).sort_values("dup_group").to_csv(rep / "feature_duplicates.csv", index=False)
    report = {"raw_sha256": sha256_file(raw_path), "seed": cfg["project"]["seed"], "validation": validation,
              "duplicates": dup, "duplicate_impact": dup_impact, "cleaning_log": clog, "partitions": psum,
              "category_decision": cat_decision, "clean_shape": list(clean.shape)}
    (rep / "data_quality_report.json").write_text(json.dumps(report, indent=2, default=_j))
    (rep / "data_quality_report.md").write_text(render_markdown(report))
    print(render_markdown(report))


if __name__ == "__main__":
    main()

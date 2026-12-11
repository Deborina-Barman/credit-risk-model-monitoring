"""Feature drift, data quality and prediction drift versus the frozen reference baseline."""
import numpy as np
import pandas as pd
from src.monitoring.psi import UNSEEN, _assign, expected_null_psi, feature_psi, psi_value, build_spec
from src.monitoring.thresholds import grade, worst


def feature_drift_table(df, baseline, mcfg):
    """One row per monitored feature: PSI, missing-rate change, unseen share, out-of-range share, mean shift."""
    P, dq = mcfg["psi"], mcfg["data_quality"]
    rows, bins = [], []
    for name, spec in baseline["features"].items():
        s = df[name]
        psi, tab = feature_psi(s, spec, P["epsilon"]); tab.insert(0, "feature", name); bins.append(tab)
        miss = float(s.isna().mean()); x = s.dropna().astype(float)
        unseen = float((_assign(s, spec) == UNSEEN).mean()) if spec["kind"] != "numeric" else 0.0
        oor = float(((x < spec["ref_min"]) | (x > spec["ref_max"])).mean()) if spec["kind"] == "numeric" and len(x) else 0.0
        smd = float((x.mean() - spec["ref_mean"]) / spec["ref_std"]) if spec["ref_std"] > 0 and len(x) else np.nan
        d_miss = (miss - spec["ref_missing_rate"]) * 100
        st = {"psi": grade(psi, P["amber"], P["red"]), "missing": grade(d_miss, **dq["missing_rate_increase_pp"]),
              "unseen": grade(unseen, **dq["unseen_category_share"]), "out_of_range": grade(oor, **dq["out_of_range_share"])}
        rows.append({"feature": name, "kind": spec["kind"], "used_in_model": spec["used_in_model"], "psi": psi,
                     "psi_status": st["psi"], "ref_missing_rate": spec["ref_missing_rate"], "mon_missing_rate": miss,
                     "missing_change_pp": d_miss, "missing_status": st["missing"], "unseen_share": unseen,
                     "unseen_status": st["unseen"], "out_of_range_share": oor, "out_of_range_status": st["out_of_range"],
                     "ref_mean": spec["ref_mean"], "mon_mean": float(x.mean()) if len(x) else np.nan, "std_mean_shift": smd,
                     "ref_median": spec["ref_median"], "mon_median": float(x.median()) if len(x) else np.nan,
                     "feature_status": worst(st.values()), "low_sample": len(df) < mcfg["min_monitoring_rows"]})
    return pd.DataFrame(rows), pd.concat(bins, ignore_index=True)


def prediction_drift(p_mon, baseline, mcfg):
    """Score PSI, mean predicted PD change, segment distribution and high-risk share change."""
    from src.models.scorecard import assign_segments
    pd_cfg, P = mcfg["prediction"], mcfg["psi"]
    score_psi, _ = feature_psi(pd.Series(p_mon), baseline["score"], P["epsilon"])
    seg_ref = baseline["segments"]
    labels = assign_segments(p_mon, baseline["cutoffs"])
    seg_mon = [float((labels == s).mean()) for s in seg_ref["labels"]]
    seg_psi, _ = psi_value(seg_ref["ref_props"], seg_mon, P["epsilon"])
    mean_ref, mean_mon = baseline["score_mean_ref"], float(np.mean(p_mon))
    rel = abs(mean_mon - mean_ref) / mean_ref
    hi = seg_ref["labels"].index("High")
    d_hi = abs(seg_mon[hi] - seg_ref["ref_props"][hi]) * 100
    seg = pd.DataFrame({"segment": seg_ref["labels"], "ref_share": seg_ref["ref_props"], "mon_share": seg_mon})
    seg["change_pp"] = (seg.mon_share - seg.ref_share) * 100
    ind = {"score_psi": (score_psi, grade(score_psi, P["amber"], P["red"])),
           "segment_psi": (seg_psi, grade(seg_psi, P["amber"], P["red"])),
           "mean_pd_relative_change": (rel, grade(rel, **pd_cfg["mean_pd_relative_change"])),
           "high_risk_share_change_pp": (d_hi, grade(d_hi, **pd_cfg["high_risk_share_change_pp"]))}
    return {"indicators": ind, "segments": seg, "mean_ref": mean_ref, "mean_mon": mean_mon,
            "expected_null_score_psi": expected_null_psi(P["n_bins"], baseline["score"]["n_ref"], len(p_mon))}

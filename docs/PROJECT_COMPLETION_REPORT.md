# Project Completion Report: Credit Risk Model Monitoring & Performance Analytics Platform

Basis: 2005 UCI Default of Credit Card Clients dataset (Taiwan); educational project, not a production system. This report states what was built and tested, and what was not.

## Stage summary
| Stage | Delivered | Key evidence |
|---|---|---|
| 1-2 Audit and design | Dataset inspection, documentation check against UCI, architecture, leakage review | SHA-256 of raw file recorded; assumptions documented |
| 3 Cleaning and validation | Loader, validators, atomic non-destructive cleaning, stratified 60/20/20 split, duplicate and category analyses | 30,000 x 29 cleaned file; 0 rows removed |
| 4 EDA | Executed notebook, 9 figures, findings report (development partition only) | `reports/eda/` |
| 5 Modelling | LR vs XGBoost, weighting/encoding/ablation studies, pre-registered selection, frozen threshold and tiers | XGBoost depth 3 selected; CV AUC 0.785 |
| 6 Scorecard and holdout | One-time evaluation on B, bootstrap CIs, calibration, dev-vs-holdout comparison | AUC 0.7776, KS 0.420 on B |
| 7 Monitoring | Frozen-bin PSI, drift, prediction and performance monitors, configurable Amber/Red thresholds, report | Overall AMBER (rare unseen codes only) |
| 8 SQL and risk analytics | SQLite database (atomic, validated), 16 queries, risk report, 5 figures | High tier: 19.1% of customers, 49.5% of defaults |
| 9 Dashboard | 5-page Streamlit app reading saved outputs, error handling, tests | All pages render under AppTest; server started and passed its health check |
| 10 Validation and documentation | Full test run, integrity and reproducibility checks, README, this report, final ZIP | `reports/qa/final_validation.json` |

## Final holdout and monitoring results
See README sections "Model performance" and "Monitoring results" and the reports under `reports/`. B was evaluated exactly once; thresholds and tier cutoffs were frozen from development data; monitoring thresholds were fixed before C was scored and not tuned on C.

## Original specification versus delivery
| Specification item | Status |
|---|---|
| Data audit, EDA, modelling, scorecard, PSI, drift, performance monitoring, SQL, dashboard, tests, report, README, requirements | Delivered |
| Notebooks 01-04 | 02 (EDA) runs the analysis; 01, 03 and 04 are results notebooks that display saved outputs and do not retrain |
| Dashboard sections | Delivered as five pages (overview, performance, monitoring, risk analytics, data quality/QA) mapping the seven sections requested originally |
| Controlled synthetic drift scenarios | **Not implemented.** The monitors are shown firing only in unit tests on synthetic data. The dashboard states that no simulated scenarios exist |
| SHAP interpretability ("if appropriate") | Not implemented |
| Monthly-style cohort summaries | Not applicable: the dataset has no defensible cohort definition |
| Probability calibration layer | Calibration is measured and reported; no recalibration applied |

## Issues found and fixed during the project
- Stage 3: the "35 duplicates" figure counted rows identical on features and label; the corrected feature-only count is 56 extra rows (108 involved, 52 groups).
- Stage 3: MARRIAGE code 0 contradicted the pre-registered merge (10.8% vs 28.6% default), so it is kept separate.
- Stage 4: a label-ordering bug in the credit-limit table was caught and fixed.
- Stage 7: the strict unseen-category rule raised an AMBER on sparse repayment codes; documented and left unchanged to avoid tuning on C.
- Stage 8: tests exposed a non-atomic database reload; it is now one transaction with rollback.
- Stage 9: deprecated Streamlit arguments were replaced.

## Verification
74 automated tests (see README for the command). The final validation script re-runs them and checks file presence, checksums, split/cleaning/scoring reproducibility, database validation, frozen thresholds, comparison with the Stage 6 backup manifest, and scans for secrets; results are in `reports/qa/final_validation.json` and displayed on the dashboard's QA page.

## Limitations
Single 2005 snapshot; random-holdout monitoring cannot show real drift; undocumented default definition and prediction time; modest performance ceiling (about 44% of defaulters missed at the operating point); descriptive subgroup tables only, with no fairness or legal conclusion; tiers are rank-based and not validated loss forecasts.

# Credit Risk Model Monitoring & Performance Analytics Platform

An end-to-end, educational banking-analytics project: data audit, credit-default modelling, a one-time holdout evaluation, model monitoring (PSI and drift), SQL and risk analytics, and a Streamlit dashboard.

> **Basis and honesty statement.** Everything here uses the **2005 UCI "Default of Credit Card Clients" dataset (Taiwan)**. It is a portfolio project, **not a production system**, and implies no production banking experience. Monitoring comparisons are **random holdout comparisons** (partition C vs reference B, both from the same snapshot), not a later production period. No simulated stress-test scenarios have been run. No losses, exposure or provisions are estimated.

## Business problem
A bank's model-monitoring and risk-analytics team must show that a credit-default model separates risky from safe customers, detect changes in input data and predictions, spot possible deterioration, and communicate findings. This project demonstrates that workflow end to end, with explicit separation of development, holdout evaluation, monitoring and analytics.

## Dataset and limitations
- 30,000 customers, 23 explanatory variables, target `default payment next month` (22.12% defaults). Source: <https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients>. File: `data/raw/default of credit card clients.xls` (SHA-256 `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`; never modified).
- Single 2005 snapshot (April-September history); no time dimension, so no genuine temporal drift can be studied.
- UCI does not define "default", the exact prediction timestamp, or the codes PAY -2/0, EDUCATION 0/5/6 and MARRIAGE 0. September information is **assumed** available before the next-month outcome.
- 35 feature-identical records (56 extra rows overall, 108 involved) were investigated: 0.19% of evaluation rows have a twin in development; no measurable effect.
- Partition B is both the final holdout and the monitoring reference (two uses of one partition, not two independent validation sets).

## Architecture
```
data/raw (immutable) ──load/validate──► clean_dataset.csv ──stratified split 60/20/20 (seed 42)──► A development / B reference / C monitoring
A ──CV, selection, frozen threshold & tiers──► models/ (XGBoost selected, Logistic Regression comparison)
B ──one-time evaluation──► scorecards + reference_scored.csv + PSI baseline (bins frozen from B)
C ──scored by frozen model──► monitoring (PSI, data quality, prediction & performance drift) ──► reports/monitoring
B∪C scores + customers ──► SQLite ──► SQL + risk analytics ──► reports/risk_analytics
all saved outputs ──► Streamlit dashboard (read-only)
```
Key folders: `src/` (data, preprocessing, features, models, monitoring, analytics, database), `scripts/` (runners), `config/` (`config.yaml`, `monitoring.yaml`), `tests/`, `notebooks/` (01-04), `dashboard/`, `reports/` (data_quality, eda, model_performance, monitoring, risk_analytics, qa), `models/`, `docs/`.

## Technologies
Python 3.12, pandas, NumPy, SciPy, scikit-learn, XGBoost, Matplotlib, SQLite, Streamlit, joblib, PyYAML, pytest. (SHAP is listed in `requirements.txt` but was not used.)

## Installation
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
The raw dataset is included in the ZIP. If missing, download it from the UCI link above into `data/raw/` and verify the SHA-256 shown above.

## How to run the pipeline
All outputs are already included, so re-running is optional. In order (run from the project root):
```bash
python -m scripts.run_data_audit            # Stage 3: validation, cleaning, split, duplicate and category analysis
python -m scripts.run_model_development     # Stage 5: CV on development only, ablations, selection, saves models/
python -m scripts.run_reference_evaluation  # Stage 6: ONE-TIME holdout evaluation on B (refuses to run again; --force overwrites frozen results, not recommended)
python -m scripts.run_holdout_monitoring    # Stage 7: B vs C monitoring (builds the frozen PSI baseline if absent)
python -m scripts.run_risk_analytics        # Stage 8: rebuilds data/processed/credit_risk.db, SQL results, figures, report
python -m scripts.run_final_validation      # Stage 10: tests + integrity and reproducibility checks -> reports/qa/final_validation.json
```
The EDA notebook (`notebooks/02_exploratory_analysis.ipynb`) was executed against the development partition only; notebooks 01, 03 and 04 display saved outputs and do not retrain.

## How to launch the dashboard
```bash
pip install -r dashboard/requirements.txt     # already covered by requirements.txt
streamlit run dashboard/app.py                # opens http://localhost:8501
```
Five pages: Executive Overview, Model Performance, Model Monitoring, Risk Analytics, Data Quality & QA/QC. It only reads saved CSV/JSON outputs (no hardcoded metrics), shows clear errors if an output is missing, and is **a static view of saved results, not a live production system**.

## Model performance
Development cross-validation (18,000 customers, 5-fold group-aware) selected **XGBoost (depth 3, unweighted)** over the best logistic regression (categorical repayment status, C = 0.1) using a rule fixed in advance. Evaluated once on reference holdout B (6,000 customers, 1,327 defaults):

| | XGBoost (selected) | Logistic regression (comparison) |
|---|---|---|
| ROC-AUC [95% CI] | 0.7776 [0.764, 0.791] | 0.7630 [0.749, 0.779] |
| Gini / KS | 0.555 / 0.420 | 0.526 / 0.399 |
| PR-AUC / Brier | 0.543 / 0.1373 | 0.520 / 0.1395 |
| At frozen threshold (0.275 / 0.297): precision / recall / F1 | 0.513 / 0.560 / 0.535 | 0.545 / 0.497 / 0.520 |
| Specificity | 0.849 | 0.882 |

Calibration on B: mean predicted PD 0.218 vs observed 0.221; slope 0.944 (slightly over-dispersed). Development CV AUC 0.785 vs holdout 0.778: no material difference (inside B's bootstrap interval). Removing September repayment status costs about 0.031 AUC; including SEX/MARRIAGE adds under 0.001 (they are excluded). Details: `reports/model_performance/model_evaluation_report.md`.

## Monitoring results (B vs random holdout C)
Overall status **AMBER**, from one indicator only: 7 rows across six repayment-status columns hold a rare code never seen in B (at most 0.03% of C; the "any unseen value" threshold was fixed before scoring C and was not changed). All 28 features have PSI at the sampling-noise floor (max 0.0039; amber 0.10, red 0.25). Performance on C: ROC-AUC 0.789, KS 0.450 (B: 0.778, 0.420), all GREEN; the small difference is sampling noise. Because C is a random partition, near-zero drift is expected by construction. Report: `reports/monitoring/monitoring_report.md`.

## SQL analytics
`data/processed/credit_risk.db` (customers 30,000; scores 12,000 out-of-sample from B and C; monitoring indicators) with 16 named queries (`src/database/sql_queries.py`, exported to `reports/risk_analytics/sql/analytics_queries.sql`). Findings (2005 data): default rate 22.12%; 31.8% for limits up to NT$50k vs 13.8% above NT$270k; 69% two months late in September; predicted High tier = 19.1% of scored customers holding 49.5% of actual defaults (lift 2.6x). Report: `reports/risk_analytics/risk_analytics_report.md`.

## Testing
```bash
python -m pytest -q         # 74 automated tests (data, preprocessing, models, scorecards, PSI/monitoring, SQL, risk analytics, dashboard)
```
`python -m scripts.run_final_validation` re-runs the suite and records integrity and reproducibility checks (file presence, checksums, split/cleaning/scoring reproducibility, database validation, secret scan) in `reports/qa/final_validation.json`.

## Limitations and future improvements
- Single 2005 snapshot; no out-of-time validation; undocumented default definition and prediction timestamp.
- Monitoring on a random holdout cannot show real drift. **Future:** a controlled simulated stress-test workflow (stored and labelled `simulated_stress_test`) to demonstrate the monitors firing; the unit tests already show detection on synthetic data.
- The strict "any unseen category is AMBER" rule is sensitive to sparse repayment codes; defining the vocabulary from all development data would be a documented governance change.
- Probabilities are rank-based tiers, not validated loss forecasts; no calibration layer was added.
- Fairness: SEX and MARRIAGE are excluded, but proxies remain; subgroup tables are descriptive only; no compliance claim is made.
- Not implemented: SHAP explanations, monthly cohort analysis, CI/CD, a production deployment.

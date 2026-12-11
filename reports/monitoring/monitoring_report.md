# Model Monitoring Report: reference B vs holdout C

> **Partition C is a RANDOM HOLDOUT of the same 2005 snapshot, not a later production period. No chronological or production drift can be inferred.**

Model: xgb_unw_d3 v1.0 | data origin: `holdout_comparison` | run (UTC): 2026-12-11T04:30:51+00:00 | B rows: 6,000 | C rows: 6,000

## 1. Executive summary
**Overall status: AMBER** (worst of three pillars).

| Pillar | Status |
|---|---|
| inputs | AMBER |
| performance | GREEN |
| predictions | GREEN |

1 indicator(s) are AMBER/RED: max_unseen_category_share (AMBER).

## 2. Baseline integrity (checked before scoring C)
- PASS: reference predictions: 6,000 unique IDs
- PASS: reference IDs match scorecard provenance hash
- PASS: reference IDs equal partition B
- PASS: ROC-AUC recomputed from saved predictions equals scorecard
- PASS: model artifact SHA-256 equals scorecard
- PASS: frozen threshold equals scorecard threshold
- PASS: saved segments consistent with frozen cutoffs
- PASS: PSI baseline built from the current reference predictions

## 3. Input data drift and data quality (model-used features drive the pillar status)
Features monitored: 28 (26 used by the model; SEX/MARRIAGE are governance slices only). PSI bands: GREEN < 0.10, AMBER 0.10 to < 0.25, RED ≥ 0.25 (indicative thresholds). Expected PSI from sampling noise alone at these sample sizes is about 0.0030.

| feature   | kind     |    psi | psi_status   |   std_mean_shift | feature_status   |
|:----------|:---------|-------:|:-------------|-----------------:|:-----------------|
| BILL_AMT6 | numeric  | 0.0039 | GREEN        |          -0.0209 | GREEN            |
| BILL_AMT5 | numeric  | 0.0036 | GREEN        |          -0.0185 | GREEN            |
| MAX_DELAY | discrete | 0.0036 | GREEN        |           0.0259 | GREEN            |
| PAY_AMT3  | numeric  | 0.0033 | GREEN        |           0.0125 | GREEN            |
| UTIL_SEP  | numeric  | 0.0028 | GREEN        |          -0.0337 | GREEN            |
| BILL_AMT4 | numeric  | 0.0027 | GREEN        |          -0.0174 | GREEN            |
| BILL_AMT3 | numeric  | 0.0026 | GREEN        |          -0.0243 | GREEN            |
| BILL_AMT2 | numeric  | 0.0026 | GREEN        |          -0.0295 | GREEN            |

Features by PSI status: {'GREEN': 28}. Max missing-rate change: 0.00 pp; max unseen-category share: 0.0003; max out-of-range share: 0.0017.

Input drift means the customers (or their data) now look different from the reference population, so the model may be operating outside the conditions it was built for; missing or unseen values also reduce input reliability.

## 4. Prediction drift
| indicator                 |   reference |   monitoring |   change |   amber |    red | status   |
|:--------------------------|------------:|-------------:|---------:|--------:|-------:|:---------|
| score_psi                 |    nan      |     nan      |   0.0024 |  0.1000 | 0.2500 | GREEN    |
| segment_psi               |    nan      |     nan      |   0.0016 |  0.1000 | 0.2500 | GREEN    |
| mean_pd_relative_change   |      0.2178 |       0.2203 |   0.0113 |  0.1000 | 0.2500 | GREEN    |
| high_risk_share_change_pp |      0.1865 |       0.1962 |   0.9667 |  2.0000 | 5.0000 | GREEN    |

| segment   |   ref_share |   mon_share |   change_pp |
|:----------|------------:|------------:|------------:|
| Low       |      0.4940 |      0.5022 |      0.8167 |
| Medium    |      0.3195 |      0.3017 |     -1.7833 |
| High      |      0.1865 |      0.1962 |      0.9667 |

Prediction drift means the model assigns risk differently (average PD or tier mix moves); it signals a population or data change but does not by itself prove the model is wrong.

## 5. Performance (labelled holdout C vs B, frozen threshold 0.275)
| indicator    |   reference |   monitoring |   signed_change |   worsening_measure |   amber |    red | status   |
|:-------------|------------:|-------------:|----------------:|--------------------:|--------:|-------:|:---------|
| roc_auc      |      0.7776 |       0.7886 |          0.0111 |             -0.0111 |  0.0300 | 0.0500 | GREEN    |
| ks           |      0.4200 |       0.4500 |          0.0300 |             -0.0300 |  0.0400 | 0.0600 | GREEN    |
| pr_auc       |      0.5427 |       0.5751 |          0.0324 |             -0.0324 |  0.0400 | 0.0600 | GREEN    |
| brier        |      0.1373 |       0.1318 |         -0.0055 |             -0.0055 |  0.0100 | 0.0200 | GREEN    |
| precision    |      0.5131 |       0.5175 |          0.0044 |             -0.0044 |  0.0500 | 0.1000 | GREEN    |
| recall       |      0.5599 |       0.5908 |          0.0309 |             -0.0309 |  0.0500 | 0.1000 | GREEN    |
| default_rate |      0.2212 |       0.2212 |          0.0000 |              0.0000 |  2.0000 | 4.0000 | GREEN    |

C bootstrap 95% CI: ROC-AUC [0.7749, 0.8028], KS [0.4279, 0.4801] (context only; grading uses the point differences).

Performance drift means the model's ability to separate defaulters or its operating-point behaviour has changed on labelled data; this is the most direct evidence of model deterioration.

## 6. Exceptions
| pillar   | indicator                 |   reference |   monitoring | status   |
|:---------|:--------------------------|------------:|-------------:|:---------|
| inputs   | max_unseen_category_share |         nan |       0.0003 | AMBER    |

Unseen-category detail (rows with a value never seen in B): PAY_0: 2, PAY_2: 1, PAY_3: 2, PAY_4: 1, PAY_5: 1, PAY_6: 1. These are sparse repayment-status codes (each below 1% of customers). The threshold is deliberately strict (any unseen value is AMBER) and was fixed before C was scored; it is not changed here. The affected rows are 0.03% of C, far below the RED level (1%).

Model-used features not GREEN: PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6.

## 7. Recommended investigation actions
- **Overall AMBER:** Investigate: confirm the data pipeline and extraction are unchanged, drill into the flagged features/segments, check whether the change is explained by population mix, and report to the model owner. Do not retrain on this evidence alone.
- Retraining is never triggered automatically by a threshold breach: first establish cause, materiality and effect on labelled performance.
- Next step in this project: a separate simulated stress-test workflow (not in this report) to demonstrate that these monitors fire under controlled shifts.

## 8. Limitations
- C is a random partition of the same 2005 snapshot, so near-zero drift is expected by construction; this run shows the monitoring mechanics and the sampling-noise floor, not real production behaviour.
- B is both the final holdout and the PSI/performance baseline (two uses of one partition); baseline and monitoring noise are not independent of this design.
- Thresholds are indicative internal limits set before scoring C (noise-based on B), not regulatory standards; PSI depends on binning and sample size.
- Probabilities are not claimed to be calibrated beyond the Stage 6 checks; tiers are rank-based.
- Simulated scenarios are excluded from this report and will be stored and labelled separately.
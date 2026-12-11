# Model Evaluation Report (Stage 6): reference holdout B

**Scope.** Frozen models from Stage 5 were evaluated exactly once on reference partition B (6,000 customers, 1,327 defaults, 22.12%). B played no part in model, feature, threshold or hyperparameter choices. Partition C was not loaded. B is both the final holdout evaluation set and the baseline reference population for later monitoring: two uses of one partition, not two independent validation sets. All figures are actual observations from the original dataset (no simulation). Scorecards: `scorecard_<model>_v1.0_reference.json`, `scorecards.csv`; predictions: `data/monitoring/reference_scored.csv`.

## Results (B; 95% bootstrap CI, 1,000 resamples)
| | XGBoost depth 3 (selected) | Logistic regression (comparison) |
|---|---|---|
| ROC-AUC (Gini) | **0.7776** [0.764, 0.791] (0.555) | 0.7630 [0.749, 0.779] (0.526) |
| KS | **0.4200** [0.397, 0.451] | 0.3990 [0.378, 0.431] |
| PR-AUC | **0.5427** [0.514, 0.573] | 0.5199 [0.493, 0.552] |
| Brier | 0.1373 | 0.1395 |
| Frozen threshold | 0.275 (development F1-optimal) | 0.297 (development F1-optimal) |
| Precision / recall / F1 | 0.513 / 0.560 / 0.535 | 0.545 / 0.497 / 0.520 |
| Specificity | 0.849 | 0.882 |
| TP / FP / TN / FN | 743 / 705 / 3,968 / 584 | 660 / 550 / 4,123 / 667 |
| Customers flagged | 24.1% | 20.2% |

Paired bootstrap, XGBoost minus logistic regression: ROC-AUC +0.0145 [0.008, 0.021], KS +0.0196 [0.006, 0.033]. Both intervals exclude zero.

## Ranking performance
The model separates defaulters from non-defaulters well for a behavioural card dataset: a random defaulter is scored above a random non-defaulter 77.8% of the time, and cumulative score distributions are 42 points apart at the widest (KS). The risk tiers (cutoffs frozen in development) order customers sharply:

| Tier | Customers | Default rate | Share of all defaults |
|---|---|---|---|
| Low (< 0.146) | 49.4% | 9.2% | 20.6% |
| Medium | 32.0% | 22.0% | 31.7% |
| High (≥ 0.332) | 18.7% | 56.5% | 47.6% |

## Classification performance
At the frozen 0.275 threshold the model flags 24.1% of customers and catches 56% of defaulters (recall 0.560); about half of flagged customers do default (precision 0.513). 584 defaulters are missed (false negatives) and 705 non-defaulters are flagged (false positives). Banking reading: recall measures missed risk, precision measures wasted review or intervention effort on good customers, and the threshold is a policy choice that trades the two. Diagnostics only (no threshold was changed): the development KS-optimal threshold 0.226 gives recall 0.617, precision 0.454, F1 0.523, specificity 0.790; the KS-optimal point observed on B (0.249, F1 0.538) is informational and was not adopted.

## Calibration
Mean predicted PD is 0.218 against 0.221 observed. Calibration intercept −0.037 and slope 0.944 (ideal 0, 1), ECE 0.018, Brier skill 0.203. Decile table: predictions track observed rates closely (e.g. top decile 0.713 predicted vs 0.667 observed; lowest decile 0.042 vs 0.033). The slope below 1 indicates mildly over-dispersed (slightly too extreme) predictions. Calibration is acceptable on this holdout for rank-based tiers and portfolio-level averages, but these are one-snapshot estimates of next-month default frequency in this dataset, not validated forecasts of loss; no recalibration was applied.

## Development versus reference
| Metric | Development OOF | Reference B | Difference | Dev value inside B's 95% CI? |
|---|---|---|---|---|
| ROC-AUC | 0.7853 | 0.7776 | −0.0078 | yes |
| KS | 0.4288 | 0.4200 | −0.0089 | yes |
| PR-AUC | 0.5565 | 0.5427 | −0.0138 | yes |
| Brier | 0.1333 | 0.1373 | +0.0040 | n/a |
| Recall / precision at 0.275 | 0.582 / 0.514 | 0.560 / 0.513 | −0.022 / −0.001 | n/a |
| Calibration slope | 0.979 | 0.944 | −0.036 | n/a |

**Investigation (no tuning).** Declared rule: a difference is material if the development value falls outside B's bootstrap CI. No ranking metric is flagged. The AUC gap (−0.0078) is about 1.1 bootstrap standard errors (SE 0.0072 at n = 6,000), consistent with sampling noise plus the usual small optimism from selecting on development folds. Default rates are identical (22.12% in both), score quantiles match closely (median 0.146 vs 0.147), and only 10 B rows have a feature-identical twin in development, so there is no sign of population or duplicate effects. Within-group AUC is 0.693 for September status ≤ 0 and 0.721 for status ≥ 1, lower than overall because status itself carries much of the signal. Conclusion: development estimates generalised; no change made.

## Business interpretation
The model is useful for ranking and prioritising: the High tier (18.7% of customers) holds 47.6% of defaults at a 56.5% default rate, while the Low tier has under 10%. It suits triage, review queues and early-warning prioritisation, with the threshold set by the cost of missed defaults versus unnecessary contact. It should not by itself drive automated adverse decisions.

## Limitations
- Single 2005 snapshot from Taiwan: no temporal validation, no out-of-time test; the holdout is a random split of the same snapshot.
- Undocumented definitions: the default definition, exact prediction timestamp and PAY codes −2/0 are not established by UCI; the September status carries large influence (removing it cost 0.031 AUC in Stage 5).
- Moderate performance ceiling: about 44% of defaulters are missed at the operating point; precision is about 51%.
- Confidence intervals are wide enough (±0.014 AUC) that small differences between models should not be over-read; the XGBoost advantage is real but modest.
- Fairness: SEX and MARRIAGE are excluded, but proxies (AGE, EDUCATION, limits, repayment history) remain; subgroup performance has not yet been assessed, and no legal compliance claim is made.
- Calibration is a single-sample check; the slope of 0.944 suggests slight over-dispersion.

## Why the final model was selected
XGBoost depth 3 was selected in Stage 5 by a pre-registered rule using development CV only: it beat the best logistic regression by +0.0051 ROC-AUC (paired, development), with PR-AUC, KS and Brier also not worse, though by a thin margin. The untouched holdout is consistent with that choice and shows a larger advantage (+0.0145 AUC, CI excludes zero). This confirmation did not influence selection. Logistic regression remains a defensible, more interpretable alternative: it has higher precision and specificity at its threshold and a similar F1 (0.520 vs 0.535).

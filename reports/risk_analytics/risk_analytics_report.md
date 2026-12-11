# Banking Risk Analytics Report (Stage 8)

**Basis: the 2005 UCI Default of Credit Card Clients dataset (Taiwan). Educational portfolio project, not production banking work. Predicted risk (model score and tiers) is kept separate from actual default (observed next-month outcome). Credit limits are granted lines, not exposure; no losses, exposure or provisions are estimated.**

Model: xgb_unw_d3 v1.0 (frozen; not retrained). Frozen thresholds: tiers Low < 0.146 ≤ Medium < 0.332 ≤ High (rank-based tiers: the 50th and 80th percentiles of development out-of-fold scores).

**Populations.** Section 1 uses all 30,000 customers (actual outcomes only). Sections 2-4 use the 12,000 customers in partitions B and C, the only customers with saved out-of-sample scores. C is a random holdout, not a later period.

## 1. Portfolio default patterns (actual, all customers)
30,000 customers, 6,636 defaults next month: an overall default rate of 22.12%.

| Credit limit (NT$) | Customers | Default rate |
|---|---|---|
| <=50k | 7,676 | 31.8% |
| 50-100k | 4,822 | 25.8% |
| 100-180k | 6,123 | 19.9% |
| 180-270k | 5,421 | 16.9% |
| >270k | 5,958 | 13.8% |

| Age group | Customers | Default rate |
|---|---|---|
| 21-25 | 3,871 | 26.7% |
| 26-30 | 7,142 | 20.1% |
| 31-35 | 5,796 | 19.4% |
| 36-40 | 4,917 | 21.6% |
| 41-50 | 6,005 | 23.3% |
| 51-60 | 1,997 | 25.2% |
| 61+ | 272 | 26.8% |

| September status | Customers | Default rate |
|---|---|---|
| -2 | 2,759 | 13.2% |
| -1 | 5,686 | 16.8% |
| 0 | 14,737 | 12.8% |
| 1 | 3,688 | 33.9% |
| 2 | 2,667 | 69.1% |
| 3+ | 463 | 71.9% |

Default is highest for credit limits <=50k (31.8%) and lowest for >270k (13.8%); by age it is highest for 61+ (26.8%) and lowest for 31-35 (19.4%). Repayment status separates customers most sharply (12.8% to 71.9% across statuses). Groups with few customers (e.g. status 3+) have wide intervals (see CSV).

## 2. Predicted risk segments versus actual default (12,000 scored customers)
| Segment | Customers | Share of customers | Mean predicted PD | Actual default rate | Share of all actual defaults | Lift |
|---|---|---|---|---|---|---|
| Low | 5,977 | 49.8% | 8.6% | 9.0% | 20.3% | 0.41x |
| Medium | 3,727 | 31.1% | 21.4% | 21.5% | 30.2% | 0.97x |
| High | 2,296 | 19.1% | 57.3% | 57.2% | 49.5% | 2.59x |

The High tier is 19.1% of scored customers but holds 49.5% of actual defaults (lift 2.6x); the Low tier is 49.8% of customers and 20.3% of defaults. By decile, the top 10% of customers by predicted PD capture 31.3% of actual defaults and the top 20% capture 50.9%. Tier default rates are similar in B and C (largest gap 1.5 percentage points), so the pattern is not specific to one partition. High-risk customers are 19.1% of scored customers. Mean predicted PD tracks the actual rate within each tier, but predicted PD is a model score and not a measured loss probability.

## 3. Segment profiles (repayment behaviour and credit lines)
| risk_segment   |   customers |   avg_credit_limit |   avg_age |   pct_late_in_sep |   avg_months_delinquent |   pct_over_limit |   avg_utilisation_sep |   pct_zero_payment_sep |
|:---------------|------------:|-------------------:|----------:|------------------:|------------------------:|-----------------:|----------------------:|-----------------------:|
| Low            |        5977 |          210920.19 |     35.51 |              1.82 |                    0.03 |             3.16 |                  0.37 |                   3.75 |
| Medium         |        3727 |          137541.64 |     35.51 |             16.50 |                    0.53 |            10.30 |                  0.41 |                  11.86 |
| High           |        2296 |          101084.49 |     35.88 |             84.84 |                    3.35 |            11.89 |                  0.58 |                  32.19 |

| risk_segment   |   median_limit_bal |   median_age |   median_months_delinquent |   median_utilisation_sep |
|:---------------|-------------------:|-------------:|---------------------------:|-------------------------:|
| Low            |          190000.00 |        34.00 |                       0.00 |                     0.24 |
| Medium         |          100000.00 |        34.00 |                       0.00 |                     0.13 |
| High           |           60000.00 |        34.00 |                       3.00 |                     0.64 |

Credit limits fall as predicted risk rises (average NT$ 210,920 in Low vs NT$ 101,084 in High). 84.8% of High-tier customers were late in September versus 1.8% in Low.

## 4. High-risk customer characteristics (High vs all other scored customers)
| grp      |   customers |   actual_default_rate |   avg_credit_limit |   avg_age |   pct_late_in_sep |   avg_months_delinquent |   pct_over_limit |   avg_utilisation_sep |   pct_zero_payment_sep |   pct_limit_up_to_50k |   pct_age_up_to_25 |
|:---------|------------:|----------------------:|-------------------:|----------:|------------------:|------------------------:|-----------------:|----------------------:|-----------------------:|----------------------:|-------------------:|
| High     |        2296 |                  0.57 |          101084.49 |     35.88 |             84.84 |                    3.35 |            11.89 |                  0.58 |                  32.19 |                 47.74 |              17.86 |
| Not High |        9704 |                  0.14 |          182737.81 |     35.51 |              7.46 |                    0.22 |             5.90 |                  0.39 |                   6.86 |                 20.56 |              11.78 |

Compared with other scored customers, High-tier customers are more often late in September (84.8% vs 7.5%), more often over their limit (11.9% vs 5.9%), and more often paid nothing in September (32.2% vs 6.9%). These are associations in this dataset, not causes.

## 5. Monitoring indicator summary (holdout comparison, not production)
| pillar      |   indicators |   green |   amber |   red | data_origin        | run_id                    |
|:------------|-------------:|--------:|--------:|------:|:-------------------|:--------------------------|
| inputs      |            4 |       3 |       1 |     0 | holdout_comparison | 2026-12-11T04:30:51+00:00 |
| performance |            7 |       7 |       0 |     0 | holdout_comparison | 2026-12-11T04:30:51+00:00 |
| predictions |            4 |       4 |       0 |     0 | holdout_comparison | 2026-12-11T04:30:51+00:00 |

## 6. What the results mean
- Behaviour dominates: recent repayment status, number of late months and payment of the September bill separate risk far more than balances or demographics (see Stage 4 single-variable AUC).
- Risk is concentrated: roughly one in five scored customers (High tier) accounts for about 50% of actual defaults, while the Low tier holds about half of customers but about 20% of defaults.
- Lower credit limits (31.8% default at <=50k) and the youngest and oldest age groups (26.7% at 21-25, 26.8% at 61+) show higher observed default (a U-shape by age). Average age is almost identical across tiers (35.5 to 35.9), so the tiers do not separate customers by age on average; they separate them by repayment behaviour and credit limit.

## 7. What a hypothetical risk analytics team could investigate
- Early-warning rules for customers one to two months late and for those paying nothing against a positive bill; check lead time versus the one-month outcome window.
- Whether the Medium tier (between Low and High) contains customers moving towards High, and whether tier migration over several months would add information (not testable here: single snapshot).
- Why lower credit limits default more: past underwriting, product type or customer mix; limits are issuer decisions and may reflect earlier risk views.
- The age pattern and the SEX/MARRIAGE/EDUCATION context tables for proxy effects and subgroup error rates, with governance review; no fairness conclusion is drawn here.
- Review thresholds against capacity and cost trade-offs using the business's own cost data (none exists in this dataset).

## 8. Limitations
- Single 2005 snapshot from Taiwan; no time dimension, no production banking experience is implied, and the findings may not transfer to other portfolios or periods.
- Tiers are rank-based; predicted PD is not claimed to be a calibrated loss probability (only the Stage 6 checks exist).
- Credit limits are lines granted, not outstanding exposure; no exposure at default, loss given default, losses or provisions are estimated.
- Only 12,000 customers have out-of-sample scores; development customers are excluded from model-based tables to avoid in-sample optimism.
- Observed group differences (including SEX, MARRIAGE, age) are descriptive associations and not evidence about causes or about the fairness of decisions.
- Small groups have wide uncertainty; the default definition and exact prediction time are not documented by UCI.
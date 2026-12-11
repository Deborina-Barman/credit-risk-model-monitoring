# Data Quality Report (Stage 3)

Raw file SHA-256: `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` (matches config). Seed: 42.

## Validation results
| Check | Status | Details |
|---|---|---|
| schema | PASS | 30000 rows x 25 cols; missing=[], unexpected=[], non-numeric=[] |
| missing_values | PASS | 0 missing cells |
| duplicates | WARN | dup IDs=0, fully duplicated rows=0, feature-identical extra rows=56 (108 rows involved) |
| target | PASS | values=[0, 1], default rate=0.2212 |
| numeric_ranges | PASS | 0 rule violations |
| categorical_values | WARN | 8 variable groups contain undocumented codes |
| outliers | INFO | Tukey fences at 3.0x IQR; descriptive only |
| domain_consistency | INFO | negative bills and bills above limit are kept |

## Feature-identical records
108 rows in 52 groups (sizes {2: 48, 3: 4}); groups spanning partitions: 27; groups with conflicting labels: 21.

| Eval partition | Rows | With twin in development | Same label | Share |
|---|---|---|---|---|
| reference | 6000 | 10 | 6 | 0.167% |
| monitoring | 6000 | 13 | 9 | 0.217% |

Impact: 23 of 12000 evaluation rows (0.192%) have a feature-identical twin in the development partition. Even if the model memorised every such row perfectly, the effect on any aggregate metric is limited to roughly this share of rows (negligible; 21 of 52 duplicate groups also carry conflicting labels, so memorisation would not even help); rows are retained and the exposure is documented. Metrics could be re-checked excluding these rows in Stage 5.

## Cleaning decisions
- **rename_target**: Shorter identifier; values unchanged. (rows affected: 0)
- **add_grouped_column**: Undocumented codes grouped in a NEW column; chosen after comparison on the development partition only (see category_sensitivity). (rows affected: 345)
- **add_grouped_column**: Undocumented codes grouped in a NEW column; chosen after comparison on the development partition only (see category_sensitivity). (rows affected: 54)
- **no_change**: Undocumented PAY codes (-2, 0), negative bills, over-limit bills and large amounts are plausible and are kept unchanged; scaling/capping is deferred to the modelling pipeline (fitted on development data only). (rows affected: 0)
- **no_rows_removed**: Feature-identical records (56 extra rows, 108 involved) are kept; exposure documented in the duplicate investigation. (rows affected: 0)

## Partitions
| Partition | Rows | Defaults | Default rate |
|---|---|---|---|
| development | 18000 | 3982 | 0.2212 |
| monitoring | 6000 | 1327 | 0.2212 |
| reference | 6000 | 1327 | 0.2212 |

## Category sensitivity (development partition only)
Selected groupings: {'EDUCATION': 'merge_to_others', 'MARRIAGE': 'raw'}. Evidence:

| column    | grouping              |   n_levels |   min_level_n |   mutual_info_bits | level_default_rates                                                       |   info_loss_vs_raw_pct |
|:----------|:----------------------|-----------:|--------------:|-------------------:|:--------------------------------------------------------------------------|-----------------------:|
| EDUCATION | raw                   |          7 |            12 |        0.00463832  | {0: 0.0, 1: 0.1936, 2: 0.2394, 3: 0.2449, 4: 0.0417, 5: 0.0608, 6: 0.129} |                0       |
| EDUCATION | merge_to_others       |          4 |           296 |        0.00447929  | {1: 0.1936, 2: 0.2394, 3: 0.2449, 4: 0.0608}                              |                3.42843 |
| EDUCATION | separate_undocumented |          5 |            72 |        0.00450576  | {0: 0.067, 1: 0.1936, 2: 0.2394, 3: 0.2449, 4: 0.0417}                    |                2.85791 |
| MARRIAGE  | raw                   |          4 |            37 |        0.000898693 | {0: 0.1081, 1: 0.2337, 2: 0.2097, 3: 0.2857}                              |                0       |
| MARRIAGE  | merge_to_others       |          3 |           233 |        0.00066009  | {1: 0.2337, 2: 0.2097, 3: 0.2575}                                         |               26.55    |

Pooled undocumented vs reference code (Fisher exact):

| column    | pooled_codes   |   reference_code |   pooled_n |   pooled_rate |   reference_n |   reference_rate |   fisher_p |
|:----------|:---------------|-----------------:|-----------:|--------------:|--------------:|-----------------:|-----------:|
| EDUCATION | [0, 5, 6]      |                4 |        224 |     0.0669643 |            72 |        0.0416667 |  0.576619  |
| MARRIAGE  | [0]            |                3 |         37 |     0.108108  |           196 |        0.285714  |  0.0240334 |

Final cleaned dataset: 30000 rows x 29 columns.

## Documented assumptions and limitations
1. **Prediction time.** We assume September 2005 information (PAY_0, BILL_AMT1, PAY_AMT1) is available before predicting the *following month's* default. UCI documents the April-September history and the target name ("default payment next month") but does **not** establish the precise operational prediction timestamp, nor how "default" is defined.
2. **Partition B has two uses.** It is (i) the final one-time holdout evaluation set and (ii) the PSI/baseline reference population. These are two uses of the *same* partition, not two independent validation datasets; the baseline scorecard and the monitoring reference therefore share sampling noise.
3. **Monitoring partition C is not later in time.** It is a random partition of one 2005 snapshot; no chronological or production drift can be inferred from it.
4. **Undocumented codes.** EDUCATION 0/5/6, MARRIAGE 0 and PAY -2/0 are not defined by UCI. Interpretations are assumptions. Originals are preserved; grouped versions are separate columns.
5. **Fairness.** SEX and MARRIAGE are excluded from the primary model's inputs (config) and kept for subgroup analysis. Exclusion does not guarantee fair outcomes: remaining variables (e.g. AGE, EDUCATION, LIMIT_BAL, repayment history) can act as proxies, and subgroup differences in default rates or error rates may still arise. This project makes no claim of legal or regulatory compliance.

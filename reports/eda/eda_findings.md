# EDA Findings (Stage 4)

**Scope:** all analysis below uses the **development partition only** (18,000 rows; 3,982 defaults; 22.12%). Reference and monitoring partitions were not read. The only full-dataset output is descriptive (30,000 rows, 22.12% default rate). Unusual values were preserved. Notebook: `notebooks/02_exploratory_analysis.ipynb`; figures: `reports/eda/figures/`; numbers: `eda_key_metrics.json`.

| # | Finding (development data) | Business reading |
|---|---|---|
| 1 | 22.12% default; imbalance 3.52 : 1; "always no default" is 77.9% accurate | Accuracy is uninformative; use AUC, PR-AUC, KS, recall |
| 2 | Default by limit quintile: 32.1% (≤ NT$50k) → 25.7% → 19.6% → 17.3% → 13.4% (> NT$270k) | Higher limits, lower risk; limits partly encode past underwriting |
| 3 | Default by age: 27.5% (21-25), ~20% (26-35), 21.4% (36-40), 22.8% (41-50), 25.1% (51-60), 25.5% (61+, n=145) | U-shaped; AGE needs binning or a non-linear model; AGE is sensitive |
| 4 | September status: default 12.1% (-2), 16.9% (-1), 12.8% (0), 33.5% (1), 69.7% (2), 72.6% (3+, n=266) | Strongest signal; non-monotonic below 0, so encode PAY as categorical |
| 5 | Months delinquent (of 6): 11.4% (0), 29.9% (1), 49.8% (3), 69.9% (6) | Persistent delinquency is the best single marker (AUC 0.731) |
| 6 | Median September payment NT$1,652 (defaulters) vs NT$2,500; bills similar (21.0k vs 22.7k) | Payment behaviour, not balance size, separates defaulters |
| 7 | Payment ratio: pays nothing 39.6% default (n=2,090) vs 13.7% when paying > bill | Strong behavioural feature candidate |
| 8 | Utilisation: 16.5% (0-25%) → 26.2% (75-100%) → 30.5% (> limit; 7.05% of customers) | Over-limit customers are high risk |
| 9 | Negative September bills: 354 (2.0%), default 16.4% | Plausibly credit balances; kept |
| 10 | Spearman among bills: 0.91 (Sep-Aug) → 0.73 (Sep-Apr); PAY_2~PAY_3 0.80; BILL_AMT1~LIMIT_BAL 0.05 | Collinear blocks; regularise/aggregate for logistic regression |
| 11 | Subgroups (descriptive): SEX 1 = 24.4%, 2 = 20.6%; EDUCATION grouped-4 = 6.1% (n=296); MARRIAGE 0 = 10.8% (n=37) | Raw associations only; for later subgroup checks, not feature selection |

## Potential predictive features (to be tested by CV on development in Stage 5)
Delinquency count, max delay, PAY_0/PAY_2/PAY_3, LIMIT_BAL, September payment and payment ratio, utilisation, over-limit flag; AGE (non-linear) and EDUCATION as weaker candidates. Single-variable rank AUC: N_MONTHS_DELINQ 0.731, MAX_DELAY 0.715, PAY_0 0.694, PAY_2 0.644, PAY_3 0.631, LIMIT_BAL 0.621, PAY_AMT1 0.611; every BILL_AMT ≈ 0.50-0.51; AGE 0.501. These guide but do not decide selection (no interactions, no non-linearity).

## Data limitations
- One 2005 snapshot from Taiwan: no time dimension, no income or product data.
- Undocumented codes (PAY -2/0, EDUCATION 0/5/6, MARRIAGE 0) rest on assumptions.
- Status 1 is almost absent from Aug-Apr (20, 2, 1, 0, 0 development customers vs 2,245 in September): unexplained coding quirk, not corrected.
- Sparse cells (PAY ≥ 4, age 61+, MARRIAGE 0) give unstable rates; correlations are not causal.
- The default definition and exact prediction timestamp are not documented by UCI.

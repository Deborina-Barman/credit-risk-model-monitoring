-- Credit risk analytics queries (SQLite). Data basis: 2005 UCI Taiwan dataset; not production data.
-- Actual defaults come from `customers`; predicted risk from `scores` (12,000 out-of-sample customers).

-- q01_total_customers: Total customer count.
SELECT COUNT(*) AS total_customers FROM customers;

-- q02_total_defaults: Total actual defaults (next month).
SELECT SUM(default_next_month) AS total_defaults FROM customers;

-- q03_overall_default_rate: Overall actual default rate.
SELECT AVG(default_next_month) AS default_rate FROM customers;

-- q04_default_by_limit_segment: Actual default rate by credit-limit band (NT$).
SELECT limit_segment, COUNT(*) AS customers, SUM(default_next_month) AS defaults, AVG(default_next_month) AS default_rate,
       AVG(LIMIT_BAL) AS avg_limit FROM v_customers_enriched GROUP BY limit_segment, limit_sort ORDER BY limit_sort;

-- q05_default_by_age_group: Actual default rate by age group.
SELECT age_group, COUNT(*) AS customers, SUM(default_next_month) AS defaults, AVG(default_next_month) AS default_rate
FROM v_customers_enriched GROUP BY age_group, age_sort ORDER BY age_sort;

-- q06_default_by_repayment_status: Actual default rate by September repayment status (PAY_0; 3+ pooled).
SELECT pay0_group AS september_status, COUNT(*) AS customers, SUM(default_next_month) AS defaults,
       AVG(default_next_month) AS default_rate FROM v_customers_enriched GROUP BY pay0_group ORDER BY MIN(PAY_0);

-- q07_customer_distribution_by_segment: Customer distribution by PREDICTED risk segment.
SELECT risk_segment, COUNT(*) AS customers, COUNT(*) * 1.0 / SUM(COUNT(*)) OVER () AS share_of_customers
FROM v_scored GROUP BY risk_segment ORDER BY CASE risk_segment WHEN 'Low' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END;

-- q08_high_risk_percentage: Percentage of scored customers in the predicted High segment.
SELECT 100.0 * AVG(risk_segment = 'High') AS high_risk_pct, SUM(risk_segment = 'High') AS high_risk_customers, COUNT(*) AS scored_customers FROM v_scored;

-- q09_default_concentration_by_segment: Where ACTUAL defaults sit, by PREDICTED segment (share, rate, lift).
WITH seg AS (SELECT risk_segment, COUNT(*) AS customers, SUM(default_next_month) AS defaults, AVG(predicted_probability) AS mean_predicted_pd
             FROM v_scored GROUP BY risk_segment)
SELECT risk_segment, customers, defaults, customers * 1.0 / SUM(customers) OVER () AS share_of_customers,
       defaults * 1.0 / SUM(defaults) OVER () AS share_of_defaults, defaults * 1.0 / customers AS actual_default_rate,
       mean_predicted_pd, (defaults * 1.0 / customers) / (SUM(defaults) OVER () * 1.0 / SUM(customers) OVER ()) AS lift
FROM seg ORDER BY CASE risk_segment WHEN 'Low' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END;

-- q10_monitoring_indicator_summary: Monitoring indicator status counts by pillar (latest run; labelled holdout comparison).
SELECT pillar, COUNT(*) AS indicators, SUM(status = 'GREEN') AS green, SUM(status = 'AMBER') AS amber, SUM(status = 'RED') AS red,
       MAX(data_origin) AS data_origin, MAX(run_id) AS run_id FROM monitoring_indicators
WHERE run_id = (SELECT MAX(run_id) FROM monitoring_indicators) GROUP BY pillar ORDER BY pillar;

-- b01_segment_profile: Profile of each predicted segment (credit LIMIT is a granted line, not exposure).
SELECT risk_segment, COUNT(*) AS customers, AVG(predicted_probability) AS mean_predicted_pd, AVG(default_next_month) AS actual_default_rate,
       AVG(LIMIT_BAL) AS avg_credit_limit, AVG(AGE) AS avg_age, AVG(PAY_0) AS avg_sep_status, 100.0 * AVG(PAY_0 >= 1) AS pct_late_in_sep,
       AVG(months_delinquent) AS avg_months_delinquent, 100.0 * AVG(months_delinquent >= 3) AS pct_3plus_late_months,
       100.0 * AVG(over_limit) AS pct_over_limit, AVG(utilisation_sep) AS avg_utilisation_sep, 100.0 * AVG(zero_payment_sep) AS pct_zero_payment_sep
FROM v_scored GROUP BY risk_segment ORDER BY CASE risk_segment WHEN 'Low' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END;

-- b02_segment_by_partition: Consistency of segment results between reference B and holdout C.
SELECT partition, risk_segment, COUNT(*) AS customers, COUNT(*) * 1.0 / SUM(COUNT(*)) OVER (PARTITION BY partition) AS share_in_partition,
       AVG(default_next_month) AS actual_default_rate FROM v_scored GROUP BY partition, risk_segment
ORDER BY partition, CASE risk_segment WHEN 'Low' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END;

-- b03_decile_gains: Gains by predicted-risk decile (decile 1 = highest predicted PD).
WITH d AS (SELECT default_next_month AS y, predicted_probability AS p, NTILE(10) OVER (ORDER BY predicted_probability DESC, ID) AS decile FROM v_scored),
g AS (SELECT decile, COUNT(*) AS customers, SUM(y) AS defaults, AVG(y) AS actual_default_rate, AVG(p) AS mean_predicted_pd FROM d GROUP BY decile)
SELECT decile, customers, defaults, actual_default_rate, mean_predicted_pd,
       SUM(customers) OVER (ORDER BY decile) * 1.0 / SUM(customers) OVER () AS cum_share_of_customers,
       SUM(defaults) OVER (ORDER BY decile) * 1.0 / SUM(defaults) OVER () AS cum_share_of_defaults FROM g ORDER BY decile;

-- b04_high_risk_vs_rest: High-risk segment versus all other scored customers.
SELECT CASE WHEN risk_segment = 'High' THEN 'High' ELSE 'Not High' END AS grp, COUNT(*) AS customers, AVG(default_next_month) AS actual_default_rate,
       AVG(LIMIT_BAL) AS avg_credit_limit, AVG(AGE) AS avg_age, 100.0 * AVG(PAY_0 >= 1) AS pct_late_in_sep, AVG(months_delinquent) AS avg_months_delinquent,
       100.0 * AVG(over_limit) AS pct_over_limit, AVG(utilisation_sep) AS avg_utilisation_sep, 100.0 * AVG(zero_payment_sep) AS pct_zero_payment_sep,
       100.0 * AVG(LIMIT_BAL <= 50000) AS pct_limit_up_to_50k, 100.0 * AVG(AGE <= 25) AS pct_age_up_to_25
FROM v_scored GROUP BY grp ORDER BY grp;

-- b05_segment_by_status: Predicted segment mix within each September status (links model output to behaviour).
SELECT pay0_group AS september_status, risk_segment, COUNT(*) AS customers, COUNT(*) * 1.0 / SUM(COUNT(*)) OVER (PARTITION BY pay0_group) AS share_within_status,
       AVG(default_next_month) AS actual_default_rate FROM v_scored GROUP BY pay0_group, risk_segment ORDER BY MIN(PAY_0), CASE risk_segment WHEN 'Low' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END;

-- b06_subgroup_context: Descriptive subgroup view (SEX, MARRIAGE and EDUCATION are not used as model inputs for SEX/MARRIAGE); associations only.
SELECT 'SEX' AS variable, CAST(SEX AS TEXT) AS grp, COUNT(*) AS customers, 100.0 * AVG(risk_segment = 'High') AS pct_high_risk, AVG(default_next_month) AS actual_default_rate FROM v_scored GROUP BY SEX
UNION ALL SELECT 'MARRIAGE', CAST(MARRIAGE AS TEXT), COUNT(*), 100.0 * AVG(risk_segment = 'High'), AVG(default_next_month) FROM v_scored GROUP BY MARRIAGE
UNION ALL SELECT 'EDUCATION_GRP', CAST(EDUCATION_GRP AS TEXT), COUNT(*), 100.0 * AVG(risk_segment = 'High'), AVG(default_next_month) FROM v_scored GROUP BY EDUCATION_GRP
ORDER BY 1, 2;

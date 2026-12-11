"""SQLite analytics database: schema, idempotent loading, validation and named SQL queries.

All data come from the 2005 UCI Taiwan dataset (30,000 customers). Scores exist only for the 12,000
out-of-sample customers in partitions B (reference) and C (monitoring); the development partition has no saved
out-of-sample scores, so model-based queries use `scores`, descriptive queries use all 30,000.
Actual default (`default_next_month`) and predicted risk (`predicted_probability`, `risk_segment`) are kept in
separate columns and are never mixed.
"""
import datetime as dt
import hashlib
import sqlite3
from pathlib import Path
import pandas as pd

PAY, BILL, PAYAMT = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"], [f"BILL_AMT{i}" for i in range(1, 7)], [f"PAY_AMT{i}" for i in range(1, 7)]
CUSTOMER_COLUMNS = ["ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", *PAY, *BILL, *PAYAMT,
                    "default_next_month", "EDUCATION_GRP", "partition"]
SCORE_COLUMNS = ["ID", "partition", "model_name", "model_version", "predicted_probability", "risk_segment", "predicted_class"]
INDICATOR_COLUMNS = ["run_id", "pillar", "indicator", "reference", "monitoring", "change", "amber", "red", "status", "data_origin"]
SEGMENTS = ("Low", "Medium", "High")

SCHEMA_SQL = f"""
DROP VIEW IF EXISTS v_scored; DROP VIEW IF EXISTS v_customers_enriched;
DROP TABLE IF EXISTS monitoring_indicators; DROP TABLE IF EXISTS scores; DROP TABLE IF EXISTS customers; DROP TABLE IF EXISTS db_metadata;
CREATE TABLE customers (
  ID INTEGER PRIMARY KEY, LIMIT_BAL REAL NOT NULL CHECK (LIMIT_BAL > 0),
  SEX INTEGER NOT NULL, EDUCATION INTEGER NOT NULL, MARRIAGE INTEGER NOT NULL,
  AGE INTEGER NOT NULL CHECK (AGE BETWEEN 18 AND 100),
  {', '.join(f'{c} INTEGER NOT NULL' for c in PAY)},
  {', '.join(f'{c} REAL NOT NULL' for c in BILL)},
  {', '.join(f'{c} REAL NOT NULL CHECK ({c} >= 0)' for c in PAYAMT)},
  default_next_month INTEGER NOT NULL CHECK (default_next_month IN (0, 1)),
  EDUCATION_GRP INTEGER NOT NULL,
  partition TEXT NOT NULL CHECK (partition IN ('development', 'reference', 'monitoring')));
CREATE TABLE scores (
  ID INTEGER NOT NULL REFERENCES customers (ID), partition TEXT NOT NULL CHECK (partition IN ('reference', 'monitoring')),
  model_name TEXT NOT NULL, model_version TEXT NOT NULL,
  predicted_probability REAL NOT NULL CHECK (predicted_probability BETWEEN 0 AND 1),
  risk_segment TEXT NOT NULL CHECK (risk_segment IN ('Low', 'Medium', 'High')),
  predicted_class INTEGER NOT NULL CHECK (predicted_class IN (0, 1)),
  PRIMARY KEY (ID, model_name, model_version));
CREATE TABLE monitoring_indicators (
  run_id TEXT NOT NULL, pillar TEXT NOT NULL, indicator TEXT NOT NULL, reference REAL, monitoring REAL, change REAL,
  amber REAL, red REAL, status TEXT NOT NULL CHECK (status IN ('GREEN', 'AMBER', 'RED', 'NA')), data_origin TEXT NOT NULL,
  PRIMARY KEY (run_id, pillar, indicator));
CREATE TABLE db_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
-- Segment definitions are fixed bands (right-inclusive) documented in the report.
CREATE VIEW v_customers_enriched AS
SELECT c.*,
  CASE WHEN AGE <= 25 THEN '21-25' WHEN AGE <= 30 THEN '26-30' WHEN AGE <= 35 THEN '31-35' WHEN AGE <= 40 THEN '36-40'
       WHEN AGE <= 50 THEN '41-50' WHEN AGE <= 60 THEN '51-60' ELSE '61+' END AS age_group,
  CASE WHEN AGE <= 25 THEN 1 WHEN AGE <= 30 THEN 2 WHEN AGE <= 35 THEN 3 WHEN AGE <= 40 THEN 4 WHEN AGE <= 50 THEN 5 WHEN AGE <= 60 THEN 6 ELSE 7 END AS age_sort,
  CASE WHEN LIMIT_BAL <= 50000 THEN '<=50k' WHEN LIMIT_BAL <= 100000 THEN '50-100k' WHEN LIMIT_BAL <= 180000 THEN '100-180k'
       WHEN LIMIT_BAL <= 270000 THEN '180-270k' ELSE '>270k' END AS limit_segment,
  CASE WHEN LIMIT_BAL <= 50000 THEN 1 WHEN LIMIT_BAL <= 100000 THEN 2 WHEN LIMIT_BAL <= 180000 THEN 3 WHEN LIMIT_BAL <= 270000 THEN 4 ELSE 5 END AS limit_sort,
  (PAY_0 >= 1) + (PAY_2 >= 1) + (PAY_3 >= 1) + (PAY_4 >= 1) + (PAY_5 >= 1) + (PAY_6 >= 1) AS months_delinquent,
  CASE WHEN BILL_AMT1 > LIMIT_BAL THEN 1 ELSE 0 END AS over_limit,
  BILL_AMT1 * 1.0 / LIMIT_BAL AS utilisation_sep,
  CASE WHEN BILL_AMT1 > 0 AND PAY_AMT1 = 0 THEN 1 ELSE 0 END AS zero_payment_sep,
  CASE WHEN PAY_0 >= 3 THEN '3+' ELSE CAST(PAY_0 AS TEXT) END AS pay0_group
FROM customers c;
CREATE VIEW v_scored AS
SELECT e.*, s.model_name, s.model_version, s.predicted_probability, s.risk_segment, s.predicted_class
FROM v_customers_enriched e JOIN scores s ON s.ID = e.ID;
"""

QUERIES = {
 # ---- Part A: portfolio descriptives (all 30,000 customers, ACTUAL defaults) ----
 "q01_total_customers": ("Total customer count.", "SELECT COUNT(*) AS total_customers FROM customers;"),
 "q02_total_defaults": ("Total actual defaults (next month).", "SELECT SUM(default_next_month) AS total_defaults FROM customers;"),
 "q03_overall_default_rate": ("Overall actual default rate.", "SELECT AVG(default_next_month) AS default_rate FROM customers;"),
 "q04_default_by_limit_segment": ("Actual default rate by credit-limit band (NT$).",
    "SELECT limit_segment, COUNT(*) AS customers, SUM(default_next_month) AS defaults, AVG(default_next_month) AS default_rate,\n"
    "       AVG(LIMIT_BAL) AS avg_limit FROM v_customers_enriched GROUP BY limit_segment, limit_sort ORDER BY limit_sort;"),
 "q05_default_by_age_group": ("Actual default rate by age group.",
    "SELECT age_group, COUNT(*) AS customers, SUM(default_next_month) AS defaults, AVG(default_next_month) AS default_rate\n"
    "FROM v_customers_enriched GROUP BY age_group, age_sort ORDER BY age_sort;"),
 "q06_default_by_repayment_status": ("Actual default rate by September repayment status (PAY_0; 3+ pooled).",
    "SELECT pay0_group AS september_status, COUNT(*) AS customers, SUM(default_next_month) AS defaults,\n"
    "       AVG(default_next_month) AS default_rate FROM v_customers_enriched GROUP BY pay0_group ORDER BY MIN(PAY_0);"),
 # ---- predicted risk segments (12,000 out-of-sample scored customers: partitions B and C) ----
 "q07_customer_distribution_by_segment": ("Customer distribution by PREDICTED risk segment.",
    "SELECT risk_segment, COUNT(*) AS customers, COUNT(*) * 1.0 / SUM(COUNT(*)) OVER () AS share_of_customers\n"
    "FROM v_scored GROUP BY risk_segment ORDER BY CASE risk_segment WHEN 'Low' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END;"),
 "q08_high_risk_percentage": ("Percentage of scored customers in the predicted High segment.",
    "SELECT 100.0 * AVG(risk_segment = 'High') AS high_risk_pct, SUM(risk_segment = 'High') AS high_risk_customers, COUNT(*) AS scored_customers FROM v_scored;"),
 "q09_default_concentration_by_segment": ("Where ACTUAL defaults sit, by PREDICTED segment (share, rate, lift).",
    "WITH seg AS (SELECT risk_segment, COUNT(*) AS customers, SUM(default_next_month) AS defaults, AVG(predicted_probability) AS mean_predicted_pd\n"
    "             FROM v_scored GROUP BY risk_segment)\n"
    "SELECT risk_segment, customers, defaults, customers * 1.0 / SUM(customers) OVER () AS share_of_customers,\n"
    "       defaults * 1.0 / SUM(defaults) OVER () AS share_of_defaults, defaults * 1.0 / customers AS actual_default_rate,\n"
    "       mean_predicted_pd, (defaults * 1.0 / customers) / (SUM(defaults) OVER () * 1.0 / SUM(customers) OVER ()) AS lift\n"
    "FROM seg ORDER BY CASE risk_segment WHEN 'Low' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END;"),
 "q10_monitoring_indicator_summary": ("Monitoring indicator status counts by pillar (latest run; labelled holdout comparison).",
    "SELECT pillar, COUNT(*) AS indicators, SUM(status = 'GREEN') AS green, SUM(status = 'AMBER') AS amber, SUM(status = 'RED') AS red,\n"
    "       MAX(data_origin) AS data_origin, MAX(run_id) AS run_id FROM monitoring_indicators\n"
    "WHERE run_id = (SELECT MAX(run_id) FROM monitoring_indicators) GROUP BY pillar ORDER BY pillar;"),
 # ---- Part B: segment analytics ----
 "b01_segment_profile": ("Profile of each predicted segment (credit LIMIT is a granted line, not exposure).",
    "SELECT risk_segment, COUNT(*) AS customers, AVG(predicted_probability) AS mean_predicted_pd, AVG(default_next_month) AS actual_default_rate,\n"
    "       AVG(LIMIT_BAL) AS avg_credit_limit, AVG(AGE) AS avg_age, AVG(PAY_0) AS avg_sep_status, 100.0 * AVG(PAY_0 >= 1) AS pct_late_in_sep,\n"
    "       AVG(months_delinquent) AS avg_months_delinquent, 100.0 * AVG(months_delinquent >= 3) AS pct_3plus_late_months,\n"
    "       100.0 * AVG(over_limit) AS pct_over_limit, AVG(utilisation_sep) AS avg_utilisation_sep, 100.0 * AVG(zero_payment_sep) AS pct_zero_payment_sep\n"
    "FROM v_scored GROUP BY risk_segment ORDER BY CASE risk_segment WHEN 'Low' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END;"),
 "b02_segment_by_partition": ("Consistency of segment results between reference B and holdout C.",
    "SELECT partition, risk_segment, COUNT(*) AS customers, COUNT(*) * 1.0 / SUM(COUNT(*)) OVER (PARTITION BY partition) AS share_in_partition,\n"
    "       AVG(default_next_month) AS actual_default_rate FROM v_scored GROUP BY partition, risk_segment\n"
    "ORDER BY partition, CASE risk_segment WHEN 'Low' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END;"),
 "b03_decile_gains": ("Gains by predicted-risk decile (decile 1 = highest predicted PD).",
    "WITH d AS (SELECT default_next_month AS y, predicted_probability AS p, NTILE(10) OVER (ORDER BY predicted_probability DESC, ID) AS decile FROM v_scored),\n"
    "g AS (SELECT decile, COUNT(*) AS customers, SUM(y) AS defaults, AVG(y) AS actual_default_rate, AVG(p) AS mean_predicted_pd FROM d GROUP BY decile)\n"
    "SELECT decile, customers, defaults, actual_default_rate, mean_predicted_pd,\n"
    "       SUM(customers) OVER (ORDER BY decile) * 1.0 / SUM(customers) OVER () AS cum_share_of_customers,\n"
    "       SUM(defaults) OVER (ORDER BY decile) * 1.0 / SUM(defaults) OVER () AS cum_share_of_defaults FROM g ORDER BY decile;"),
 "b04_high_risk_vs_rest": ("High-risk segment versus all other scored customers.",
    "SELECT CASE WHEN risk_segment = 'High' THEN 'High' ELSE 'Not High' END AS grp, COUNT(*) AS customers, AVG(default_next_month) AS actual_default_rate,\n"
    "       AVG(LIMIT_BAL) AS avg_credit_limit, AVG(AGE) AS avg_age, 100.0 * AVG(PAY_0 >= 1) AS pct_late_in_sep, AVG(months_delinquent) AS avg_months_delinquent,\n"
    "       100.0 * AVG(over_limit) AS pct_over_limit, AVG(utilisation_sep) AS avg_utilisation_sep, 100.0 * AVG(zero_payment_sep) AS pct_zero_payment_sep,\n"
    "       100.0 * AVG(LIMIT_BAL <= 50000) AS pct_limit_up_to_50k, 100.0 * AVG(AGE <= 25) AS pct_age_up_to_25\n"
    "FROM v_scored GROUP BY grp ORDER BY grp;"),
 "b05_segment_by_status": ("Predicted segment mix within each September status (links model output to behaviour).",
    "SELECT pay0_group AS september_status, risk_segment, COUNT(*) AS customers, COUNT(*) * 1.0 / SUM(COUNT(*)) OVER (PARTITION BY pay0_group) AS share_within_status,\n"
    "       AVG(default_next_month) AS actual_default_rate FROM v_scored GROUP BY pay0_group, risk_segment ORDER BY MIN(PAY_0), CASE risk_segment WHEN 'Low' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END;"),
 "b06_subgroup_context": ("Descriptive subgroup view (SEX, MARRIAGE and EDUCATION are not used as model inputs for SEX/MARRIAGE); associations only.",
    "SELECT 'SEX' AS variable, CAST(SEX AS TEXT) AS grp, COUNT(*) AS customers, 100.0 * AVG(risk_segment = 'High') AS pct_high_risk, AVG(default_next_month) AS actual_default_rate FROM v_scored GROUP BY SEX\n"
    "UNION ALL SELECT 'MARRIAGE', CAST(MARRIAGE AS TEXT), COUNT(*), 100.0 * AVG(risk_segment = 'High'), AVG(default_next_month) FROM v_scored GROUP BY MARRIAGE\n"
    "UNION ALL SELECT 'EDUCATION_GRP', CAST(EDUCATION_GRP AS TEXT), COUNT(*), 100.0 * AVG(risk_segment = 'High'), AVG(default_next_month) FROM v_scored GROUP BY EDUCATION_GRP\n"
    "ORDER BY 1, 2;"),
}


def connect(db_path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path)); conn.execute("PRAGMA foreign_keys = ON"); return conn


def create_schema(conn):
    conn.executescript(SCHEMA_SQL)


def _py(v):
    return v.item() if hasattr(v, "item") else v


def _insert(conn, table, df, cols):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{table}: missing columns {missing}")
    rows = [tuple(_py(v) for v in r) for r in df[cols].itertuples(index=False, name=None)]
    conn.executemany(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", rows)


def _statements(script):
    body = "\n".join(l for l in script.splitlines() if not l.strip().startswith("--"))
    return [x.strip() for x in body.split(";") if x.strip()]


def load_database(conn, customers, scores, indicators, metadata=None):
    """Atomic, idempotent rebuild: schema + data in ONE transaction. Any error (missing column, constraint, duplicate key)
    rolls everything back, leaving the previous database contents intact. Primary keys prevent duplicate records."""
    old = conn.isolation_level
    conn.isolation_level = None                                  # manual transaction control
    try:
        conn.execute("BEGIN")
        for stmt in _statements(SCHEMA_SQL):
            conn.execute(stmt)
        _insert(conn, "customers", customers, CUSTOMER_COLUMNS)
        _insert(conn, "scores", scores, SCORE_COLUMNS)
        _insert(conn, "monitoring_indicators", indicators, INDICATOR_COLUMNS)
        meta = {"built_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "data_basis": "2005 UCI Default of Credit Card Clients (Taiwan); not production banking data", **(metadata or {})}
        conn.executemany("INSERT INTO db_metadata (key, value) VALUES (?, ?)", [(k, str(v)) for k, v in meta.items()])
        conn.execute("COMMIT")
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.isolation_level = old


def validate_database(conn, cutoffs=None, expected_customers=None, expected_scored=None):
    """Integrity checks; returns a list of {check, passed, detail}."""
    q = lambda s: conn.execute(s).fetchone()[0]
    ch = []
    add = lambda name, ok, detail="": ch.append({"check": name, "passed": bool(ok), "detail": str(detail)})
    n_c, n_s = q("SELECT COUNT(*) FROM customers"), q("SELECT COUNT(*) FROM scores")
    add("customers: no duplicate IDs", q("SELECT COUNT(*) - COUNT(DISTINCT ID) FROM customers") == 0)
    add("scores: no duplicate (ID, model, version)", q("SELECT COUNT(*) - COUNT(DISTINCT ID || model_name || model_version) FROM scores") == 0)
    add("scores: every ID exists in customers", q("SELECT COUNT(*) FROM scores WHERE ID NOT IN (SELECT ID FROM customers)") == 0)
    add("scores: only reference/monitoring partitions and matching customer partition",
        q("SELECT COUNT(*) FROM scores s JOIN customers c ON c.ID = s.ID WHERE s.partition <> c.partition OR s.partition = 'development'") == 0)
    add("scores: probabilities within [0, 1]", q("SELECT COUNT(*) FROM scores WHERE predicted_probability < 0 OR predicted_probability > 1") == 0)
    add("customers: target is binary and non-null", q("SELECT COUNT(*) FROM customers WHERE default_next_month NOT IN (0, 1) OR default_next_month IS NULL") == 0)
    if expected_customers is not None:
        add("customers: expected row count", n_c == expected_customers, f"{n_c} vs {expected_customers}")
    if expected_scored is not None:
        add("scores: expected row count", n_s == expected_scored, f"{n_s} vs {expected_scored}")
    if cutoffs:
        bad = q(f"SELECT COUNT(*) FROM scores WHERE risk_segment <> CASE WHEN predicted_probability >= {cutoffs['medium_high']} THEN 'High' "
                f"WHEN predicted_probability >= {cutoffs['low_medium']} THEN 'Medium' ELSE 'Low' END")
        add("scores: segments consistent with frozen cutoffs", bad == 0, f"{bad} mismatches")
    add("monitoring_indicators: not empty", q("SELECT COUNT(*) FROM monitoring_indicators") > 0)
    return ch


def fetch(conn, name, **params) -> pd.DataFrame:
    """Run a named query from QUERIES and return a DataFrame."""
    if name not in QUERIES:
        raise KeyError(f"Unknown query: {name}")
    return pd.read_sql_query(QUERIES[name][1], conn, params=params or None)


def export_sql_file(path):
    """Write all analytics queries to a readable .sql file."""
    lines = ["-- Credit risk analytics queries (SQLite). Data basis: 2005 UCI Taiwan dataset; not production data.",
             "-- Actual defaults come from `customers`; predicted risk from `scores` (12,000 out-of-sample customers).", ""]
    for k, (desc, sql) in QUERIES.items():
        lines += [f"-- {k}: {desc}", sql, ""]
    Path(path).parent.mkdir(parents=True, exist_ok=True); Path(path).write_text("\n".join(lines))

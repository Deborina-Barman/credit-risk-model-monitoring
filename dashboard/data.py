"""Read-only access to saved project outputs. The dashboard never recomputes KPIs or retrains models."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]


class DashboardDataError(Exception):
    """A required project output is missing or unreadable."""


def _resolve(rel: str) -> Path:
    p = ROOT / rel
    if not p.exists():
        raise DashboardDataError(f"Missing output file: `{rel}`. Generate it with the pipeline step described in the README ('How to run the pipeline').")
    return p


@st.cache_data(show_spinner=False)
def _json(path: str, mtime: float):
    return json.loads(Path(path).read_text())


@st.cache_data(show_spinner=False)
def _csv(path: str, mtime: float):
    return pd.read_csv(path)


def read_json(rel: str) -> dict:
    p = _resolve(rel)
    try:
        return _json(str(p), p.stat().st_mtime)
    except json.JSONDecodeError as e:
        raise DashboardDataError(f"`{rel}` is not valid JSON: {e}") from e


def read_csv(rel: str) -> pd.DataFrame:
    p = _resolve(rel)
    try:
        return _csv(str(p), p.stat().st_mtime)
    except Exception as e:
        raise DashboardDataError(f"`{rel}` could not be read: {e}") from e


def model_names() -> dict:
    """Selected and comparison model names, taken from saved metadata (not hardcoded)."""
    meta = read_json("models/model_metadata.json")
    return {"meta": meta, "selected": meta["selected_model"], "comparison": read_json("reports/model_performance/selection_decision.json")["best_lr"]}


def scorecard(name: str) -> dict:
    return read_json(f"reports/model_performance/scorecard_{name}_v1.0_reference.json")


def sql_result(name: str) -> pd.DataFrame:
    return read_csv(f"reports/risk_analytics/sql_results/{name}.csv")


def optional_json(rel: str):
    try:
        return read_json(rel)
    except DashboardDataError:
        return None

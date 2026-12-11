"""Shared UI helpers."""
import matplotlib.pyplot as plt
import streamlit as st

PAGES = ["Executive Overview", "Model Performance", "Model Monitoring", "Risk Analytics", "Data Quality & QA/QC"]
ICON = {"GREEN": "🟢", "AMBER": "🟠", "RED": "🔴", "NA": "⚪", "PASS": "🟢", "WARN": "🟠", "FAIL": "🔴", "INFO": "🔵"}
BLUE, RED, GREY = "#3b6ea5", "#c0504d", "#8c8c8c"
SEG_COLOR = {"Low": "#4c9f70", "Medium": "#e0a030", "High": "#c0504d"}

BASIS = ("Static dashboard over saved outputs of an educational project built on the **2005 UCI Default of Credit Card Clients dataset (Taiwan)**. "
         "It is **not a live production system** and implies no production banking experience.")
HOLDOUT = ("Monitoring comparisons here are **random holdout comparisons** (reference B vs holdout C, both partitions of the same 2005 snapshot): "
           "not a later production period.")
NO_SIM = ("**Simulated stress-test scenarios:** none have been run in this project, so nothing on this dashboard is simulated. If added later, "
          "they would be stored with `data_origin = simulated_stress_test` and shown separately from historical results.")


def status_text(s: str) -> str:
    return f"{ICON.get(s, '⚪')} {s}"


def pct(x, d=1):
    return "n/a" if x is None else f"{x * 100:.{d}f}%"


def num(x, d=4):
    return "n/a" if x is None else f"{x:.{d}f}"


def kpis(items, cols=None):
    """items: [(label, value, help-or-None)] rendered as metric cards."""
    cs = st.columns(cols or len(items))
    for c, (label, value, hlp) in zip(cs, items):
        c.metric(label, value, help=hlp)


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def with_status_icons(df, col="status"):
    d = df.copy()
    if col in d:
        d[col] = d[col].map(status_text)
    return d

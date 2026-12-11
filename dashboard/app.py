"""Credit Risk Model Monitoring & Performance Analytics: static Streamlit dashboard over saved outputs.
Launch from the project root:  streamlit run dashboard/app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st

from dashboard import ui
from dashboard.data import DashboardDataError
from dashboard.views import monitoring, overview, performance, quality, risk

st.set_page_config(page_title="Credit Risk Model Monitoring", page_icon="📊", layout="wide")
VIEWS = {"Executive Overview": overview, "Model Performance": performance, "Model Monitoring": monitoring,
         "Risk Analytics": risk, "Data Quality & QA/QC": quality}

st.sidebar.title("Credit Risk Monitoring")
page = st.sidebar.radio("Navigate", ui.PAGES, key="page")
st.sidebar.caption("2005 UCI Taiwan dataset · educational project · static outputs, not a live production system")
st.title(page)
try:
    VIEWS[page].render()
except DashboardDataError as e:
    st.error(f"Required project output is unavailable. {e}")
except Exception as e:  # unexpected: show clearly instead of a blank page
    st.error("The page could not be rendered because of an unexpected error.")
    st.exception(e)

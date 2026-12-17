"""LogPulse ops console. Start with start_console.bat, or:  streamlit run app/console.py"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="LogPulse Ops Console", layout="wide", initial_sidebar_state="expanded")

from app import console_ui as ui  # noqa: E402

res = ui.resources()
replay_id, now = ui.sidebar(res)
st.session_state["ctx"] = (replay_id, now)

nav = st.navigation([
    st.Page("pages/p1_service_health.py", title="1  Service Health", default=True, url_path="health"),
    st.Page("pages/p2_service_detail.py", title="2  Service Detail", url_path="detail"),
    st.Page("pages/p3_condition_explorer.py", title="3  Condition Explorer", url_path="conditions"),
    st.Page("pages/p4_incidents.py", title="4  Incidents", url_path="incidents"),
    st.Page("pages/p5_ask_logpulse.py", title="5  Ask LogPulse", url_path="ask"),
    st.Page("pages/p6_evaluation.py", title="6  Evaluation", url_path="evaluation"),
    st.Page("pages/p7_analysis.py", title="7  Analysis", url_path="analysis"),
])
nav.run()

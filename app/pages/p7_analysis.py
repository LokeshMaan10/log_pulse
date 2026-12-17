"""Page 7: Analysis. The Day 1 analysis dashboard (EDA, trends, anomalies, early signals), unchanged."""
import runpy
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def render():
    keep = st.set_page_config
    st.set_page_config = lambda *a, **k: None          # the console already set the page config
    try:
        runpy.run_path(str(ROOT / "app" / "dashboard.py"), run_name="__main__")
    finally:
        st.set_page_config = keep


if __name__ == "__main__":
    render()

"""Page 6: Evaluation. Every number here is read from a saved evaluation file; nothing is computed on this page."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app import console_data as cd  # noqa: E402
from app import console_ui as ui  # noqa: E402


def data():
    return cd.evaluation_numbers()


def _df(rows):
    return pd.DataFrame(rows) if rows else pd.DataFrame()


@st.cache_data(show_spinner=False)
def cached():
    return data()


def render():
    ev = cached()
    st.subheader("Evaluation")
    st.caption("Saved results. Labels and simulator ground truth are used here only, never by the detectors.")
    a, b = ev["phase_a"], ev["phase_b"]
    st.markdown("#### Real logs (BGL test period) " + ui.data_badge("REAL"), unsafe_allow_html=True)
    if ev["bgl"] is not None:
        cols = ["alerts", "episode_recall", "recall_ge100", "precision", "false_alarms_per_active_day", "median_alert_ready_min"]
        st.dataframe(ev["bgl"][cols].round(3), width="stretch")
    if b.get("bgl_test"):
        t = b["bgl_test"]
        st.caption(f"Incidents: {t['anomaly_windows']} anomaly windows compress to {t['incidents']} incidents ({t['compression_ratio']}x), "
                   f"{t['incidents_per_day']} per day; {t['episodes_covered_share']:.1%} of failure episodes covered.")
    st.markdown("#### Simulated scenarios " + ui.data_badge("SIMULATED"), unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        st.markdown("**Incident correlation**")
        st.dataframe(_df(b.get("summary")), width="stretch", hide_index=True)
        fa = a.get("false_alarms") or {}
        if fa:
            st.caption(f"Metric false alarms: {fa['metric_false_alarms_per_day']}/day over {fa['test_days']} test days; "
                       f"{fa['quiet_snapshots_with_forecast_badge']} of {fa['quiet_snapshots']} quiet snapshots showed a forecast badge.")
    with right:
        st.markdown("**Forecast lead before breach and failure**")
        f = _df(a.get("forecast"))
        if not f.empty:
            st.dataframe(f[["id", "difficulty", "lead_before_breach_min", "lead_before_failure_min", "median_eta_error_min"]], width="stretch",
                         hide_index=True, height=250)
    st.markdown("#### Agent")
    ag, bm = ev["agent"], ev["benchmark"]
    if ag:
        rows = [{"mode": k, **v} for k, v in (ag.get("summary") or {}).items()]
        st.dataframe(_df(rows), width="stretch", hide_index=True)
    else:
        st.info("Agent golden tests not run yet.")
    if bm:
        st.dataframe(_df(bm.get("models") or [bm]), width="stretch", hide_index=True)
    else:
        st.markdown(ui.badge("pending", "warn") + " Local LLM benchmark not run yet (model not installed).", unsafe_allow_html=True)


if __name__ == "__main__":
    render()

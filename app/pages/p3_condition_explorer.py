"""Page 3: Condition Explorer. Which services or hosts match metric conditions, now or over a range (SIMULATED)."""
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app import console_data as cd  # noqa: E402
from app import console_ui as ui  # noqa: E402
from src.common import config  # noqa: E402

C = cd.COLORS
OPS = [">", ">=", "<", "<=", "x_baseline>", "z>"]
OP_HELP = {"x_baseline>": "times the usual level at this hour", "z>": "standard deviations above the usual level"}
METRICS = list(cd.KEY_METRICS)


def data(res, replay_id, now, preset="CPU > 80%", mode="now", window_min=15, range_min=120, group_by="service", agg="max", conditions=None, logic=None):
    p = config.CONDITION_PRESETS[preset]
    conds, logic = conditions or p["conditions"], logic or p["logic"]
    now = pd.Timestamp(now)
    return cd.run_conditions(res, conds, logic, mode, now, start=now - pd.Timedelta(minutes=range_min), end=now, window_min=window_min,
                             group_by=group_by, agg=agg)


def chart(r):
    fig = go.Figure()
    for m in r["matches"][:6]:
        s = pd.DataFrame(m["series"], columns=["ts", "v"])
        fig.add_trace(go.Scatter(x=pd.to_datetime(s["ts"]), y=s["v"], mode="lines", name=m["entity"]))
    fig.update_layout(height=230, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.15))
    return fig


def render():
    res = ui.resources()
    replay_id, now = st.session_state["ctx"]
    st.subheader("Condition explorer")
    st.markdown(ui.data_badge("SIMULATED") + ' <span class="lp-small">service metrics only; the answer is as of the replay clock</span>', unsafe_allow_html=True)
    ui.qp_once("preset", "preset")
    ui.qp_once("when", "when")
    top = st.columns([2, 1, 1, 1, 1])
    preset = top[0].selectbox("Preset", list(config.CONDITION_PRESETS) + ["Custom"], key="preset")
    mode = top[1].radio("When", ["now", "range"], horizontal=True, key="when")
    window = top[2].number_input("Window (min)", 1, 240, 15, key="win", disabled=mode == "range")
    span = top[3].number_input("Range (min back)", 5, 1440, 120, step=15, key="span", disabled=mode == "now")
    group_by = top[4].radio("Group by", ["service", "host"], horizontal=True, key="group")
    conds, logic = None, None
    if preset == "Custom":
        n = st.number_input("Conditions", 1, 3, 1, key="ncond")
        logic = st.radio("Combine", ["AND", "OR"], horizontal=True, key="logic")
        conds = []
        for i in range(int(n)):
            a, b, c = st.columns([2, 1, 1])
            m = a.selectbox("Metric", METRICS, key=f"m{i}", format_func=lambda x: cd.LABELS[x])
            o = b.selectbox("Op", OPS, key=f"o{i}", help=str(OP_HELP))
            v = c.number_input("Value", value=80.0 if o == ">" else 3.0, key=f"v{i}")
            conds.append({"metric": m, "op": o, "value": v})
    agg = st.selectbox("Aggregate over the window", ["max", "mean", "last", "p95"], key="agg") if mode == "now" else "max"
    r, secs = ui.timed(data, res, replay_id, now, preset if preset != "Custom" else "CPU > 80%", mode, int(window), int(span), group_by, agg, conds, logic)
    st.markdown(f"**{' ' + r['logic'] + ' ' if len(r['conditions']) > 1 else ''}{'; '.join(r['conditions'])}**, {r['start'][11:16]} to {r['end'][11:16]}: "
                f"**{len(r['matches'])}** of {r['n_entities']} {group_by}s match.")
    if r["no_match"]:
        st.markdown(ui.badge("none", "ok") + " Nothing matches at this time.", unsafe_allow_html=True)
    else:
        t = cd.conditions_table(r)
        if mode == "now":
            t = t.drop(columns=["first breach", "last breach"], errors="ignore")
        st.dataframe(t, width="stretch", hide_index=True, height=min(60 + 36 * len(t), 260))
        left, right = st.columns([3, 2])
        left.plotly_chart(chart(r), width="stretch", config={"displayModeBar": False})
        if mode == "range":
            right.markdown("**Episodes**")
            right.dataframe(cd.episodes_frame(r), width="stretch", hide_index=True, height=220)
    st.caption(f"Answered in {secs:.2f} s")


if __name__ == "__main__":
    render()

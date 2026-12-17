"""Shared pieces of the ops console: cached models, the replay clock sidebar, colours and small widgets."""
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import console_data as cd  # noqa: E402
from src.agent import llm  # noqa: E402
from src.agent.sre_agent import SREAgent  # noqa: E402
from src.common import config  # noqa: E402

C = cd.COLORS
CSS = f"""
<style>
.block-container {{padding-top: 2.6rem; padding-bottom: 1rem; max-width: 1400px;}}
.lp-badge {{display:inline-block; padding:1px 8px; border-radius:10px; font-size:0.75rem; color:#fff; margin-right:4px;}}
.lp-ok {{background:{C['ok']};}} .lp-warn {{background:{C['warn']};}} .lp-crit {{background:{C['crit']};}}
.lp-pred {{background:{C['predicted']};}} .lp-none {{background:{C['none']};}}
.lp-real {{background:#2f6fd6;}} .lp-sim {{background:#6b7280;}}
.lp-tile {{border-left:6px solid {C['none']}; padding:2px 10px; margin-bottom:2px;}}
.lp-tile.ok {{border-color:{C['ok']};}} .lp-tile.warn {{border-color:{C['warn']};}} .lp-tile.crit {{border-color:{C['crit']};}}
.lp-small {{font-size:0.8rem; color:#6b7280;}}
div[data-testid="stMetricValue"] {{font-size:1.3rem;}}
</style>
"""


def badge(text, kind):
    return f'<span class="lp-badge lp-{kind}">{text}</span>'


def data_badge(label):
    label = (label or "SIMULATED").upper()
    return badge(label, "real" if label == "REAL" else "sim")


@st.cache_resource(show_spinner="Warming up the models (first load only)...")
def resources():
    res = cd.Resources()
    res.ms.health_snapshot(pd.Timestamp("2005-10-21 15:30"))      # touch the metrics so the first click is quick
    return res


@st.cache_resource(show_spinner=False)
def _agents():
    return {}


def get_agent(res, replay_id, now):
    key = (replay_id, res._custom["key"] if replay_id == "custom" and res._custom else None)
    store, rid = cd.source_for(res, replay_id)
    pool = _agents()
    ag = pool.get(key)
    if ag is None:
        ag = SREAgent(res.ms, store, rid, now, use_llm=True)
        pool[key] = ag
    ag.set_clock(now)
    return ag


@st.cache_data(ttl=20, show_spinner=False)
def llm_status():
    h = llm.health()
    if h.get("ok") and llm.default_model() in llm.installed_models():
        return f"{llm.default_model()} ready", "ok"
    if h.get("ok"):
        return f"{llm.default_model()} not installed: template answers", "warn"
    return "Ollama not running: template answers", "warn"


def _window(res, replay_id):
    if replay_id == "custom":
        c = res._custom
        return (pd.Timestamp(c["key"][0]), pd.Timestamp(c["key"][1])) if c else (None, None)
    d = next(d for d in res.demos if d["replay_id"] == replay_id)
    return pd.Timestamp(d["start"]).ceil("5min"), pd.Timestamp(d["end"]).floor("5min")


def _set_replay():
    st.session_state.pop("now", None)


def sidebar(res):
    """Draws the replay clock and returns (replay_id, now)."""
    st.markdown(CSS, unsafe_allow_html=True)
    ss = st.session_state
    ss.setdefault("playing", False)
    qp = st.query_params                                         # ?replay=demo1&now=2005-10-21 16:45 opens the console at that moment
    if not ss.get("_qp_done"):
        ss["_qp_done"] = True
        if qp.get("replay") in [d["replay_id"] for d in res.demos]:
            ss["replay_id"] = qp["replay"]
            if qp.get("now"):
                ss["now"] = pd.Timestamp(qp["now"])
    with st.sidebar:
        st.markdown("### Replay clock")
        ids = [d["replay_id"] for d in res.demos] + ["custom"]
        titles = {d["replay_id"]: d["title"] for d in res.demos}
        titles["custom"] = "Custom range (live replay)"
        replay_id = st.selectbox("Replay", ids, key="replay_id", format_func=lambda r: f"{r}: {titles[r]}", on_change=_set_replay)
        if replay_id == "custom":
            cs = ss.get("custom_start", pd.Timestamp("2005-10-21 15:00"))
            a = st.date_input("From", cs.date(), min_value=pd.Timestamp("2005-10-10").date(), max_value=pd.Timestamp("2005-12-31").date())
            t1 = st.time_input("Start time", cs.time(), step=300)
            b = st.date_input("To", (cs + pd.Timedelta(hours=2)).date(), min_value=a)
            t2 = st.time_input("End time", (cs + pd.Timedelta(hours=2)).time(), step=300)
            start, end = pd.Timestamp.combine(a, t1), pd.Timestamp.combine(b, t2)
            if end <= start:
                st.warning("End must be after start.")
                st.stop()
            res.custom(start, end)
            ss["custom_start"] = start
        lo, hi = _window(res, replay_id)
        if "now" not in ss:
            ss["now"] = pd.Timestamp(cd.DEFAULT_NOW.get(replay_id, lo)) if replay_id != "custom" else lo
        ss["now"] = min(max(pd.Timestamp(ss["now"]), lo), hi)
        picked = st.slider("Time", lo.to_pydatetime(), hi.to_pydatetime(), ss["now"].to_pydatetime(), step=pd.Timedelta(minutes=5).to_pytimedelta(),
                           format="MM-DD HH:mm", label_visibility="collapsed")
        ss["now"] = pd.Timestamp(picked)
        c1, c2, c3 = st.columns(3)
        if c1.button("Pause" if ss["playing"] else "Play", width="stretch"):
            ss["playing"] = not ss["playing"]
            st.rerun()
        if c2.button("+5 min", width="stretch"):
            ss["now"] = min(ss["now"] + pd.Timedelta(minutes=5), hi)
            st.rerun()
        if c3.button("Reset", width="stretch"):
            ss.pop("now", None)
            ss["playing"] = False
            st.rerun()
        speed = st.select_slider("Speed (minutes per second)", [5, 10, 15, 30], value=ss.get("speed", 5), key="speed")

        @st.fragment(run_every=1 if ss["playing"] else None)
        def ticker():
            if ss["playing"]:
                if ss["now"] >= hi:
                    ss["playing"] = False
                else:
                    ss["now"] = min(ss["now"] + pd.Timedelta(minutes=speed), hi)
                st.rerun()
        ticker()
        if replay_id == "custom":
            with st.spinner("Replaying to the chosen time..."):
                res.advance_custom(ss["now"])
        st.caption(f"Clock: **{ss['now']:%Y-%m-%d %H:%M}**. Nothing after this time is read.")
        st.markdown(badge("REAL", "real") + " BGL supercomputer logs<br>" + badge("SIMULATED", "sim") + " service metrics and logs",
                    unsafe_allow_html=True)
        text, kind = llm_status()
        st.markdown(f"LLM: {badge(text, kind)}", unsafe_allow_html=True)
    return replay_id, ss["now"]


def qp_once(param, state_key=None):
    """Value of a ?param=... in the URL, returned once per browser session (and copied into session state when a key is given)."""
    seen = st.session_state.setdefault("_qp_seen", set())
    val = st.query_params.get(param)
    if val is None or param in seen:
        return None
    seen.add(param)
    if state_key:
        st.session_state[state_key] = val
    return val


def timed(fn, *a, **k):
    t = time.time()
    out = fn(*a, **k)
    return out, time.time() - t


def status_kind(s):
    return {"ok": "ok", "warn": "warn", "crit": "crit", "predicted": "pred", "open": "crit", "closed": "none"}.get(s, "none")

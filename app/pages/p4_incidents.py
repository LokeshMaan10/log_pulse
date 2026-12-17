"""Page 4: Incidents. Feed with filters, and an explanation for the chosen incident (what, where, when, why, next, do)."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app import console_data as cd  # noqa: E402
from app import console_ui as ui  # noqa: E402


HEADINGS = ("FIRST WARNING", "WHAT TO DO", "WHAT NEXT", "HOW ABNORMAL", "WHERE", "WHEN", "WHAT", "WHY", "DATA")   # longest match first


def data(res, replay_id, now, incident_id=None, **filters):
    feed = cd.incident_feed(res, replay_id, now, **filters)
    chosen = incident_id or (feed["id"].iloc[-1] if len(feed) else None)
    return {"feed": feed, "detail": cd.incident_detail(res, replay_id, chosen, now) if chosen else {}, "chosen": chosen}


def section(title, body):
    if body:
        st.markdown(f"**{title}**")
        st.markdown(body if isinstance(body, str) else "\n".join(f"- {x}" for x in body))


def render():
    res = ui.resources()
    replay_id, now = st.session_state["ctx"]
    st.subheader("Incidents")
    f = st.columns(4)
    flt = dict(status=f[0].selectbox("Status", ["any", "open", "predicted", "closed"]), severity=f[1].selectbox("Severity", ["any", "High", "Medium", "Low"]),
               service=f[2].selectbox("Service", ["any"] + list(res.services)), source=f[3].selectbox("Source", ["any", "REAL", "SIMULATED", "MIXED"]))
    d, secs = ui.timed(data, res, replay_id, now, None, **flt)
    feed = d["feed"]
    if feed.empty:
        st.markdown(ui.badge("none", "ok") + f" No incidents match at {now:%H:%M}.", unsafe_allow_html=True)
        return
    ev = st.dataframe(feed, width="stretch", hide_index=True, height=min(60 + 36 * len(feed), 240), on_select="rerun", selection_mode="single-row")
    sel = ev.selection.rows
    chosen = feed["id"].iloc[sel[0]] if sel else d["chosen"]
    if sel:
        d = {**d, "detail": cd.incident_detail(res, replay_id, chosen, now)}
    det = d["detail"]
    if not det:
        return
    inc, e = det["incident"], det["explanation"]
    st.markdown(f"### {chosen}  " + ui.badge(inc["status"], ui.status_kind(inc["status"])) + ui.badge(inc["severity"], "crit" if inc["severity"] == "High" else "warn")
                + ui.data_badge(inc.get("data_label")), unsafe_allow_html=True)
    st.markdown(f"**{inc['title']}**")
    blocks, head = {}, None
    for line in det["text"].splitlines():                    # the saved explanation, as text: one block per heading
        starts = [h for h in HEADINGS if line.startswith(h) and not line.startswith(" ")]
        if starts:
            head = starts[0]
            blocks[head] = [line[len(head):].lstrip(" :")] if line[len(head):].lstrip(" :") else []
        elif head:
            blocks[head].append(line)
    left_heads, right_heads = ("FIRST WARNING", "WHAT", "WHERE", "WHEN", "HOW ABNORMAL"), ("WHY", "WHAT NEXT", "WHAT TO DO", "DATA")
    for col, heads in zip(st.columns(2), (left_heads, right_heads)):
        with col:
            for h in heads:
                body = chr(10).join(x for x in blocks.get(h, []) if x.strip())
                if body:
                    st.markdown(f"**{h.title()}**")
                    st.code(body, language=None, wrap_lines=True)
    with st.expander("Timeline", expanded=False):
        tl = det.get("timeline") or []
        st.dataframe(pd.DataFrame(tl), width="stretch", hide_index=True) if tl and isinstance(tl[0], dict) else st.write(tl or "No timeline.")
    st.caption(f"Page data in {secs:.2f} s. Open the 'Ask LogPulse' page and type 'investigate {chosen}' for the agent briefing.")


if __name__ == "__main__":
    render()

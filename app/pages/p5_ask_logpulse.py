"""Page 5: Ask LogPulse. Chat with the agent; each answer shows the tools it called and how many claims were verified."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app import console_ui as ui  # noqa: E402

SUGGESTED = ["Which services are above 80% cpu?", "What is happening right now?", "Why did it happen?", "What should I do?",
             "Is anything over 3x its latency baseline?", "Which services had memory above 90% in the last 2 hours?"]


def ask(res, replay_id, now, question, incident=None):
    """Runs the agent; returns (state, events). Used by the page and by the console test."""
    ag = ui.get_agent(res, replay_id, now)
    events = list(ag.stream(question, incident))
    return events[-1]["state"], events


def render():
    res = ui.resources()
    replay_id, now = st.session_state["ctx"]
    st.subheader("Ask LogPulse")
    text, kind = ui.llm_status()
    st.markdown(ui.badge(text, kind) + ' <span class="lp-small">Every number in an answer comes from a tool result and is checked before it is shown. '
                'Try "investigate I0001" for the full briefing.</span>', unsafe_allow_html=True)
    key = f"chat_{replay_id}"
    hist = st.session_state.setdefault(key, [])
    cols = st.columns(3)
    clicked = None
    for i, q in enumerate(SUGGESTED):
        if cols[i % 3].button(q, key=f"sug{i}", width="stretch"):
            clicked = q
    for m in hist:
        with st.chat_message(m["role"]):
            st.markdown(m["text"])
            if m.get("meta"):
                with st.expander(m["meta"]["summary"]):
                    st.write(m["meta"]["steps"])
    q = st.chat_input("Ask about incidents, metrics, logs or what to do") or clicked or ui.qp_once("q")
    if q:
        hist.append({"role": "user", "text": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.status("Working...", expanded=True) as status:
                steps, state = [], {}
                ag = ui.get_agent(res, replay_id, now)
                for ev in ag.stream(q):
                    for s in ev["steps"]:
                        st.write(s)
                        steps.append(s)
                    if ev["node"] == "__final__":
                        state = ev["state"]
                status.update(label=f"Done in {state.get('seconds', 0):.1f} s", state="complete", expanded=False)
            st.markdown(state.get("answer", ""))
            v = state.get("verified") or {}
            summary = (f"{'Template answer' if state.get('fallback_used') else 'Model answer'}; {v.get('claims', 0)} claims checked, "
                       f"{v.get('removed', 0)} removed; {len(state.get('tool_results') or [])} tool calls; mode {state.get('mode')}")
            with st.expander(summary):
                st.write(steps)
        hist.append({"role": "assistant", "text": state.get("answer", ""), "meta": {"summary": summary, "steps": steps}})


if __name__ == "__main__":
    render()

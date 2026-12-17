"""Page 1: Service Health. SIMULATED service tiles, the dependency graph, REAL hardware status, and the incident strip."""
import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app import console_data as cd  # noqa: E402
from app import console_ui as ui  # noqa: E402

C = cd.COLORS


def data(res, replay_id, now):
    """Everything this page draws."""
    return {"tiles": cd.service_tiles(res, replay_id, now), "layout": cd.dependency_layout(),
            "hardware": cd.hardware_view(res, replay_id, now, "rack"),
            "incidents": cd.incident_feed(res, replay_id, now)}


def spark(tile):
    fig = go.Figure(go.Scatter(y=tile["spark"], mode="lines", line=dict(color=C[tile["status"]] if tile["status"] in C else C["none"], width=2)))
    fig.update_layout(height=34, margin=dict(l=0, r=0, t=0, b=0), xaxis=dict(visible=False), yaxis=dict(visible=False), showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def graph(d):
    pos, edges = d["layout"]["pos"], d["layout"]["edges"]
    st_of = {t["service"]: t for t in d["tiles"]}
    fig = go.Figure()
    for a, b in edges:
        fig.add_annotation(x=pos[b][0], y=pos[b][1], ax=pos[a][0], ay=pos[a][1], xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.2, arrowcolor="#9aa0a6", standoff=14, startstandoff=14)
    fig.add_trace(go.Scatter(x=[pos[s][0] for s in pos], y=[pos[s][1] for s in pos], mode="markers+text", text=list(pos), textposition="bottom center",
                             marker=dict(size=26, color=[C[st_of[s]["status"]] if st_of[s]["forecast"] == [] else C["predicted"]
                                                         if st_of[s]["status"] == "ok" else C[st_of[s]["status"]] for s in pos],
                                         line=dict(width=1, color="#444")), hoverinfo="text",
                             hovertext=[f"{s}: {st_of[s]['status']}" for s in pos]))
    fig.update_layout(height=250, margin=dict(l=0, r=0, t=0, b=20), xaxis=dict(visible=False, range=[0, 1]),
                      yaxis=dict(visible=False, range=[min(p[1] for p in pos.values()) - 0.5, 0.4]), showlegend=False)
    return fig


def render():
    res = ui.resources()
    replay_id, now = st.session_state["ctx"]
    d, secs = ui.timed(data, res, replay_id, now)
    st.subheader("Service health")
    feed = d["incidents"]
    live = feed[feed["status"] != "closed"] if len(feed) else feed
    if len(live):
        cols = st.columns(min(len(live), 4))
        for col, (_, r) in zip(cols, live.tail(4).iterrows()):
            col.markdown(ui.badge(r["status"], ui.status_kind(r["status"])) + ui.badge(r["severity"], "crit" if r["severity"] in ("High", "Critical") else "warn")
                         + ui.data_badge(r["source"]) + f"<br><b>{r['id']}</b> {r['title']}", unsafe_allow_html=True)
    else:
        st.markdown(ui.badge("no open incidents", "ok") + f"at {now:%H:%M}", unsafe_allow_html=True)
    tiles = d["tiles"]
    for row in (tiles[:4], tiles[4:]):
        cols = st.columns(4)
        for col, t in zip(cols, row):
            with col.container(border=True):
                vals = t["values"]
                badges = ui.badge(t["status"], ui.status_kind(t["status"])) + "".join(ui.badge("↗ " + f, "pred") for f in t["forecast"][:1])
                st.markdown(f'<div class="lp-tile {t["status"]}"><b>{t["service"]}</b> {badges}</div>', unsafe_allow_html=True)
                st.markdown(f'<span class="lp-small" style="white-space:nowrap">CPU {vals.get("cpu_pct", 0):.0f} · Mem {vals.get("mem_pct", 0):.0f} · '
                            f'Err {vals.get("error_rate", 0) * 100:.1f}% · {vals.get("latency_p95_ms", 0):.0f}ms</span>', unsafe_allow_html=True)
                if t["spark"]:
                    st.plotly_chart(spark(t), width="stretch", config={"displayModeBar": False}, key=f"sp_{t['service']}")
                if st.button("Detail", key=f"open_{t['service']}", width="stretch", type="tertiary"):
                    st.session_state["detail_service"] = t["service"]
                    st.switch_page("pages/p2_service_detail.py")
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Dependencies** " + ui.badge("SIMULATED", "sim") + ' <span class="lp-small">arrows point at the service being called; purple = forecast to breach soon</span>',
                    unsafe_allow_html=True)
        st.plotly_chart(graph(d), width="stretch", config={"displayModeBar": False})
    with right:
        st.markdown("**Hardware, last 60 min** " + ui.badge("REAL", "real") + ' <span class="lp-small">BGL racks</span>', unsafe_allow_html=True)
        units = d["hardware"]["units"]
        show = [u for u in units if u["status"] != "ok"] or units[:6]
        st.markdown(" ".join(ui.badge(f"{u['unit']} {u['error_lines']}e/{u['fatal_lines']}f", ui.status_kind(u["status"])) for u in show[:18]), unsafe_allow_html=True)
        st.caption(f"{sum(u['status'] != 'ok' for u in units)} of {len(units)} racks report errors (e = error lines, f = fatal lines).")
    st.caption(f"Page data in {secs:.2f} s")


if __name__ == "__main__":
    render()

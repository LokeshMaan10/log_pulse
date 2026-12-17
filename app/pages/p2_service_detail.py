"""Page 2: Service Detail. Metrics against their time-of-day baseline band, forecast cone, logs, neighbours."""
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app import console_data as cd  # noqa: E402
from app import console_ui as ui  # noqa: E402

C = cd.COLORS
SHOWN = ("cpu_pct", "mem_pct", "latency_p95_ms", "error_rate", "req_rate")


def data(res, replay_id, service, now, hours=3.0):
    return cd.service_detail(res, replay_id, service, now, hours)


def chart(d, metric):
    m = d["metrics"][metric]
    ts = pd.to_datetime(d["ts"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts, y=m["band_hi"], mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=ts, y=m["band_lo"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(140,150,160,0.22)",
                             hoverinfo="skip", name="baseline band"))
    fig.add_trace(go.Scatter(x=ts, y=m["baseline"], mode="lines", line=dict(color="#9aa0a6", dash="dot", width=1), name="usual level"))
    fig.add_trace(go.Scatter(x=ts, y=m["max"], mode="lines", line=dict(color="#3b6fb6", width=2), name="worst host"))
    for iv in d["intervals"]:
        if iv["metric"] == metric:
            fig.add_vrect(x0=iv["start"], x1=iv["end"], fillcolor=C["crit"] if iv["breached"] else C["warn"], opacity=0.15, line_width=0)
    if m.get("threshold"):
        fig.add_hline(y=m["threshold"], line=dict(color=C["crit"], dash="dash", width=1))
    cone = cd.forecast_cone(d, metric)
    if cone:
        fig.add_trace(go.Scatter(x=[cone["now"], cone["lo"], cone["hi"]], y=[cone["current"], cone["threshold"], cone["threshold"]], mode="lines",
                                 fill="toself", fillcolor="rgba(142,90,215,0.25)", line=dict(color=C["predicted"], width=1), name="forecast to limit"))
        fig.add_trace(go.Scatter(x=[cone["now"], cone["eta"]], y=[cone["current"], cone["threshold"]], mode="lines",
                                 line=dict(color=C["predicted"], width=2, dash="dash"), showlegend=False))
    fig.update_layout(height=210, margin=dict(l=0, r=0, t=22, b=0), title=dict(text=cd.LABELS[metric], font=dict(size=13), x=0.0),
                      showlegend=False, xaxis=dict(showgrid=False), yaxis=dict(title=None))
    return fig


def render():
    res = ui.resources()
    replay_id, now = st.session_state["ctx"]
    services = list(res.services)
    ui.qp_once("service", "detail_service")
    if st.session_state.get("detail_service") not in services:
        st.session_state["detail_service"] = services[-1] if "payment" not in services else "payment"
    c1, c2, c3 = st.columns([2, 2, 3])
    service = c1.selectbox("Service", services, key="detail_service")
    hours = c2.select_slider("History", [1, 2, 3, 6], value=3, format_func=lambda h: f"{h} h")
    d, secs = ui.timed(data, res, replay_id, service, now, float(hours))
    c3.markdown(ui.data_badge("SIMULATED") + f" {service}, {len(d['hosts'])} hosts, up to {now:%H:%M}", unsafe_allow_html=True)
    cols = st.columns(3)
    for i, metric in enumerate(m for m in SHOWN if m in d["metrics"]):
        cols[i % 3].plotly_chart(chart(d, metric), width="stretch", config={"displayModeBar": False}, key=f"c_{metric}")
    with cols[2]:
        st.markdown("**Neighbours**")
        nb = lambda rows: " ".join(ui.badge(f"{r['service']} {r['status']}", ui.status_kind(r["status"])) for r in rows) or "none"
        st.markdown("Calls: " + nb(d["downstream"]) + "<br>Called by: " + nb(d["upstream"]), unsafe_allow_html=True)
        for i in d["incidents"][:3]:
            st.markdown(ui.badge(i["status"], ui.status_kind(i["status"])) + f"**{i['incident_id']}** {i['title']}", unsafe_allow_html=True)
        fw = d.get("first_warning")
        if fw:
            st.markdown(ui.badge("first warning", "pred") + f" {fw['made_at'][11:16]}: {cd.SHORT.get(fw['metric'], fw['metric'])} predicted to reach "
                        f"{fw['threshold']:g} at {fw['predicted_breach_at'][11:16]}"
                        + (f"; actually reached {fw['actual_breach_at'][11:16]} ({fw['lead_min']:g} min lead)" if fw.get("actual_breach_at") else ""),
                        unsafe_allow_html=True)
    f = [x for x in d["forecasts"] if x.get("eta_minutes") is not None]
    if f:
        st.markdown(" ".join(ui.badge(f"{cd.LABELS.get(x['metric'], x['metric'])} reaches {x['threshold']:g} in ~{x['eta_minutes']:.0f} min "
                                      f"(80%: {x['eta_interval_80'][0]:.0f}-{(x['eta_interval_80'][1] if x['eta_interval_80'][1] is not None else float('nan')):.0f})", "pred")
                             for x in f), unsafe_allow_html=True)
    st.markdown("**Recent log lines** " + ui.data_badge("SIMULATED"), unsafe_allow_html=True)
    logs = pd.DataFrame(d["logs"][:10], columns=["ts", "host", "level", "message", "tag"])
    st.dataframe(logs, width="stretch", hide_index=True, height=230)
    st.caption(f"Page data in {secs:.2f} s")


if __name__ == "__main__":
    render()

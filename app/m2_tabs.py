"""Milestone 2 dashboard tabs. Everything is loaded from outputs; nothing is detected or scored here."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.agent.log_analysis_agent import LogAnalysisAgent
from src.detect.common import read_json

try:                                    # fall back to the plain agent if LangGraph is unavailable
    from src.agent.graph import LogPulseGraph
except ImportError:
    LogPulseGraph = None


@st.cache_resource(show_spinner="Loading anomalies...")
def agent(stamp):
    return LogAnalysisAgent()


def get_agent():
    from src.detect.common import Paths
    p = Paths().anomalies
    return agent(p.stat().st_mtime if p.exists() else 0)


@st.cache_data
def features(path, scope, stamp):
    return pd.read_parquet(path, filters=[("scope", "==", scope)])


def trigger_series(df, a):
    """(column, label) of the feature that best shows why this window was flagged."""
    tid = a["top_templates"][0]["template_id"]
    if a["type"] in ("multi_host_failure", "template_surge", "rare_template", "benign_burst") and f"t_{tid}" in df.columns:
        return f"t_{tid}", f"lines of template {tid} per hour"
    col = {"ml_outlier": "distinct_templates", "benign_burst": "log_count"}.get(a["type"], "error_count")
    return col, f"{col} per hour"


def window_chart(ag, a):
    path = ag.p.feat_all if a["scope"] == "ALL" else ag.p.feat_mid
    df = features(str(path), a["scope"], path.stat().st_mtime)
    ws, we = pd.Timestamp(a["window_start"]), pd.Timestamp(a["window_end"])
    col, label = trigger_series(df, a)
    pad = pd.Timedelta(days=3)
    idx = pd.date_range(ws - pad, we + pad, freq="h")
    x = df.set_index("hour").reindex(idx)
    fig = go.Figure()
    if f"{col}_med" in x:
        fig.add_trace(go.Scatter(x=idx, y=x[f"{col}_hi"].ffill(), line=dict(width=0), name="baseline + 3.5 MAD",
                                 showlegend=False))
        fig.add_trace(go.Scatter(x=idx, y=x[f"{col}_med"].ffill(), fill="tonexty", line=dict(dash="dot"),
                                 name="baseline median (band: +3.5 MAD)"))
    else:
        base = a["top_templates"][0]["baseline"]
        fig.add_trace(go.Scatter(x=idx, y=[base] * len(idx), line=dict(dash="dot"), name="TRAIN median per hour"))
    fig.add_trace(go.Bar(x=idx, y=x[col].fillna(0), name="observed"))
    fig.add_vrect(x0=ws, x1=we, fillcolor="red", opacity=0.15, line_width=0)
    fig.update_layout(height=330, yaxis_title=label, margin=dict(t=30, b=10), legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")


def anomalies_tab():
    ag = get_agent()
    recs = ag.list_anomalies(include_benign=True)
    if not recs:
        st.info("Run `python scripts/run_milestone2.py --full` first.")
        return
    split = pd.Timestamp(ag.meta["split"])

    st.subheader("Ask the agent (LangGraph: Router, Detect or Retrieve, Evidence, Verify, Report)")
    q = st.text_input("Question", placeholder="analyse 2005-11-15  |  why was 2005-09-08 flagged  |  "
                                              "what happened before episode 287  |  show evidence for A00963")
    if q and LogPulseGraph:
        r = LogPulseGraph(agent=ag).run(q)
        st.markdown("**Steps taken**")
        st.markdown("\n".join(f"{i}. {x}" for i, x in enumerate(r["steps"], 1)))
        st.code(r["answer"], language=None, wrap_lines=True)
    elif q:
        st.code(ag.ask(q), language=None, wrap_lines=True)

    st.subheader("Anomalies")
    st.caption(f"TRAIN before {split:%Y-%m-%d}, TEST after. Thresholds were learned on TRAIN only. Windows are hourly.")
    c = st.columns([2, 3, 2, 3, 2])
    sev = c[0].multiselect("Severity", ["High", "Medium", "Low"], default=["High", "Medium"])
    types = c[1].multiselect("Type", sorted({a["type"] for a in recs if a["type"] != "benign_burst"}))
    scope = c[2].selectbox("Scope", ["(any)"] + sorted({a["scope"] for a in recs}))
    lo, hi = pd.Timestamp(ag.meta["start"]).date(), pd.Timestamp(ag.meta["end"]).date()
    dates = c[3].date_input("Date range", (split.date(), hi), min_value=lo, max_value=hi)
    benign = c[4].toggle("Show benign bursts", value=False)

    def keep(a):
        if a["type"] == "benign_burst":
            if not benign:
                return False
        elif (sev and a["severity"] not in sev) or (types and a["type"] not in types):
            return False
        if scope != "(any)" and a["scope"] != scope:
            return False
        if isinstance(dates, (tuple, list)) and len(dates) == 2:
            return dates[0] <= pd.Timestamp(a["window_start"]).date() <= dates[1]
        return True

    sel = [a for a in recs if keep(a)]
    st.write(f"{len(sel):,} of {len(recs):,} records (sorted by severity). Click a row for evidence.")
    table = pd.DataFrame([{"id": a["id"], "start": a["window_start"], "scope": a["scope"], "severity": a["severity"],
                           "type": a["type"], "hosts": a["affected"]["n_hosts"],
                           "detectors": ", ".join(a["detectors"]), "explanation": a["explanation"]} for a in sel])
    ev = st.dataframe(table, width="stretch", hide_index=True, height=320, on_select="rerun",
                      selection_mode="single-row")
    if sel:
        rows = ev.selection.rows
        a = sel[rows[0]] if rows and rows[0] < len(sel) else sel[0]
        st.markdown(f"#### {a['id']} · {a['severity']} · {a['type']} · {a['scope']} · {a['window_start']}")
        st.info(a["explanation"].replace("*", "\\*"))
        window_chart(ag, a)
        l, r = st.columns([3, 2])
        l.markdown("**Top templates (peak hour)**")
        l.dataframe(pd.DataFrame(a["top_templates"]), width="stretch", hide_index=True)
        aff = a["affected"]
        r.markdown("**Affected hardware** (hosts emitting the lead template)")
        r.write(f"{aff['n_hosts']:,} hosts · card types {', '.join(aff['card_types']) or '-'} · "
                f"{len(aff['racks'])} racks · {len(aff['midplanes'])} midplanes")
        r.write("Top hosts: " + (", ".join(aff["top_hosts"]) or "-"))
        r.write("Detector scores: " + ", ".join(f"{k}={v}" for k, v in a["scores"].items()))
        st.markdown("**Raw lines**")
        st.code("\n".join(a["sample_lines"]) or "(none)", language=None, wrap_lines=True)

    st.subheader("Detection quality on TEST: ours vs naive baselines, and ablation")
    e = pd.DataFrame(ag.evaluation())
    st.dataframe(e, width="stretch", hide_index=True)
    st.caption("A midplane anomaly counts only if the episode has alert lines on that midplane. flagged_hour_share is "
               "the share of active TEST hours with any alert: a method that flags more hours gets recall more cheaply. "
               "Delays have hourly granularity. These rule detectors never see ground truth.")
    supervised_section(ag)


def supervised_section(ag):
    rep = read_json(ag.p.out / "supervised_report.json")
    if not rep:
        return
    st.subheader("Supervised ML model beside the rules (TEST)")
    st.caption(rep["note"] + " Labels build the training target and score the result; they are never features.")
    st.dataframe(pd.read_csv(ag.p.out / "supervised_eval.csv"), width="stretch", hide_index=True)
    for kind, name in (("all", "System-wide"), ("midplane", "Per midplane")):
        m = rep["models"][kind]
        st.write(f"**{name}:** {m['chosen_model']}, imbalance handling = {m['chosen_imbalance']}, chosen by validation "
                 f"PR-AUC {m['val_pr_auc']}. TEST PR-AUC {m['test_windows']['pr_auc']} (base rate {m['test_base_rate']}); "
                 f"without template counts {m['test_windows_no_template_counts']['pr_auc']}.")
    u = rep["unseen_template_recall"]
    st.write(f"**Alert types never seen in training** ({u['episodes']} of {u['of_test_episodes']} TEST episodes), recall: "
             f"ML system-wide {u['ML supervised (system-wide)']}, rules system-wide {u['LogPulse, ALL scope only']}.")
    with st.expander("Class balance, model comparison and top features"):
        st.dataframe(pd.DataFrame(rep["class_balance"]), hide_index=True)
        st.dataframe(pd.read_csv(ag.p.out / "supervised_selection.csv"), width="stretch", hide_index=True)
        for kind in ("all", "midplane"):
            st.write(f"Top features ({kind}), by drop in validation PR-AUC")
            st.dataframe(pd.DataFrame(rep["models"][kind]["top_features"]), width="stretch", hide_index=True)


def early_signals_tab():
    ag = get_agent()
    es = ag.early_signals()
    if not es["signals"]:
        st.info("Run `python scripts/run_milestone2.py --full` first.")
        return
    m = es["meta"]
    st.subheader("Early-warning signals (TEST episodes)")
    if es["useful"]:
        st.success(f"{len(es['useful'])} signal(s) passed both checks: "
                   + ", ".join(f"{s['signal']} ({s['scope']})" for s in es["useful"]))
    else:
        st.warning("No signal passed both checks. We do not claim failure prediction on this data.")
    st.caption(f"{m.get('episodes_tested')} episodes with >= 1 h quiet; pre-window {m.get('pre_window')}; rule: "
               f"{m.get('useful_rule')}. Alert-like = {m.get('alert_like_definition')}. Caveat: {m.get('caveat')}.")
    t = pd.DataFrame(es["signals"])
    cols = ["signal", "scope", "verdict", "coverage", "control_rate", "lift", "ci_low", "ci_high", "strict_lift",
            "strict_ci_low", "strict_ci_high", "episodes", "strict_episodes", "distinct_midplanes_hit", "description"]
    st.dataframe(t[cols], width="stretch", hide_index=True)

    prof = read_json(ag.p.out / "early_signal_profile.json")
    if prof:
        st.subheader(f"Before an episode vs control: {prof['signal']} ({prof['scope']}) - {prof['verdict']}")
        d = pd.DataFrame(prof["points"])
        fig = go.Figure()
        for g in ("episode", "control"):
            x = d[d["group"] == g]
            fig.add_trace(go.Scatter(x=-x["hours_before"], y=x["share_with_lines"], name=f"before {g}s", mode="lines+markers"))
        fig.add_vline(x=-0.5, line_dash="dash")
        fig.update_layout(height=340, xaxis_title="hours relative to episode start (or control time)",
                          yaxis_title=f"share with {prof['measure']} in that hour", yaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")

    st.subheader("Worked examples")
    if not es["examples"]:
        st.write("No signal passed, so there are no examples.")
    for x in es["examples"]:
        with st.expander(f"{x['verdict']}: {x['signal']} ({x['scope']}) - episode {x['episode_id']} at {x['episode_start']}"):
            st.write(f"Signal present before the episode; present in {x['signal_rate_in_controls']:.0%} of "
                     f"{x['n_controls']} matched controls. {x['matching_lines_in_window']:,} matching lines in the window.")
            st.code("\n".join(x["pre_window_lines"]) or "(no lines)", language=None, wrap_lines=True)

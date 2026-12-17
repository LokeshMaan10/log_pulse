"""LogPulse Day 1 dashboard (Milestones 1 and 2). Loads only processed outputs.

    streamlit run app/dashboard.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import config  # noqa: E402
from src.explore import plots  # noqa: E402
from app import m2_tabs  # noqa: E402

st.set_page_config(page_title="LogPulse - Day 1", layout="wide")


def jl(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def tx(p):
    """Markdown text with headings pushed down two levels so embedded files don't dominate the page."""
    p = Path(p)
    if not p.exists():
        return "_not generated yet_"
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            line = "###" + line          # '# X' -> '#### X', '## X' -> '##### X'
        out.append(line)
    return "\n".join(out)


sel = jl(config.PROFILES / "dataset_selection.json")
ds = sel.get("chosen", "bgl")
prof = jl(config.PROFILES / f"profile_{ds}.json")
clean = jl(config.PROFILES / "cleaning_report.json")
dev = jl(config.PROFILES / f"dev_slice_{ds}.json")

st.title("LogPulse - Day 1: Exploration and Anomaly Detection")
st.caption(f"Dataset: **{ds.upper()}** (chosen by the scored comparison below). Everything on this page is loaded from processed outputs.")

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Trends", "Anomalies", "Early Signals"])

with tab1:
    st.subheader("Dataset selection and decision")
    st.markdown(tx(config.PROFILES / "dataset_selection.md"))

    st.subheader("Profile")
    if prof:
        c = st.columns(6)
        c[0].metric("Events", f"{prof['lines']:,}")
        c[1].metric("Span (days)", prof["time_span"]["days"])
        c[2].metric("Services", prof["services"])
        c[3].metric("Hosts", f"{prof['hosts']:,}")
        c[4].metric("Templates", f"{prof['templates']:,}")
        c[5].metric("Alert lines", f"{prof['anomalous_lines']:,}")
        if "episodes" in prof:
            c = st.columns(4)
            c[0].metric("Alert episodes", prof["episodes"]["n"])
            c[1].metric("Episodes >= 100 lines", prof["episodes"]["n_ge_100_lines"])
            c[2].metric("Median episode (alert lines)", prof["episodes"]["n_lines_median"])
            c[3].metric("Minutes with any log", f"{prof['throughput_lines_per_min']['share_of_minutes_with_logs']:.1%}")
        l, r = st.columns(2)
        l.markdown("**Level distribution**")
        l.dataframe(pd.Series(prof["level_distribution"], name="lines"), width="stretch")
        r.markdown("**Event types**")
        r.dataframe(pd.Series(prof["event_type_distribution"], name="lines"), width="stretch")
        st.markdown("**Top services by volume**")
        st.dataframe(pd.DataFrame(prof["top15_services_by_volume"]), width="stretch", hide_index=True)
        st.markdown("**Top 20 templates**")
        st.dataframe(pd.DataFrame(prof["top20_templates"]), width="stretch", hide_index=True)
    else:
        st.info("Run `python scripts/run_milestone1.py` to generate the profile.")

    hier = jl(config.PROFILES / "hierarchy_bgl.json")
    if hier:
        st.subheader("Node hierarchy")
        c = st.columns(5)
        c[0].metric("Hosts", f"{hier['hosts']:,}")
        c[1].metric("Racks / midplanes", f"{hier['racks']} / {hier['midplanes']}")
        c[2].metric("Node cards", f"{hier['node_cards']:,}")
        c[3].metric("Top rack share of alerts", f"{hier['top_rack_share_of_alerts']:.1%}")
        c[4].metric("Hosts for 50% of alerts", hier["hosts_needed_for_50pct_alert_lines"])
        l, r = st.columns(2)
        l.markdown("**Card type** (C = compute, I = I/O, per BGL convention)")
        l.dataframe(pd.DataFrame(hier["card_type"]).drop(columns="level"), width="stretch", hide_index=True)
        r.markdown("**Top racks by alert lines**")
        r.dataframe(pd.DataFrame(hier["top_racks"]).drop(columns="level"), width="stretch", hide_index=True)
    bas = jl(config.PROFILES / f"baselines_{ds}.json")
    if bas:
        st.subheader("Baselines (hourly, gap-aware)")
        c = st.columns(3)
        c[0].metric("Hours with data", f"{bas['hours_with_data']:,} of {bas['hours_total']:,}")
        c[1].metric("5-min windows with data", f"{bas['windows_5min_with_data']:,} of {bas['windows_5min_total']:,}")
        c[2].metric("Median lines / active hour", bas["per_active_hour"]["log_count"]["median"])
        st.dataframe(pd.DataFrame(bas["per_active_hour"]).T, width="stretch")

    if dev:
        st.subheader("Dev slice")
        st.json(dev)

    st.subheader("Cleaning report")
    if clean:
        c = st.columns(4)
        c[0].metric("Lines read", f"{clean['lines_read_valid_or_repaired']:,}")
        c[1].metric("Unparseable dropped", clean["unparseable_lines_dropped"])
        c[2].metric("Repaired and kept", sum(clean["nonstandard_lines_repaired_and_kept"].values()))
        c[3].metric("True duplicates removed", clean["true_duplicates_removed"]["removed"])
        st.write("Label integrity:", clean["label_integrity"]["explanation"])
        with st.expander("Full cleaning report (JSON)"):
            st.json(clean)

    st.subheader("Top 30 templates reviewed")
    with st.expander("Plain-language reading and template quality"):
        st.markdown(tx(config.PROFILES / "template_review.md"))

    st.subheader("Raw line vs parsed row")
    with st.expander("Format samples"):
        st.markdown(tx(config.SAMPLES / f"format_{ds}.md"))

    st.subheader("Key findings")
    st.markdown(tx(config.PROFILES / "key_findings.md"))

with tab2:
    st.subheader("Trends")
    win, eps, ev, pre = plots.load(ds)
    services = ["(all)"] + sorted(win.loc[win["service"] != "ALL", "service"].unique().tolist())
    svc = st.selectbox("Service filter (applies to volume, new templates, event types)", services)
    service = None if svc == "(all)" else svc

    @st.cache_data(show_spinner="Building figures...")
    def figs_for(ds_, service_):
        return plots.build_figures(ds_, service_)

    figs, caps = figs_for(ds, service)
    saved = jl(config.PLOTS / "captions.json")
    for name in plots.NAMES:
        st.plotly_chart(figs[name], width="stretch")
        st.caption(caps[name] if service else saved.get(name, caps[name]))

with tab3:
    m2_tabs.anomalies_tab()

with tab4:
    m2_tabs.early_signals_tab()

"""Plots (PNG via matplotlib + interactive HTML via Plotly) and captions computed from the data.

    python src/explore/plots.py --ds bgl
Outputs in outputs/plots/: <name>.png, <name>.html, captions.json
`build_figures(ds, service=None)` is also used by app/dashboard.py.
"""
import argparse
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config  # noqa: E402

BIG_EPISODE = 1000       # alert lines for an episode to be shaded
NAMES = ["volume_with_episodes", "error_heatmap_component_time", "templates_normal_vs_anomalous",
         "new_templates_over_time", "event_type_over_time", "top_services_errors", "pre_episode_profile",
         "node_hierarchy_alerts", "hourly_baseline"]
RED, BLUE, GREY = "#C8102E", "#2563eb", "#6b7280"


def load(ds, tag=""):
    win = pd.read_parquet(config.PROCESSED / f"windows_{ds}{tag}.parquet")
    eps = pd.read_csv(config.PROCESSED / f"episodes_bgl{tag}.csv", parse_dates=["start", "end"]) if ds == "bgl" else None
    ev = config.events_path(ds)
    pre = json.loads((config.PROFILES / f"pre_episode_{ds}.json").read_text()) if (config.PROFILES / f"pre_episode_{ds}.json").exists() else {}
    return win, eps, ev, pre


def _daily(win, service, cols):
    w = win[win["service"] == (service or "ALL")].copy()
    w["day"] = w["window_start"].dt.floor("D")
    return w.groupby("day")[cols].sum()


def _shade(fig, eps):
    if eps is None:
        return
    big = eps[eps["n_lines"] >= BIG_EPISODE]
    for r in big.itertuples():
        fig.add_vrect(x0=r.start - pd.Timedelta(hours=6), x1=r.end + pd.Timedelta(hours=6), fillcolor=RED, opacity=0.18, line_width=0)


def build_figures(ds, service=None, tag="", win=None, eps=None, pre=None, ev_path=None):
    if win is None:
        win, eps, ev_path, pre = load(ds, tag)
    ev_path = ev_path or config.events_path(ds)
    con = duckdb.connect()
    E = f"read_parquet('{Path(ev_path).as_posix()}')"
    svc_sql = f" AND service = '{service}'" if service else ""
    figs, cap = {}, {}

    # 1 volume with episodes
    d = _daily(win, service, ["log_count", "anomalous_line_count"])
    f = go.Figure()
    f.add_trace(go.Scatter(x=d.index, y=d["log_count"].clip(lower=1), name="log lines / day", line=dict(color=BLUE)))
    f.add_trace(go.Scatter(x=d.index, y=d["anomalous_line_count"].clip(lower=1), name="alert lines / day", line=dict(color=RED)))
    _shade(f, eps)
    f.update_yaxes(type="log", title="lines per day (log scale)")
    f.update_layout(title=f"Log volume and alert lines per day{' - ' + service if service else ''} (shaded: episodes with >= {BIG_EPISODE} alert lines)", height=420)
    figs["volume_with_episodes"] = f
    pk = d["log_count"].idxmax()
    nbig = int((eps["n_lines"] >= BIG_EPISODE).sum()) if eps is not None else 0
    cap["volume_with_episodes"] = (f"Daily lines (blue) and alert lines (red) on a log axis. Busiest day {pk.date()} with {int(d['log_count'].max()):,} lines; "
                                   f"{int((d['log_count'] > 0).sum())} of {len(d)} calendar days have any logs. Red bands mark {nbig} episodes with >= {BIG_EPISODE} alert lines.")

    # 2 error heatmap component x time
    w = win[win["service"] != "ALL"].copy()
    if service:
        w = w[w["service"] == service]
    w["day"] = w["window_start"].dt.floor("D")
    hm = w.pivot_table(index="service", columns="day", values="error_count", aggfunc="sum").fillna(0)
    hm = hm.loc[hm.sum(axis=1).sort_values(ascending=False).index]
    f = go.Figure(go.Heatmap(z=np.log10(1 + hm.values), x=hm.columns, y=hm.index, colorscale="Reds",
                             customdata=hm.values, hovertemplate="%{y} %{x|%Y-%m-%d}: %{customdata:,.0f} errors<extra></extra>",
                             colorbar=dict(title="log10(1+errors)")))
    f.update_layout(title="Error-level lines per day by component", height=380)
    figs["error_heatmap_component_time"] = f
    top = hm.sum(axis=1)
    cap["error_heatmap_component_time"] = (f"Error-level lines per day for each component (colour = log10(1+count)). "
                                           f"{top.index[0]} has {int(top.iloc[0]):,} error-level lines, {top.iloc[0] / max(1, top.sum()):.1%} of all; "
                                           f"the densest day overall is {hm.sum(axis=0).idxmax().date()}.")

    # 3 templates normal vs anomalous
    t = con.execute(f"""
        WITH s AS (SELECT template_id, any_value(template) template, sum(is_anomalous::int) anom, sum((NOT is_anomalous)::int) norm
                   FROM {E} WHERE true{svc_sql} GROUP BY 1)
        SELECT * FROM (SELECT * FROM s WHERE anom > 0 ORDER BY anom DESC LIMIT 10)
        UNION SELECT * FROM (SELECT * FROM s WHERE anom = 0 ORDER BY norm DESC LIMIT 8)""").df()
    t["lbl"] = t["template"].str.slice(0, 70)
    t = t.sort_values(["anom", "norm"], ascending=True)
    f = go.Figure()
    f.add_trace(go.Bar(y=t["lbl"], x=t["norm"].clip(lower=0.5), name="normal lines", orientation="h", marker_color=BLUE))
    f.add_trace(go.Bar(y=t["lbl"], x=t["anom"].clip(lower=0.5), name="alert lines", orientation="h", marker_color=RED))
    f.update_xaxes(type="log", title="lines (log scale)")
    f.update_layout(barmode="group", title="Templates: normal vs alert lines (top alert templates + top normal-only templates)", height=560, margin=dict(l=420))
    figs["templates_normal_vs_anomalous"] = f
    ta = t[t["anom"] > 0]
    pure = int(((ta["norm"] == 0)).sum())
    cap["templates_normal_vs_anomalous"] = (f"Top {len(ta)} templates carrying alert lines plus {len(t) - len(ta)} common normal-only templates. "
                                            f"{pure} of the {len(ta)} alert templates never appear on a normal line; the top alert template has {int(ta['anom'].max()):,} alert lines.")

    # 4 new templates over time
    nt = _daily(win, service, ["new_templates"])
    f = go.Figure(go.Bar(x=nt.index, y=nt["new_templates"], marker_color=BLUE, name="new templates"))
    _shade(f, eps)
    f.update_layout(title=f"Templates seen for the first time, per day{' - ' + service if service else ''} (shaded: large episodes)", height=380, yaxis_title="new templates")
    figs["new_templates_over_time"] = f
    pkd = nt["new_templates"].idxmax()
    cap["new_templates_over_time"] = (f"New templates per day (first appearance in the whole log). Peak {int(nt['new_templates'].max())} on {pkd.date()}; "
                                      f"{int((nt['new_templates'] > 0).sum())} of {len(nt)} days introduce at least one new template.")

    # 5 event type over time
    e = con.execute(f"""SELECT date_trunc('day', ts) AS d, event_type, count(*) AS n FROM {E} WHERE true{svc_sql} GROUP BY 1, 2 ORDER BY 1""").df()
    f = go.Figure()
    colors = {"error": RED, "warning": "#f59e0b", "timeout": "#7c3aed", "restart": "#059669", "info": BLUE, "slow": GREY}
    all_days = pd.date_range(e["d"].min(), e["d"].max(), freq="D")
    for k, g in e.groupby("event_type"):
        sr = g.set_index("d")["n"].reindex(all_days)          # NaN (a gap) on days with none of this type; never interpolated
        f.add_trace(go.Scatter(x=all_days, y=sr, name=k, mode="lines+markers", marker=dict(size=4), connectgaps=False,
                               line=dict(color=colors.get(k))))
    f.update_yaxes(type="log", title="lines per day (log scale)")
    f.update_layout(title=f"Event types per day{' - ' + service if service else ''}", height=400)
    figs["event_type_over_time"] = f
    tot = e.groupby("event_type")["n"].sum().sort_values(ascending=False)
    cap["event_type_over_time"] = "Daily lines by event type (log axis; a gap means no lines of that type that day). Totals: " + ", ".join(f"{k} {int(v):,}" for k, v in tot.items()) + "."

    # 6 top services by errors
    s = con.execute(f"SELECT service, sum(is_error::int) errors, count(*) lines FROM {E} GROUP BY 1 ORDER BY errors DESC LIMIT 15").df()
    s["share"] = s["errors"] / s["lines"]
    f = go.Figure(go.Bar(x=s["service"], y=s["errors"], marker_color=RED, customdata=s["share"],
                         hovertemplate="%{x}: %{y:,} error-level lines (%{customdata:.1%} of its lines)<extra></extra>"))
    f.update_yaxes(type="log", title="error-level lines (log scale)")
    f.update_layout(title="Components ranked by error-level lines", height=380)
    figs["top_services_errors"] = f
    cap["top_services_errors"] = (f"{s['service'].iloc[0]} has {int(s['errors'].iloc[0]):,} error-level lines ({s['share'].iloc[0]:.1%} of its lines); "
                                  f"{int((s['errors'] > 0).sum())} of {len(s)} components show any.")

    # 7 pre-episode profile
    f = go.Figure()
    if pre and "profile_episode_mean" in pre:
        n = len(pre["profile_episode_mean"]["error_rate"])
        x = [-(n - i) * pre["window_min"] for i in range(n)]
        from plotly.subplots import make_subplots
        f = make_subplots(rows=1, cols=2, subplot_titles=("error rate (error-level lines / lines)", "new templates per window"))
        for col, c in (("error_rate", 1), ("new_templates", 2)):
            ep = [np.nan if v is None else v for v in pre["profile_episode_mean"][col]]
            ba = [np.nan if v is None else v for v in pre["profile_baseline_mean"][col]]
            f.add_trace(go.Scatter(x=x, y=ep, name=f"before episodes (n={pre['n_episodes_analysed']})", line=dict(color=RED), showlegend=c == 1), row=1, col=c)
            f.add_trace(go.Scatter(x=x, y=ba, name=f"random normal anchors (n={pre['n_baseline_anchors']})", line=dict(color=GREY, dash="dash"), showlegend=c == 1), row=1, col=c)
        f.update_xaxes(title="minutes before episode start")
        f.update_layout(title=f"Average of the {pre['pre_hours']} h before alert episodes vs normal baseline", height=400)
        cmp_ = pre.get("final30min_comparison", {})
        er, nw = cmp_.get("error_rate", {}), cmp_.get("new_templates", {})
        cap["pre_episode_profile"] = (f"Mean profile over the {pre['pre_hours']} h before {pre['n_episodes_analysed']} episodes ({pre['episode_criteria']}) versus {pre['n_baseline_anchors']} random normal anchors. "
                                      f"Final 30 min: error rate mean {er.get('episode_mean_final30min')} vs {er.get('baseline_mean_final30min')}; "
                                      f"new templates mean {nw.get('episode_mean_final30min')} vs {nw.get('baseline_mean_final30min')}. "
                                      f"Share of episodes above baseline p90 (10% expected if no signal): error rate {er.get('share_of_episodes_above_baseline_p90')}, new templates {nw.get('share_of_episodes_above_baseline_p90')}.")
    else:
        f.update_layout(title="Pre-episode profile (not available)")
        cap["pre_episode_profile"] = "Not available."
    figs["pre_episode_profile"] = f

    # 8 node hierarchy: rack x midplane alert lines, alert rate by card type
    from plotly.subplots import make_subplots
    hm_path = config.PROCESSED / "hierarchy_metrics_bgl.parquet"
    if ds == "bgl" and hm_path.exists():
        hmx = pd.read_parquet(hm_path)
        mp = hmx[hmx["level"] == "midplane"].copy()
        mp["rack"] = mp["key"].str.split("-").str[0]; mp["mid"] = mp["key"].str.split("-").str[1]
        piv = mp.pivot_table(index="rack", columns="mid", values="alert_lines", aggfunc="sum").fillna(0).sort_index()
        ct = hmx[hmx["level"] == "card_type"].sort_values("key")
        names = {"C": "C (compute card)", "I": "I (I/O card)"}
        f = make_subplots(rows=1, cols=2, column_widths=[0.4, 0.6], subplot_titles=("alert lines per rack and midplane (log10(1+x))", "alert rate by card type (alert lines / lines)"))
        f.add_trace(go.Heatmap(z=np.log10(1 + piv.values), x=piv.columns, y=piv.index, colorscale="Reds", customdata=piv.values,
                               hovertemplate="%{y} %{x}: %{customdata:,.0f} alert lines<extra></extra>", showscale=False), row=1, col=1)
        f.add_trace(go.Bar(x=[names.get(k, k) for k in ct["key"]], y=ct["alert_rate"], marker_color=RED, customdata=np.c_[ct["hosts"], ct["alert_lines"]],
                           hovertemplate="%{x}: %{y:.1%} (%{customdata[0]:,} hosts, %{customdata[1]:,} alert lines)<extra></extra>"), row=1, col=2)
        f.update_yaxes(autorange="reversed", row=1, col=1)
        f.update_layout(title="Where alerts occur in the node hierarchy", height=620, showlegend=False)
        figs["node_hierarchy_alerts"] = f
        top = piv.sum(axis=1).sort_values(ascending=False)
        c_ = ct.set_index("key")
        cap["node_hierarchy_alerts"] = (f"Rack {top.index[0]} holds {top.iloc[0] / piv.values.sum():.1%} of alert lines (one node); the other {len(top) - 1} racks each hold at most {top.iloc[1] / piv.values.sum():.1%}. "
                                        f"By card type, I cards have an alert rate of {c_.loc['I', 'alert_rate']:.1%} against {c_.loc['C', 'alert_rate']:.1%} for C cards, and all {int(c_.loc['I', 'hosts']):,} I cards have alerts.")
    else:
        figs["node_hierarchy_alerts"] = go.Figure().update_layout(title="Node hierarchy (not available)")
        cap["node_hierarchy_alerts"] = "Not available."

    # 9 hourly gap-aware baseline
    hpath = config.PROCESSED / f"windows_{ds}_1h{tag}.parquet"
    f = go.Figure()
    if hpath.exists():
        hw = pd.read_parquet(hpath)
        h = hw[hw["service"] == (service or "ALL")].sort_values("hour")
        hg = h.set_index("hour").reindex(pd.date_range(h["hour"].min(), h["hour"].max(), freq="h"))   # NaN = silent hour -> line breaks, never interpolated
        f.add_trace(go.Scatter(x=hg.index, y=hg["log_count"].clip(lower=1), mode="lines", connectgaps=False, name="lines per active hour", line=dict(color=BLUE, width=1)))
        f.add_trace(go.Scatter(x=hg.index, y=hg["log_count_baseline_median"].clip(lower=1), mode="lines", connectgaps=False, name="trailing 7-day median (active hours only)", line=dict(color="#111827", width=2)))
        al = h[h["alert_lines"] > 0]
        f.add_trace(go.Scatter(x=al["hour"], y=al["log_count"].clip(lower=1), mode="markers", name="hours with alert lines", marker=dict(color=RED, size=5)))
        f.update_yaxes(type="log", title="lines per hour (log scale)")
        f.update_layout(title=f"Hourly log volume with gap-aware trailing baseline{' - ' + service if service else ''} (silent hours are not plotted or counted)", height=420)
        n_all = int((hw["service"] == "ALL").sum())
        cap["hourly_baseline"] = (f"{len(h):,} hours with data{' for ' + service if service else ''} (all services: {n_all:,} of {int((hw['hour'].max() - hw['hour'].min()).total_seconds() // 3600) + 1:,} hours in the span). "
                                  f"Median {h['log_count'].median():g} lines per active hour; {len(al):,} hours contain alert lines (red). The baseline uses only hours with data, so silence does not pull it to zero.")
    else:
        f.update_layout(title="Hourly baseline (not available)")
        cap["hourly_baseline"] = "Not available."
    figs["hourly_baseline"] = f
    return figs, cap


def save_png(name, fig, path):
    """Static PNG with matplotlib, rebuilt from the Plotly figure's data (line/bar/heatmap)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_m, ax = plt.subplots(figsize=(11, 4.6 if name != "templates_normal_vs_anomalous" else 6.5))
    traces = fig.data
    if name == "error_heatmap_component_time":
        h = traces[0]
        im = ax.imshow(h.z, aspect="auto", cmap="Reds",
                       extent=[0, len(h.x), len(h.y), 0])
        ax.set_yticks(np.arange(len(h.y)) + 0.5); ax.set_yticklabels(h.y)
        ticks = np.linspace(0, len(h.x) - 1, 8).astype(int)
        ax.set_xticks(ticks + 0.5); ax.set_xticklabels([pd.Timestamp(h.x[i]).strftime("%Y-%m-%d") for i in ticks], rotation=30)
        fig_m.colorbar(im, ax=ax, label="log10(1+errors)")
    elif name == "templates_normal_vs_anomalous":
        t = traces
        y = np.arange(len(t[0].y))
        ax.barh(y - 0.2, t[0].x, 0.4, color=BLUE, label="normal lines")
        ax.barh(y + 0.2, t[1].x, 0.4, color=RED, label="alert lines")
        ax.set_yticks(y); ax.set_yticklabels(t[0].y, fontsize=7); ax.set_xscale("log"); ax.legend()
    elif name == "node_hierarchy_alerts":
        plt.close(fig_m)
        fig_m, (a1, a2) = plt.subplots(1, 2, figsize=(11, 7), gridspec_kw={"width_ratios": [0.4, 0.6]})
        h = traces[0]
        im = a1.imshow(h.z, aspect="auto", cmap="Reds")
        a1.set_xticks(range(len(h.x))); a1.set_xticklabels(h.x)
        ys = list(range(0, len(h.y), 4)); a1.set_yticks(ys); a1.set_yticklabels([h.y[i] for i in ys], fontsize=7)
        a1.set_title("alert lines per rack and midplane (log10(1+x))", fontsize=8)
        a2.bar(list(traces[1].x), list(traces[1].y), color=RED); a2.set_title("alert rate by card type", fontsize=8)
        a2.set_ylabel("alert lines / lines")
    elif name == "pre_episode_profile":
        plt.close(fig_m)
        fig_m, axes = plt.subplots(1, 2, figsize=(11, 4))
        for (ax2, k) in zip(axes, (0, 2)):
            for tr in traces[k:k + 2]:
                ax2.plot(tr.x, tr.y, color=tr.line.color, ls="--" if tr.line.dash == "dash" else "-", label=tr.name)
            ax2.set_xlabel("minutes before episode start")
        axes[0].set_title("error rate"); axes[1].set_title("new templates per window"); axes[0].legend(fontsize=7)
    else:
        for tr in traces:
            if tr.type == "scatter" and tr.mode == "markers":
                ax.scatter(pd.to_datetime(tr.x), tr.y, s=8, color=tr.marker.color, label=tr.name, zorder=3)
            elif tr.type == "bar":
                ax.bar(pd.to_datetime(tr.x), tr.y, width=0.9, color=tr.marker.color) if name != "top_services_errors" else ax.bar(tr.x, tr.y, color=tr.marker.color)
            else:
                ax.plot(pd.to_datetime(tr.x), tr.y, label=tr.name, color=tr.line.color, marker="o" if tr.mode and "markers" in tr.mode else None, ms=2.5)
        if fig.layout.yaxis.type == "log":
            ax.set_yscale("log")
        for s in fig.layout.shapes or []:
            ax.axvspan(pd.Timestamp(s.x0), pd.Timestamp(s.x1), color=RED, alpha=0.18, lw=0)
        if name == "top_services_errors":
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        elif len(traces) > 1:
            ax.legend(fontsize=8)
    fig_m.suptitle(fig.layout.title.text, fontsize=9)
    fig_m.tight_layout()
    fig_m.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig_m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=["bgl", "hdfs"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    config.ensure_dirs()
    figs, cap = build_figures(a.ds, tag=a.tag)
    for name in NAMES:
        figs[name].write_html(config.PLOTS / f"{name}.html", include_plotlyjs="cdn")
        save_png(name, figs[name], config.PLOTS / f"{name}.png")
    (config.PLOTS / "captions.json").write_text(json.dumps(cap, indent=1), encoding="utf-8")
    print("plots:", ", ".join(NAMES))


if __name__ == "__main__":
    main()

"""Profile the parsed dataset, measure pre-episode patterns, write key_findings.md and format samples.

    python src/explore/profile.py --ds bgl [--tag ""]
Outputs: outputs/profiles/profile_<ds>.json, key_findings.md, outputs/samples/format_<ds>.md,
         outputs/profiles/pre_episode_<ds>.json
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config  # noqa: E402

PRE_H = 2                 # hours before an episode analysed
MIN_EPISODE_LINES = 100   # "substantial" episode
MIN_QUIET_MIN = 120       # lead-in must be alert-free for the whole pre-window
N_BASELINE = 2000


def nan_to_none(o):
    if isinstance(o, float) and o != o:
        return None
    if isinstance(o, dict):
        return {k: nan_to_none(v) for k, v in o.items()}
    if isinstance(o, list):
        return [nan_to_none(v) for v in o]
    return o


def q(con, sql):
    return con.execute(sql).df()


def dense_all(windows: pd.DataFrame, wmin: int):
    """Dense 'ALL' series on the full time grid; windows without logs get zeros (and NaN error_rate)."""
    a = windows[windows["service"] == "ALL"].set_index("window_start").sort_index()
    grid = pd.date_range(a.index.min(), a.index.max(), freq=f"{wmin}min")
    d = a.reindex(grid)
    for c in ("log_count", "error_count", "warn_count", "new_templates", "distinct_templates", "anomalous_line_count"):
        d[c] = d[c].fillna(0)
    d["error_rate"] = d["error_count"] / d["log_count"].where(d["log_count"] > 0)
    return d


def pre_episode(ds, episodes: pd.DataFrame, windows: pd.DataFrame):
    """Average profile of the PRE_H hours before substantial episodes vs random normal anchors (seeded)."""
    wmin = config.WINDOW_MIN[ds]
    d = dense_all(windows, wmin)
    n_win = PRE_H * 60 // wmin
    idx = {t: i for i, t in enumerate(d.index)}
    sel = episodes[(episodes["n_lines"] >= MIN_EPISODE_LINES) & (episodes["quiet_before_minutes"] >= MIN_QUIET_MIN)]
    cols = ["error_rate", "new_templates", "log_count", "distinct_templates"]

    def slab(anchor):
        i = idx.get(anchor.floor(f"{wmin}min"))
        if i is None or i - n_win < 0:
            return None
        return d.iloc[i - n_win:i][cols].to_numpy(dtype=float)

    ep = [s for s in (slab(t) for t in sel["start"]) if s is not None]
    # baseline anchors: windows where no alert line exists in [anchor - PRE_H h, anchor + 30 min]
    alert = (d["anomalous_line_count"] > 0).to_numpy()
    cs = np.concatenate([[0], np.cumsum(alert)])
    ahead = 30 // wmin
    ok = [i for i in range(n_win, len(d) - ahead) if cs[i + ahead] - cs[i - n_win] == 0]
    rng = np.random.default_rng(0)
    pick = rng.choice(ok, size=min(N_BASELINE, len(ok)), replace=False) if ok else []
    base = [d.iloc[i - n_win:i][cols].to_numpy(dtype=float) for i in pick]
    E, B = np.array(ep), np.array(base)
    res = {"pre_hours": PRE_H, "window_min": wmin, "episode_criteria": f">= {MIN_EPISODE_LINES} alert lines and >= {MIN_QUIET_MIN} min alert-free lead-in",
           "n_episodes_total": int(len(episodes)), "n_episodes_analysed": int(len(ep)), "n_baseline_anchors": int(len(base)),
           "baseline_note": "random seeded anchors from windows with no alert line in the preceding 2h or following 30 min"}
    if len(ep) and len(base):
        res["profile_episode_mean"] = {c: np.nanmean(E[:, :, i], axis=0).round(4).tolist() for i, c in enumerate(cols)}
        res["profile_baseline_mean"] = {c: np.nanmean(B[:, :, i], axis=0).round(4).tolist() for i, c in enumerate(cols)}
        res["profile_episode_median"] = {c: np.nanmedian(E[:, :, i], axis=0).round(4).tolist() for i, c in enumerate(cols)}
        res["profile_baseline_median"] = {c: np.nanmedian(B[:, :, i], axis=0).round(4).tolist() for i, c in enumerate(cols)}
        last = max(1, 30 // wmin)     # final 30 minutes before the episode
        comp = {}
        for i, c in enumerate(cols):
            e_last = np.nanmean(E[:, -last:, i], axis=1)       # per-episode mean over final 30 min
            b_last = np.nanmean(B[:, -last:, i], axis=1)
            thr = np.nanpercentile(b_last, 90)
            comp[c] = {"episode_mean_final30min": round(float(np.nanmean(e_last)), 4),
                       "baseline_mean_final30min": round(float(np.nanmean(b_last)), 4),
                       "episode_median_final30min": round(float(np.nanmedian(e_last)), 4),
                       "baseline_median_final30min": round(float(np.nanmedian(b_last)), 4),
                       "baseline_p90": round(float(thr), 4),
                       "share_of_episodes_above_baseline_p90": round(float(np.mean(e_last > thr)), 3),
                       "share_expected_if_no_signal": 0.10}
        res["final30min_comparison"] = comp
    return res


def raw_lines(path, wanted):
    wanted = set(wanted)
    mx = max(wanted)
    out = {}
    with open(path, "r", errors="replace") as f:
        for i, line in enumerate(itertools.islice(f, mx), start=1):
            if i in wanted:
                out[i] = line.rstrip("\n")
    return out


def format_samples(ds, events: Path, raw: Path, out: Path):
    con = duckdb.connect()
    E = f"read_parquet('{events.as_posix()}')"
    ids = []
    ids += q(con, f"SELECT line_id FROM {E} ORDER BY line_id LIMIT 2")["line_id"].tolist()
    ids += q(con, f"SELECT line_id FROM {E} WHERE is_anomalous ORDER BY line_id LIMIT 1")["line_id"].tolist()
    if ds == "bgl":
        ids += q(con, f"SELECT line_id FROM {E} WHERE message = '' ORDER BY line_id LIMIT 1")["line_id"].tolist()
        ids += q(con, f"SELECT line_id FROM {E} WHERE host IS NULL ORDER BY line_id LIMIT 1")["line_id"].tolist()
    else:
        ids += q(con, f"SELECT line_id FROM {E} WHERE level='WARNING' ORDER BY line_id LIMIT 1")["line_id"].tolist()
        ids += q(con, f"SELECT line_id FROM {E} WHERE service LIKE '%FSNamesystem' ORDER BY line_id LIMIT 1")["line_id"].tolist()
    ids = list(dict.fromkeys(ids))[:5]
    raws = raw_lines(raw, ids)
    L = [f"# Raw line vs parsed row ({ds.upper()})", "",
         "Each block shows the raw line, then the parsed event (unified schema). `line_id` is the line number in the raw file.", ""]
    for i in ids:
        row = q(con, f"SELECT * FROM {E} WHERE line_id = {i}").iloc[0]
        L += [f"## line {i}", "", "```", raws[i], "```", "", "| column | value |", "|---|---|"]
        for c, v in row.items():
            s = str(v).replace("|", "\\|")
            L.append(f"| {c} | {s[:160]} |")
        L.append("")
    out.write_text("\n".join(L), encoding="utf-8")


def pct(x):
    return f"{100 * x:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=["bgl", "hdfs"])
    ap.add_argument("--events", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    ds = a.ds
    ev = Path(a.events) if a.events else config.events_path(ds)
    raw = config.BGL_RAW if ds == "bgl" else config.HDFS_RAW
    con = duckdb.connect()
    E = f"read_parquet('{ev.as_posix()}')"
    n, tmin, tmax, hosts, svcs, ntpl = con.execute(
        f"SELECT count(*), min(ts), max(ts), count(DISTINCT host), count(DISTINCT service), count(DISTINCT template_id) FROM {E}").fetchone()
    span_min = (tmax - tmin).total_seconds() / 60
    active_min = con.execute(f"SELECT count(DISTINCT date_trunc('minute', ts)) FROM {E}").fetchone()[0]
    per_min = q(con, f"SELECT date_trunc('minute', ts) m, count(*) c FROM {E} GROUP BY 1")["c"]
    lvl = q(con, f"SELECT level, count(*) n FROM {E} GROUP BY 1 ORDER BY n DESC")
    evt = q(con, f"SELECT event_type, count(*) n FROM {E} GROUP BY 1 ORDER BY n DESC")
    top_t = q(con, f"""SELECT template_id, template, count(*) n, avg(is_error::int) error_share, avg(is_anomalous::int) anomalous_share
                        FROM {E} GROUP BY 1,2 ORDER BY n DESC LIMIT 20""")
    svc_vol = q(con, f"""SELECT service, count(*) lines, sum(is_error::int) errors, round(avg(is_error::int),4) error_share,
                          sum(is_anomalous::int) anomalous, count(DISTINCT host) hosts, count(DISTINCT template_id) templates
                          FROM {E} GROUP BY 1 ORDER BY lines DESC LIMIT 15""")
    svc_err = q(con, f"SELECT service, sum(is_error::int) errors, count(*) lines FROM {E} GROUP BY 1 ORDER BY errors DESC LIMIT 15")
    top_hosts = q(con, f"SELECT host, count(*) lines, sum(is_error::int) errors, sum(is_anomalous::int) anomalous FROM {E} WHERE host IS NOT NULL GROUP BY 1 ORDER BY anomalous DESC, lines DESC LIMIT 10")
    hc = q(con, f"SELECT host, count(*) c FROM {E} WHERE is_anomalous AND host IS NOT NULL GROUP BY 1 ORDER BY c DESC")
    host_conc = (hc["c"].iloc[0] / hc["c"].sum(), hc["c"].head(10).sum() / hc["c"].sum(), hc["c"].sum(), len(hc))
    err_tpl = q(con, f"SELECT template, count(*) n FROM {E} WHERE event_type='error' GROUP BY 1 ORDER BY n DESC LIMIT 10")
    warn_tpl = q(con, f"SELECT template, count(*) n FROM {E} WHERE event_type='warning' GROUP BY 1 ORDER BY n DESC LIMIT 10")
    rst_tpl = q(con, f"SELECT template, count(*) n FROM {E} WHERE event_type='restart' GROUP BY 1 ORDER BY n DESC LIMIT 8")
    to_tpl = q(con, f"SELECT template, count(*) n FROM {E} WHERE event_type='timeout' GROUP BY 1 ORDER BY n DESC LIMIT 8")
    lab = q(con, f"SELECT label, count(*) n FROM {E} WHERE label IS NOT NULL GROUP BY 1 ORDER BY n DESC")
    n_anom = int(lab["n"].sum()) if len(lab) else 0

    eps = pd.read_csv(config.PROCESSED / f"episodes_bgl{a.tag}.csv", parse_dates=["start", "end"]) if ds == "bgl" else None
    win = pd.read_parquet(config.PROCESSED / f"windows_{ds}{a.tag}.parquet")
    prof = {
        "dataset": ds, "lines": int(n), "time_span": {"start": str(tmin), "end": str(tmax), "days": round((tmax - tmin).total_seconds() / 86400, 2)},
        "throughput_lines_per_min": {"mean_over_span": round(n / span_min, 2), "mean_over_active_minutes": round(n / active_min, 2),
                                     "peak": int(per_min.max()), "active_minutes": int(active_min), "share_of_minutes_with_logs": round(active_min / span_min, 4)},
        "services": int(svcs), "hosts": int(hosts), "templates": int(ntpl),
        "level_distribution": dict(zip(lvl["level"], lvl["n"].astype(int))),
        "event_type_distribution": dict(zip(evt["event_type"], evt["n"].astype(int))),
        "top20_templates": top_t.assign(n=top_t["n"].astype(int)).to_dict("records"),
        "top15_services_by_volume": svc_vol.to_dict("records"),
        "top15_services_by_errors": svc_err.assign(errors=svc_err["errors"].astype(int)).to_dict("records"),
        "top10_hosts_by_alerts": top_hosts.to_dict("records"),
        "alert_host_concentration": {"top1_share": float(host_conc[0]), "top10_share": float(host_conc[1]), "known_host_alert_lines": int(host_conc[2]), "hosts_with_alerts": int(host_conc[3])},
        "label_categories": dict(zip(lab["label"], lab["n"].astype(int))),
        "anomalous_lines": n_anom,
    }
    if eps is not None:
        sub = eps[eps["n_lines"] >= MIN_EPISODE_LINES]
        prof["episodes"] = {"n": int(len(eps)), "n_ge_100_lines": int(len(sub)),
                            "duration_s_median": float(eps["duration_s"].median()), "n_lines_median": float(eps["n_lines"].median()),
                            "quiet_before_min_median": float(eps["quiet_before_minutes"].median()),
                            "largest": eps.sort_values("n_lines", ascending=False).head(5).astype(str).to_dict("records")}
    pre = pre_episode(ds, eps, win) if eps is not None else {"note": "HDFS not chosen"}
    (config.PROFILES / f"pre_episode_{ds}.json").write_text(json.dumps(nan_to_none(pre), indent=1), encoding="utf-8")
    (config.PROFILES / f"profile_{ds}.json").write_text(json.dumps(prof, indent=1, default=str), encoding="utf-8")
    format_samples(ds, ev, raw, config.SAMPLES / f"format_{ds}.md")

    # ---- baselines: HOURLY, gap-aware (rows exist only for hours with data), trailing 7 days
    allw = win[win["service"] == "ALL"]
    n5_total = int(span_min // config.WINDOW_MIN[ds]) + 1
    hw = pd.read_parquet(config.PROCESSED / f"windows_{ds}_1h{a.tag}.parquet")
    ha = hw[hw["service"] == "ALL"]
    span_h = int((ha["hour"].max() - ha["hour"].min()).total_seconds() // 3600) + 1
    HM = ("log_count", "error_count", "error_rate", "distinct_templates", "new_templates")
    def qs(col):
        v = ha[col].dropna()
        return {"median": round(float(v.median()), 4), "p5": round(float(v.quantile(.05)), 4), "p95": round(float(v.quantile(.95)), 4),
                "mad": round(float((v - v.median()).abs().median()), 4)}
    base = {c: qs(c) for c in HM}
    tb = {c: (round(float(ha[f"{c}_baseline_median"].median()), 3), round(float(ha[f"{c}_baseline_mad"].median()), 3))
          for c in ("log_count", "error_count", "distinct_templates")}
    al_h, no_h = ha[ha["window_label"] == "alert"], ha[ha["window_label"] == "normal"]
    zshare = {c: (float((al_h[f"z_{c}"] > 3).mean()), float((no_h[f"z_{c}"] > 3).mean()))
              for c in ("log_count", "error_count", "distinct_templates")}
    per_svc = (hw[hw["service"] != "ALL"].groupby("service").agg(active_hours=("hour", "count"), median_lines_per_active_hour=("log_count", "median"),
               median_errors_per_active_hour=("error_count", "median")).sort_values("active_hours", ascending=False).head(6))
    (config.PROFILES / f"baselines_{ds}.json").write_text(json.dumps({
        "hours_total": span_h, "hours_with_data": int(len(ha)), "windows_5min_total": n5_total, "windows_5min_with_data": int(len(allw)),
        "per_active_hour": base, "trailing_7d_baseline_median_mad": tb,
        "z_gt3_share_alert_hours_vs_normal_hours": zshare, "alert_hours": int(len(al_h)), "normal_hours": int(len(no_h)),
        "per_service": per_svc.reset_index().to_dict("records")}, indent=1, default=str), encoding="utf-8")
    hier = json.loads((config.PROFILES / "hierarchy_bgl.json").read_text()) if (ds == "bgl" and (config.PROFILES / "hierarchy_bgl.json").exists()) else None

    L = [f"# Key findings: {ds.upper()} (every number computed from the processed data)", "",
         "## (a) Log format, field by field", ""]
    if ds == "bgl":
        L += ["A raw line has 10 space-separated fields (the message is the free-text remainder):", "",
              "| # | field | meaning | maps to |", "|---|---|---|---|",
              "| 1 | label | `-` = normal line, otherwise the alert category | `label`, `is_anomalous` |",
              "| 2 | unix timestamp | seconds, UTC | fallback for `ts` |",
              "| 3 | date | yyyy.mm.dd | part of `ts` |",
              "| 4 | node | rack-midplane-node-card-unit location, e.g. R02-M1-N0-C:J12-U11 | `host` |",
              "| 5 | datetime | yyyy-mm-dd-hh.mm.ss.microseconds, log-local US Pacific time (DST applies) | `ts` (microsecond resolution) |",
              "| 6 | node (repeat) | same location again | dropped |",
              "| 7 | type | RAS (reliability, availability, serviceability event) on most lines, NULL on service and management lines | dropped |",
              "| 8 | component | KERNEL, APP, DISCOVERY, MMCS, HARDWARE, ... | `service` |",
              "| 9 | level | INFO, WARNING, ERROR, SEVERE, FATAL, FAILURE | `level`, `is_error` |",
              "| 10 | message | free text | `message`, `template`, `event_type` |", "",
              "See `outputs/samples/format_bgl.md` for raw lines next to their parsed rows (including a repaired empty-message line and a repaired missing-node line).", ""]
    L += ["## (b) Key services / components and why they matter", "",
          "| service | lines | errors | error share | alert lines | distinct hosts | templates |", "|---|---|---|---|---|---|---|"]
    for r in svc_vol.itertuples():
        L.append(f"| {r.service} | {int(r.lines):,} | {int(r.errors):,} | {pct(r.error_share)} | {int(r.anomalous):,} | {r.hosts:,} | {r.templates} |")
    L += ["", f"{svcs} services and {hosts:,} hosts in total. Services with alert lines are where labelled failures originate: "
          + ", ".join(f"{r.service} ({int(r.anomalous):,})" for r in svc_vol.sort_values('anomalous', ascending=False).head(4).itertuples() if r.anomalous) + ".", "",
          f"Alert concentration by host: the top host holds {pct(host_conc[0])} of all alert lines with a known host, the top 10 hold {pct(host_conc[1])} "
          f"(known-host alert lines: {int(host_conc[2]):,} across {int(host_conc[3]):,} hosts).", "",
          "Top hosts by alert lines:", "", "| host | lines | errors | alert lines |", "|---|---|---|---|"]
    for r in top_hosts.itertuples():
        L.append(f"| {r.host} | {r.lines:,} | {int(r.errors):,} | {int(r.anomalous):,} |")
    if hier:
        L += ["", "### Node hierarchy (id split into rack / midplane / node card / card type)", "",
              f"{hier['hosts']:,} hosts across {hier['racks']} racks, {hier['midplanes']} midplanes and {hier['node_cards']:,} node cards; "
              f"{hier['hosts_with_alerts']:,} hosts have at least one alert line. Alert lines are spread over many hosts apart from one: "
              f"{hier['hosts_needed_for_50pct_alert_lines']} hosts hold half of all alert lines and {hier['hosts_needed_for_90pct_alert_lines']:,} are needed for 90%. "
              f"Top rack {hier['top_rack']} holds {pct(hier['top_rack_share_of_alerts'])} of alert lines (top midplane {hier['top_midplane']}: {pct(hier['top_midplane_share_of_alerts'])}).", "",
              "| card type | hosts | hosts with alerts | lines | alert lines | alert rate |", "|---|---|---|---|---|---|"]
        for r in hier["card_type"]:
            L.append(f"| {r['key']} | {int(r['hosts']):,} | {int(r['hosts_with_alerts']):,} | {int(r['lines']):,} | {int(r['alert_lines']):,} | {pct(r['alert_rate'])} |")
        L += ["", "Card type C is read as compute card and I as I/O card per the BGL naming convention (not verified in this repo). "
              "Node cards, link cards, service cards, midplanes and racks that appear as hosts carry few lines and almost no alerts (see hierarchy_bgl.json).", ""]
    L += ["", "## (c) Key events", "", f"Event types: " + ", ".join(f"{k} {v:,} ({pct(v / n)})" for k, v in zip(evt['event_type'], evt['n'])) + ".",
          f"Alert categories ({len(lab)}): top 8 = " + ", ".join(f"{r.label} {r.n:,}" for r in lab.head(8).itertuples()) + ".", "",
          "Top error templates:", ""] + [f"- {r.n:,} x `{r.template}`" for r in err_tpl.itertuples()]
    L += ["", "Top warning templates:", ""] + ([f"- {r.n:,} x `{r.template}`" for r in warn_tpl.itertuples()] or ["- none"])
    L += ["", "Restart-type templates:", ""] + ([f"- {r.n:,} x `{r.template}`" for r in rst_tpl.itertuples()] or ["- none"])
    L += ["", "Timeout-type templates:", ""] + ([f"- {r.n:,} x `{r.template}`" for r in to_tpl.itertuples()] or ["- none"])
    L += ["", f"Overall {ntpl:,} distinct templates. Top 20 are in profile_{ds}.json.", "",
          "## (d) Key metrics and their normal baselines", "",
          f"Baselines are computed **hourly and gap-aware**: only hours with at least one line are used ({len(ha):,} of {span_h:,} hours, {pct(len(ha) / span_h)}). "
          f"At 5-minute resolution only {len(allw):,} of {n5_total:,} windows ({pct(len(allw) / n5_total)}) have any line, which is why the 5-minute baselines were mostly zero.", "",
          "Per active hour, all services:", "",
          "| metric | median | p5 | p95 | MAD |", "|---|---|---|---|---|"]
    for c, v in base.items():
        L.append(f"| {c} | {v['median']} | {v['p5']} | {v['p95']} | {v['mad']} |")
    L += ["", "Trailing 7-day baseline (median over hours of the rolling median, and of the rolling MAD; current hour excluded): "
          + "; ".join(f"{c} {m} (MAD {d})" for c, (m, d) in tb.items()) + ".",
          "The median error count per active hour is 0 and error rate is bimodal (an hour is mostly all-error or error-free), so error baselines are floor-limited; log volume and template counts have usable baselines.", "",
          "Per-service activity (hours with data, median lines and errors per active hour):", "",
          "| service | active hours | median lines / active hour | median errors / active hour |", "|---|---|---|---|"]
    for r in per_svc.reset_index().itertuples():
        L.append(f"| {r.service} | {int(r.active_hours):,} | {r.median_lines_per_active_hour:g} | {r.median_errors_per_active_hour:g} |")
    L += ["", f"Same-hour comparison, robust z-score above 3 on log1p(count) against each hour's own trailing baseline ({len(al_h):,} hours with alert lines vs {len(no_h):,} without). "
          "This is descriptive, not a detector, and error count is high in alert hours partly by construction because alert lines are themselves error-level:", "",
          "| metric | hours with alert lines | hours without |", "|---|---|---|"]
    for c, (x, y) in zshare.items():
        L.append(f"| {c} | {pct(x)} | {pct(y)} |")
    L += [""] + [
          "## (e) Measured patterns before alert episodes", ""]
    if "final30min_comparison" in pre:
        L += [f"Episodes analysed: {pre['n_episodes_analysed']} of {pre['n_episodes_total']} ({pre['episode_criteria']}). "
              f"Baseline: {pre['n_baseline_anchors']} random seeded anchors ({pre['baseline_note']}).",
              f"Comparison of the final 30 minutes before the episode with the baseline (if a metric carried no signal, about 10% of episodes would exceed the baseline p90):", "",
              "| metric | episode mean | baseline mean | episode median | baseline median | share of episodes above baseline p90 |", "|---|---|---|---|---|---|"]
        for c, v in pre["final30min_comparison"].items():
            L.append(f"| {c} | {v['episode_mean_final30min']} | {v['baseline_mean_final30min']} | {v['episode_median_final30min']} | {v['baseline_median_final30min']} | {pct(v['share_of_episodes_above_baseline_p90'])} |")
        L += ["", "Read these as descriptive, not as a validated predictor: they use one hour-scale view, simple metrics, and a small number of episodes."]
    else:
        L += ["Not enough qualifying episodes for a pre-episode comparison."]
    (config.PROFILES / "key_findings.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("profile done:", n, "events;", len(eps) if eps is not None else 0, "episodes;", pre.get("n_episodes_analysed"), "analysed")


if __name__ == "__main__":
    main()

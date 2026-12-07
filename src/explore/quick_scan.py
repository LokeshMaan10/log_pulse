"""Fast streaming scan of a FULL raw log file (regex split only, no template mining).

Usage:
    python quick_scan.py --source bgl  --raw data/raw/bgl/BGL.log --out outputs/profiles/quick_scan_bgl.json
    python quick_scan.py --source hdfs --raw data/raw/hdfs/HDFS.log \
        --labels data/raw/hdfs/preprocessed/anomaly_label.csv --out outputs/profiles/quick_scan_hdfs.json

Every number in the output JSON is computed here. Idempotent: overwrites --out.
"""
import argparse
import collections
import csv
import datetime
import json
import re
import statistics
import sys
import time

GAP_EPISODE_S = 30 * 60          # gap > 30 min between failure events => new episode
WIN_S = 5 * 60                   # co-occurrence window
BGL_LEVELS = {"INFO", "WARNING", "ERROR", "SEVERE", "FATAL", "FAILURE"}
BGL_ERROR_LEVELS = {"ERROR", "SEVERE", "FATAL", "FAILURE"}
HDFS_LEVELS = {"INFO", "WARN", "ERROR", "FATAL", "DEBUG"}
BLK_RE = re.compile(r"blk_-?\d+")
IP_RE = re.compile(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}")
RESTART_RE = re.compile(r"restart|reboot|re-?init|shutdown", re.I)
TIMEOUT_RE = re.compile(r"timeout|timed out", re.I)
_DAYS = {}


def hdfs_epoch(d, t):
    k = _DAYS.get(d)
    if k is None:
        k = _DAYS[d] = datetime.date(2000 + int(d[:2]), int(d[2:4]), int(d[4:6])).toordinal()
    return k * 86400 + int(t[:2]) * 3600 + int(t[2:4]) * 60 + int(t[4:6])


def iso(ts):
    # BGL unix ts is UTC; the log's own datetime field is US Pacific (UTC-7 in summer; fallback uses UTC-7). Render as the log-local time so that
    # strings match what a reader sees in the raw lines.
    return datetime.datetime.fromtimestamp(ts - 7 * 3600, datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def iso_hdfs(ts):
    day, sec = divmod(ts, 86400)
    d = datetime.date.fromordinal(day)
    return f"{d.isoformat()} {sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def dist(vals):
    if not vals:
        return None
    v = sorted(vals)
    return {"n": len(v), "min": v[0], "median": statistics.median(v), "mean": round(statistics.mean(v), 2),
            "p90": v[int(0.9 * (len(v) - 1))], "max": v[-1]}


def episodes(times, gap=GAP_EPISODE_S):
    """times: iterable of epoch seconds of failure events -> list of [start, end, n, quiet_before_s]."""
    ts = sorted(times)
    eps = []
    for t in ts:
        if eps and t - eps[-1][1] <= gap:
            eps[-1][1] = t
            eps[-1][2] += 1
        else:
            prev_end = eps[-1][1] if eps else None
            eps.append([t, t, 1, (t - prev_end) if prev_end is not None else None])
    return eps


def episode_summary(eps, fmt):
    quiet = [e[3] for e in eps if e[3] is not None]
    return {
        "gap_threshold_min": GAP_EPISODE_S // 60,
        "n_episodes": len(eps),
        "duration_s": dist([e[1] - e[0] for e in eps]),
        "events_per_episode": dist([e[2] for e in eps]),
        "quiet_before_hours": dist([round(q / 3600, 2) for q in quiet]),
        "episodes_with_quiet_leadin_ge_1h": sum(1 for q in quiet if q >= 3600),
        "episodes_with_quiet_leadin_ge_6h": sum(1 for q in quiet if q >= 6 * 3600),
        "episodes_with_quiet_leadin_ge_24h": sum(1 for q in quiet if q >= 24 * 3600),
        "episodes_ge_100_events": sum(1 for e in eps if e[2] >= 100),
        "episodes_ge_100_events_and_quiet_leadin_ge_1h": sum(1 for e in eps if e[2] >= 100 and e[3] is not None and e[3] >= 3600),
        "top3_episodes_share_of_events": round(sum(sorted((e[2] for e in eps), reverse=True)[:3]) / max(1, sum(e[2] for e in eps)), 4),
        "longest_quiet_stretches": [
            {"hours": round(e[3] / 3600, 1), "ends_at_next_episode_start": fmt(e[0])}
            for e in sorted((x for x in eps if x[3] is not None), key=lambda x: -x[3])[:5]],
        "largest_episodes": [
            {"start": fmt(e[0]), "end": fmt(e[1]), "events": e[2]}
            for e in sorted(eps, key=lambda x: -x[2])[:5]],
    }


def cooccurrence(win_err_comps, win_lines):
    """win_err_comps: window -> set of components with error-level lines."""
    n_err = len(win_err_comps)
    multi = sum(1 for s in win_err_comps.values() if len(s) >= 2)
    return {
        "window_s": WIN_S,
        "windows_with_any_line": len(win_lines),
        "windows_with_error": n_err,
        "windows_with_errors_in_2plus_components": multi,
        "share_of_error_windows_with_2plus_components": round(multi / n_err, 4) if n_err else None,
        "max_components_with_errors_in_one_window": max((len(s) for s in win_err_comps.values()), default=0),
    }


def bgl_split(line):
    """Return (10 fields, repair_tag) or (None, None). Standard layout:
    label unix_ts date node datetime node_repeat type component level message"""
    p = line.rstrip("\n").split(None, 9)
    n = len(p)
    if n == 10 and p[8] in BGL_LEVELS:
        return p, None
    if n == 9 and p[8] in BGL_LEVELS:                    # valid event with an empty message
        return p + [""], "empty_message"
    if n >= 8 and p[5] == "RAS":                         # node_repeat field missing (node is '-')
        q = line.rstrip("\n").split(None, 8)
        if len(q) >= 8 and q[7] in BGL_LEVELS:
            q = q[:5] + [q[3]] + q[5:]
            if len(q) == 9:
                q.append("")
            return q, "missing_node_field"
    return None, None


def scan_bgl(path):
    n = bad = out_of_order = 0
    tmin, tmax, prev = None, None, None
    per_min = collections.Counter()
    levels = collections.Counter()
    comps = collections.Counter()
    nodes = set()
    cats = collections.Counter()
    alert_ts = []
    win_lines = collections.Counter()
    win_err = collections.defaultdict(set)
    bad_reasons = collections.Counter()
    repaired = collections.Counter()
    restart_ct = timeout_ct = 0
    with open(path, "r", errors="replace") as f:
        for line in f:
            p, repair = bgl_split(line)
            if p is None:
                bad += 1; bad_reasons["unparseable_layout"] += 1
                continue
            if repair:
                repaired[repair] += 1
            label, ts_s, _d, node, _t, _n2, _typ, comp, level, msg = p
            try:
                ts = int(ts_s)
            except ValueError:
                bad += 1; bad_reasons["non_integer_timestamp"] += 1
                continue
            n += 1
            if prev is not None and ts < prev:
                out_of_order += 1
            prev = ts if prev is None or ts > prev else prev
            tmin = ts if tmin is None or ts < tmin else tmin
            tmax = ts if tmax is None or ts > tmax else tmax
            per_min[ts // 60] += 1
            levels[level] += 1
            comps[comp] += 1
            if node != "-":
                nodes.add(node)
            if RESTART_RE.search(msg):
                restart_ct += 1
            if TIMEOUT_RE.search(msg):
                timeout_ct += 1
            w = ts // WIN_S
            win_lines[w] += 1
            if level in BGL_ERROR_LEVELS:
                win_err[w].add(comp)
            if label != "-":
                cats[label] += 1
                alert_ts.append(ts)
    span_min = (tmax - tmin) / 60
    eps = episodes(alert_ts)
    err = sum(levels[l] for l in BGL_ERROR_LEVELS)
    return {
        "source": "bgl",
        "file": path,
        "fields_per_line": ["label", "unix_ts", "date", "node", "datetime_us", "node_repeat", "type", "component", "level", "message"],
        "total_lines_valid": n,
        "malformed_lines": bad,
        "malformed_reasons": dict(bad_reasons),
        "nonstandard_but_repairable_lines": dict(repaired),
        "nonstandard_but_repairable_total": sum(repaired.values()),
        "out_of_order_lines": out_of_order,
        "time_span": {"start": iso(tmin), "end": iso(tmax), "days": round((tmax - tmin) / 86400, 2)},
        "timestamp_resolution": "unix seconds (field 2); microseconds in datetime field 5",
        "lines_per_min": {"mean_over_span": round(n / span_min, 2), "mean_over_active_minutes": round(n / len(per_min), 2),
                          "peak": max(per_min.values()), "active_minutes": len(per_min), "span_minutes": round(span_min)},
        "distinct_components": len(comps),
        "components": comps.most_common(),
        "distinct_nodes": len(nodes),
        "level_distribution": dict(levels),
        "error_level_share": round(err / n, 4),
        "warning_level_share": round(levels["WARNING"] / n, 4),
        "restart_like_lines": restart_ct,
        "timeout_like_lines": timeout_ct,
        "label_granularity": "per line (first column: '-' normal, else alert category)",
        "alert_lines": len(alert_ts),
        "alert_rate": round(len(alert_ts) / n, 4),
        "alert_categories_total": len(cats),
        "alert_categories_top10": cats.most_common(10),
        "episodes": episode_summary(eps, iso),
        "cooccurrence_5min": cooccurrence(win_err, win_lines),
        "_episode_raw": [[e[0], e[1], e[2], e[3]] for e in eps],
    }


def scan_hdfs(path, labels_path):
    lab = {}
    with open(labels_path) as f:
        r = csv.reader(f); next(r)
        for b, l in r:
            lab[b] = (l == "Anomaly")
    n = bad = out_of_order = 0
    tmin, tmax, prev = None, None, None
    per_min = collections.Counter()
    levels = collections.Counter()
    comps = collections.Counter()
    ips = set()
    blk_first = {}
    blk_lines = collections.Counter()
    win_lines = collections.Counter()
    win_err = collections.defaultdict(set)
    bad_reasons = collections.Counter()
    restart_ct = timeout_ct = 0
    with open(path, "r", errors="replace") as f:
        for line in f:
            p = line.split(None, 5)
            if len(p) < 6:
                bad += 1; bad_reasons["fewer_than_6_fields"] += 1
                continue
            d, t, _pid, level, comp, msg = p
            if level not in HDFS_LEVELS:
                bad += 1; bad_reasons["unknown_level_field"] += 1
                continue
            try:
                ts = hdfs_epoch(d, t)
            except Exception:
                bad += 1; bad_reasons["bad_date_or_time"] += 1
                continue
            n += 1
            if prev is not None and ts < prev:
                out_of_order += 1
            prev = ts if prev is None or ts > prev else prev
            tmin = ts if tmin is None or ts < tmin else tmin
            tmax = ts if tmax is None or ts > tmax else tmax
            per_min[ts // 60] += 1
            levels[level] += 1
            comp = comp.rstrip(":")
            comps[comp] += 1
            for ip in IP_RE.findall(msg):
                ips.add(ip)
            if RESTART_RE.search(msg):
                restart_ct += 1
            if TIMEOUT_RE.search(msg):
                timeout_ct += 1
            w = ts // WIN_S
            win_lines[w] += 1
            if level != "INFO":
                win_err[w].add(comp)
            for b in set(BLK_RE.findall(msg)):
                blk_lines[b] += 1
                if b not in blk_first:
                    blk_first[b] = ts
    span_min = (tmax - tmin) / 60
    n_blocks_labeled = len(lab)
    n_anom = sum(lab.values())
    seen = [b for b in blk_first if b in lab]
    anom_starts = [blk_first[b] for b in seen if lab[b]]
    # time clustering of anomalous block starts, per hour
    per_hour = collections.Counter(s // 3600 for s in anom_starts)
    all_hours = sorted({m // 60 for m in per_min})
    cn = sorted(per_hour.values(), reverse=True)
    tot = sum(cn)
    top10 = max(1, len(all_hours) // 10)
    eps = episodes(anom_starts)
    lines_anom = [blk_lines[b] for b in seen if lab[b]]
    lines_norm = [blk_lines[b] for b in seen if not lab[b]]
    err = n - levels["INFO"]
    return {
        "source": "hdfs",
        "file": path,
        "fields_per_line": ["date_yyMMdd", "time_HHmmss", "pid", "level", "component", "message (contains blk_ id, IPs)"],
        "total_lines_valid": n,
        "malformed_lines": bad,
        "malformed_reasons": dict(bad_reasons),
        "out_of_order_lines": out_of_order,
        "time_span": {"start": iso_hdfs(tmin), "end": iso_hdfs(tmax), "days": round((tmax - tmin) / 86400, 3), "hours": round((tmax - tmin) / 3600, 2)},
        "timestamp_resolution": "seconds",
        "lines_per_min": {"mean_over_span": round(n / span_min, 2), "mean_over_active_minutes": round(n / len(per_min), 2),
                          "peak": max(per_min.values()), "active_minutes": len(per_min), "span_minutes": round(span_min)},
        "distinct_components": len(comps),
        "components": comps.most_common(),
        "distinct_hosts_ips_in_messages": len(ips),
        "level_distribution": dict(levels),
        "error_or_warn_share": round(err / n, 4),
        "restart_like_lines": restart_ct,
        "timeout_like_lines": timeout_ct,
        "label_granularity": "per block id (anomaly_label.csv); a line can mention several blocks",
        "blocks_labeled": n_blocks_labeled,
        "blocks_seen_in_log_and_labeled": len(seen),
        "anomalous_blocks": n_anom,
        "anomalous_block_rate": round(n_anom / n_blocks_labeled, 4),
        "lines_per_block": {"anomalous": dist(lines_anom), "normal": dist(lines_norm)},
        "anomaly_time_clustering": {
            "hours_in_log": len(all_hours),
            "hours_with_anomalous_block_start": len(per_hour),
            "anomalous_blocks_per_hour": dist(list(per_hour.values())),
            "top10pct_hours_share_of_anomalous_starts": round(sum(cn[:top10]) / tot, 4) if tot else None,
        },
        "failure_timeline_episodes": episode_summary(eps, iso_hdfs),
        "cooccurrence_5min_warn_components": cooccurrence(win_err, win_lines),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=["bgl", "hdfs"])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--labels", help="HDFS anomaly_label.csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    res = scan_bgl(a.raw) if a.source == "bgl" else scan_hdfs(a.raw, a.labels)
    res["scan_seconds"] = round(time.time() - t0, 1)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, default=str)
    print(f"{a.source}: wrote {a.out} in {res['scan_seconds']}s; lines={res['total_lines_valid']} malformed={res['malformed_lines']}")


if __name__ == "__main__":
    sys.exit(main())

"""Failure units, 5-min/1-min windows per service (+ALL), rolling median/MAD baselines.

    python src/explore/windows.py --ds bgl [--events data/processed/events_bgl.parquet] [--tag ""]

Outputs: data/processed/episodes_bgl.csv | anomalous_blocks_hdfs.csv ; data/processed/windows_<ds>.parquet
"""
import argparse
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config  # noqa: E402


def build_episodes_bgl(events: Path, out: Path, gap_min: int = config.EPISODE_GAP_MIN):
    """Episodes of alert lines (is_anomalous) separated by > gap_min minutes."""
    con = duckdb.connect()
    con.execute(f"""
        CREATE TEMP TABLE a AS
        SELECT ts, label, service, host FROM read_parquet('{events.as_posix()}') WHERE is_anomalous ORDER BY ts""")
    con.execute(f"""
        CREATE TEMP TABLE g AS
        SELECT *, sum(CASE WHEN prev IS NULL OR ts - prev > INTERVAL {gap_min} MINUTE THEN 1 ELSE 0 END)
                   OVER (ORDER BY ts, rn) AS episode_id
        FROM (SELECT *, lag(ts) OVER (ORDER BY ts, rn) AS prev FROM (SELECT *, row_number() OVER (ORDER BY ts) rn FROM a))""")
    df = con.execute("""
        SELECT episode_id, min(ts) AS start, max(ts) AS "end",
               epoch(max(ts)) - epoch(min(ts)) AS duration_s, count(*) AS n_lines,
               string_agg(DISTINCT label, '|' ORDER BY label) AS categories,
               string_agg(DISTINCT service, '|' ORDER BY service) AS components,
               count(DISTINCT host) AS n_hosts
        FROM g GROUP BY episode_id ORDER BY start""").df()
    df["episode_id"] = range(1, len(df) + 1)
    df["quiet_before_minutes"] = ((df["start"] - df["end"].shift(1)).dt.total_seconds() / 60).round(1)
    df.to_csv(out, index=False)
    return df


def build_anomalous_blocks_hdfs(events: Path, out: Path):
    con = duckdb.connect()
    df = con.execute(f"""
        SELECT b AS block_id, min(ts) AS first_seen, max(ts) AS last_seen, count(*) AS n_lines,
               epoch(max(ts)) - epoch(min(ts)) AS duration_s, bool_or(is_anomalous) AS is_anomalous
        FROM (SELECT ts, is_anomalous, unnest(block_ids) AS b FROM read_parquet('{events.as_posix()}') WHERE block_ids IS NOT NULL)
        GROUP BY b HAVING bool_or(is_anomalous) ORDER BY first_seen""").df()
    df.to_csv(out, index=False)
    return df


def build_windows(events: Path, ds: str, out: Path):
    wmin = config.WINDOW_MIN[ds]
    con = duckdb.connect()
    base = f"""
        SELECT ts, service, level, template_id, event_type, is_error, is_anomalous,
               time_bucket(INTERVAL {wmin} MINUTE, ts) AS window_start
        FROM read_parquet('{events.as_posix()}')"""
    con.execute(f"CREATE TEMP TABLE e AS {base}")
    # first_seen per template over the whole log -> a template is "new" in the window that contains its first_seen
    con.execute(f"""
        CREATE TEMP TABLE tfirst AS
        SELECT template_id, time_bucket(INTERVAL {wmin} MINUTE, min(ts)) AS w FROM e GROUP BY template_id""")
    agg = lambda grp, svc: f"""
        SELECT window_start, {svc} AS service, count(*) AS log_count,
               sum(CASE WHEN event_type='error' THEN 1 ELSE 0 END) AS error_count,
               sum(CASE WHEN event_type='warning' OR level IN ('WARNING','WARN') THEN 1 ELSE 0 END) AS warn_count,
               count(DISTINCT template_id) AS distinct_templates,
               sum(CASE WHEN event_type='restart' THEN 1 ELSE 0 END) AS restart_ct,
               sum(CASE WHEN event_type='timeout' THEN 1 ELSE 0 END) AS timeout_ct,
               sum(CASE WHEN is_anomalous THEN 1 ELSE 0 END) AS anomalous_line_count
        FROM e GROUP BY {grp}"""
    w = con.execute(f"{agg('window_start, service', 'service')} UNION ALL {agg('window_start', chr(39) + 'ALL' + chr(39))}").df()
    newt = con.execute("""
        SELECT w AS window_start, count(*) AS new_templates FROM tfirst GROUP BY w""").df()
    # per-service new templates: template first seen in that service
    newt_svc = con.execute(f"""
        SELECT service, template_id, time_bucket(INTERVAL {wmin} MINUTE, min(ts)) AS window_start
        FROM e GROUP BY service, template_id""").df().groupby(["window_start", "service"]).size().rename("new_templates_svc").reset_index()
    w = w.merge(newt_svc, on=["window_start", "service"], how="left")
    w = w.merge(newt.assign(service="ALL"), on=["window_start", "service"], how="left")
    w["new_templates"] = np.where(w["service"] == "ALL", w["new_templates"], w["new_templates_svc"]).astype("float")
    w = w.drop(columns="new_templates_svc")
    w["new_templates"] = w["new_templates"].fillna(0).astype("int64")
    w["error_rate"] = (w["error_count"] / w["log_count"]).astype("float64")
    w["window_label"] = np.where(w["anomalous_line_count"] > 0, "anomalous", "normal")
    w = w.sort_values(["service", "window_start"]).reset_index(drop=True)
    # rolling median / MAD baselines on the real timeline (time-based window; windows with no logs are absent)
    bw = f"{config.BASELINE_WINDOW_H[ds]}h"
    parts = []
    for svc, g in w.groupby("service", sort=False):
        g = g.set_index("window_start")
        for col in ("log_count", "error_rate", "distinct_templates"):
            roll = g[col].shift(1).rolling(bw, min_periods=3)    # trailing, excludes the current window
            med = roll.median()
            mad = g[col].shift(1).rolling(bw, min_periods=3).apply(lambda x: np.median(np.abs(x - np.median(x))), raw=True)
            g[f"{col}_baseline_median"] = med
            g[f"{col}_baseline_mad"] = mad
        parts.append(g.reset_index())
    w = pd.concat(parts, ignore_index=True)
    cols = ["window_start", "service", "log_count", "error_count", "warn_count", "error_rate", "distinct_templates",
            "new_templates", "restart_ct", "timeout_ct", "anomalous_line_count", "window_label"] + \
           [f"{c}_baseline_{s}" for c in ("log_count", "error_rate", "distinct_templates") for s in ("median", "mad")]
    w = w[cols]
    w.to_parquet(out, index=False)
    return w


HOURLY_BASELINE_DAYS = 7
Z_FLOOR = {"log_count": 0.3, "error_count": 0.3, "distinct_templates": 0.3}   # floors in log1p space


def build_hourly(events: Path, out: Path):
    """Hourly windows per service (+ALL) with GAP-AWARE baselines.

    Rows exist only for hours that contain at least one line, so the trailing 7-day rolling median/MAD (current hour
    excluded) is computed over active hours only. Silent hours neither drag the median to zero nor count as normal.
    Counts are heavy-tailed, so z_* is computed on log1p(x): z = (log1p(x) - median) / max(1.4826 * MAD, floor), with the
    median/MAD of log1p(x) over the same trailing active hours (floors in Z_FLOOR). *_baseline_median/_mad columns are in
    raw units. error_rate is bimodal (an hour is mostly all-error or no-error) so its median/MAD baseline is reported
    but error_count is the better baseline metric."""
    con = duckdb.connect()
    con.execute(f"""
        CREATE TEMP TABLE e AS
        SELECT date_trunc('hour', ts) AS hour, service, template_id, event_type, level, is_error, is_anomalous, ts
        FROM read_parquet('{events.as_posix()}')""")
    con.execute("CREATE TEMP TABLE tf AS SELECT template_id, min(hour) AS h FROM e GROUP BY template_id")
    con.execute("CREATE TEMP TABLE tfs AS SELECT service, template_id, min(hour) AS h FROM e GROUP BY service, template_id")
    agg = lambda grp, svc: f"""
        SELECT hour, {svc} AS service, count(*) AS log_count, sum(is_error::int) AS error_count,
               count(DISTINCT template_id) AS distinct_templates,
               sum(CASE WHEN event_type='restart' THEN 1 ELSE 0 END) AS restart_ct,
               sum(CASE WHEN event_type='timeout' THEN 1 ELSE 0 END) AS timeout_ct,
               sum(is_anomalous::int) AS alert_lines
        FROM e GROUP BY {grp}"""
    w = con.execute(f"{agg('hour, service', 'service')} UNION ALL {agg('hour', chr(39) + 'ALL' + chr(39))}").df()
    nt_all = con.execute("SELECT h AS hour, 'ALL' AS service, count(*) AS new_templates FROM tf GROUP BY h").df()
    nt_svc = con.execute("SELECT h AS hour, service, count(*) AS new_templates FROM tfs GROUP BY h, service").df()
    w = w.merge(pd.concat([nt_all, nt_svc]), on=["hour", "service"], how="left")
    w["new_templates"] = w["new_templates"].fillna(0).astype("int64")
    w["error_rate"] = w["error_count"] / w["log_count"]
    w["window_label"] = np.where(w["alert_lines"] > 0, "alert", "normal")
    w = w.sort_values(["service", "hour"]).reset_index(drop=True)
    parts = []
    mad = lambda x: np.median(np.abs(x - np.median(x)))
    for svc, g in w.groupby("service", sort=False):
        g = g.set_index("hour").sort_index()
        for c in ("log_count", "error_count", "distinct_templates", "error_rate"):
            r = g[c].rolling(f"{HOURLY_BASELINE_DAYS * 24}h", closed="left", min_periods=12)
            g[f"{c}_baseline_median"] = r.median()
            g[f"{c}_baseline_mad"] = r.apply(mad, raw=True)
            if c in Z_FLOOR:
                lg = np.log1p(g[c])
                rl = lg.rolling(f"{HOURLY_BASELINE_DAYS * 24}h", closed="left", min_periods=12)
                g[f"z_{c}"] = (lg - rl.median()) / np.maximum(1.4826 * rl.apply(mad, raw=True), Z_FLOOR[c])
        parts.append(g.reset_index())
    w = pd.concat(parts, ignore_index=True)
    w.to_parquet(out, index=False)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=["bgl", "hdfs"])
    ap.add_argument("--events", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--skip-windows", action="store_true")
    a = ap.parse_args()
    ev = Path(a.events) if a.events else config.events_path(a.ds)
    if a.ds == "bgl":
        e = build_episodes_bgl(ev, config.PROCESSED / f"episodes_bgl{a.tag}.csv")
        print(f"episodes: {len(e)}")
    else:
        b = build_anomalous_blocks_hdfs(ev, config.PROCESSED / f"anomalous_blocks_hdfs{a.tag}.csv")
        print(f"anomalous blocks: {len(b)}")
    build_hourly(ev, config.PROCESSED / f"windows_{a.ds}_1h{a.tag}.parquet")
    print("hourly windows written")
    if not a.skip_windows:
        w = build_windows(ev, a.ds, config.PROCESSED / f"windows_{a.ds}{a.tag}.parquet")
        print(f"windows rows: {len(w):,} services: {w['service'].nunique()}")


if __name__ == "__main__":
    main()

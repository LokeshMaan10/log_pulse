"""Hourly features at scope ALL and per midplane. Reads no ground-truth columns.

    python src/detect/features.py [--dev]
"""
import argparse
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.detect.common import Paths, compute_split, rolling_baseline, write_json  # noqa: E402

TOP_N = 200
BASE_COLS = ["log_count", "error_count", "distinct_templates", "n_hosts_error"]
Z_FLOOR = 0.3
SURPRISE_FLOOR = 0.5


def load_events(con, p: Paths):
    # explicit column list: detectors can never see ground truth
    con.execute(f"""
        CREATE TEMP TABLE e AS
        SELECT date_trunc('hour', ev.ts) AS hour, ev.host, n.midplane, ev.template_id, ev.event_type, ev.is_error
        FROM '{p.events.as_posix()}' ev LEFT JOIN '{p.nodes.as_posix()}' n ON ev.host = n.host""")


def aggregate(con, scope_expr, where):
    w = con.execute(f"""
        SELECT {scope_expr} AS scope, hour, count(*) AS log_count, sum(is_error::int) AS error_count,
               count(DISTINCT template_id) AS distinct_templates,
               sum((event_type='restart')::int) AS restart_ct, sum((event_type='timeout')::int) AS timeout_ct,
               count(DISTINCT host) AS n_hosts_active,
               count(DISTINCT CASE WHEN is_error THEN host END) AS n_hosts_error
        FROM e {where} GROUP BY ALL""").df()
    long = con.execute(f"""
        SELECT {scope_expr} AS scope, hour, template_id, count(*) AS cnt, sum(is_error::int) AS err_cnt,
               count(DISTINCT host) AS n_hosts, count(DISTINCT CASE WHEN is_error THEN host END) AS n_hosts_err
        FROM e {where} GROUP BY ALL ORDER BY scope, hour, template_id""").df()
    first = long.groupby(["scope", "template_id"])["hour"].min().reset_index()
    nt = first.groupby(["scope", "hour"]).size().rename("new_templates").reset_index()
    w = w.merge(nt, on=["scope", "hour"], how="left")
    w["new_templates"] = w["new_templates"].fillna(0).astype(int)
    return w.sort_values(["scope", "hour"]).reset_index(drop=True), long


def template_baseline(long, n_windows):
    """Per template: median and MAD of log1p(count) over all TRAIN windows of this scope type (zeros included)."""
    rows = []
    for tid, g in long.groupby("template_id"):
        v = np.log1p(g["cnt"].to_numpy(dtype=float))
        if len(v) * 2 < n_windows:          # present in under half the windows: median and MAD are both 0
            med, mad = 0.0, 0.0
        else:
            full = np.concatenate([v, np.zeros(n_windows - len(v))])
            med = float(np.median(full))
            mad = float(np.median(np.abs(full - med)))
        rows.append((tid, med, mad))
    return pd.DataFrame(rows, columns=["template_id", "t_med", "t_mad"])


def add_features(w, long, split, top_ids):
    train_w = w[w["hour"] < split]
    tl = long[long["hour"] < split]
    base = template_baseline(tl, len(train_w))
    train_counts = tl.groupby("template_id")["cnt"].sum().rename("train_count")
    long = long.merge(base, on="template_id", how="left").merge(train_counts, on="template_id", how="left")
    long[["t_med", "t_mad", "train_count"]] = long[["t_med", "t_mad", "train_count"]].fillna(0)
    long["surprise"] = (np.log1p(long["cnt"]) - long["t_med"]) / np.maximum(1.4826 * long["t_mad"], SURPRISE_FLOOR)
    long["base_count"] = np.expm1(long["t_med"]).round(1)

    top = long.loc[long.groupby(["scope", "hour"])["surprise"].idxmax(), ["scope", "hour", "surprise", "template_id"]]
    top = top.rename(columns={"surprise": "max_surprise", "template_id": "max_surprise_template"})
    w = w.merge(top, on=["scope", "hour"], how="left")

    # gap-aware rolling baselines and robust z
    parts = []
    for _, g in w.groupby("scope", sort=False):
        g = g.copy()
        for c in BASE_COLS:
            med, mad = rolling_baseline(g, c)
            g[f"{c}_med"], g[f"{c}_mad"] = med, mad
        parts.append(g)
    w = pd.concat(parts, ignore_index=True)
    for c in BASE_COLS:
        # too little history (quiet hardware): fall back to the TRAIN median of this scope type
        fb = float(np.log1p(train_w[c]).median())
        med = w[f"{c}_med"].fillna(fb)
        scale = np.maximum(1.4826 * w[f"{c}_mad"].fillna(0), Z_FLOOR)
        w[f"z_{c}"] = (np.log1p(w[c]) - med) / scale
        w[f"{c}_med"] = np.expm1(med)
        w[f"{c}_hi"] = np.expm1(med + 3.5 * scale)

    # template count vector: top-N (by TRAIN count) + other
    sub = long[long["template_id"].isin(top_ids)]
    vec = sub.pivot_table(index=["scope", "hour"], columns="template_id", values="cnt", aggfunc="sum", fill_value=0)
    vec = vec.reindex(columns=top_ids, fill_value=0)
    vec.columns = [f"t_{i}" for i in top_ids]
    w = w.merge(vec.reset_index(), on=["scope", "hour"], how="left")
    cols = [f"t_{i}" for i in top_ids]
    w[cols] = w[cols].fillna(0).astype("int32")
    w["t_other"] = (w["log_count"] - w[cols].sum(axis=1)).astype("int32")
    return w.copy(), long


def build(dev=False):
    p = Paths(dev)
    t0, t1, split = compute_split(p.events)
    con = duckdb.connect()
    load_events(con, p)
    top_ids = [r[0] for r in con.execute(
        f"SELECT template_id FROM e WHERE hour < ? GROUP BY 1 ORDER BY count(*) DESC, 1 LIMIT {TOP_N}",
        [split]).fetchall()]
    longs = []
    for kind, expr, where, path in (("all", "'ALL'", "", p.feat_all),
                                    ("midplane", "midplane", "WHERE midplane IS NOT NULL", p.feat_mid)):
        w, long = aggregate(con, expr, where)
        w, long = add_features(w, long, split, top_ids)
        w.to_parquet(path, index=False)
        longs.append(long.assign(kind=kind))
        print(f"features[{kind}]: {len(w):,} windows, {w['scope'].nunique()} scopes")
    pd.concat(longs, ignore_index=True).to_parquet(p.tcounts, index=False)
    write_json(p.meta, {"dev": dev, "start": str(t0), "end": str(t1), "split": str(split),
                        "n_template_features": len(top_ids)})
    print(f"TRAIN {t0:%Y-%m-%d} to {split:%Y-%m-%d %H:00} | TEST to {t1:%Y-%m-%d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    build(ap.parse_args().dev)

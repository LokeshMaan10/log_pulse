"""Evaluation on TEST. This is the ONLY detection-stage module that reads ground truth.

An anomaly matches an episode when the times overlap and, for midplane scope, the episode has alert lines on that
midplane. Windows are hourly, so delays have hourly granularity.
"""
import argparse
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.detect.anomalies import intervals, merge_windows  # noqa: E402
from src.detect.common import HOUR, Paths, read_json, write_json  # noqa: E402

PAD = HOUR


def load_episodes(p: Paths, meta):
    eps = pd.read_csv(p.episodes, parse_dates=["start", "end"])
    eps = eps[(eps["start"] >= pd.Timestamp(meta["start"])) & (eps["end"] <= pd.Timestamp(meta["end"]))].reset_index(drop=True)
    al = duckdb.connect().execute(f"""
        SELECT e.ts, n.midplane, e.host FROM '{p.events.as_posix()}' e LEFT JOIN '{p.nodes.as_posix()}' n ON e.host = n.host
        WHERE e.is_anomalous ORDER BY e.ts""").df()
    al["ts"] = al["ts"].astype("datetime64[us]")
    key = eps[["start", "episode_id"]].assign(start=eps["start"].astype("datetime64[us]"))
    m = pd.merge_asof(al, key, left_on="ts", right_on="start")
    mids = m.dropna(subset=["midplane", "episode_id"]).groupby("episode_id")["midplane"].agg(set).to_dict()
    prim = m.dropna(subset=["midplane", "episode_id"]).groupby("episode_id")["midplane"].agg(
        lambda s: s.value_counts().index[0]).to_dict()
    node = m.dropna(subset=["host", "episode_id"]).groupby("episode_id")["host"].agg(
        lambda s: s.value_counts().index[0]).to_dict()
    eps["primary_node"] = [node.get(i) for i in eps["episode_id"]]
    eps["midplanes"] = [mids.get(i, set()) for i in eps["episode_id"]]
    eps["primary_midplane"] = [prim.get(i) for i in eps["episode_id"]]
    return eps


def match_matrix(iv: pd.DataFrame, eps: pd.DataFrame, pad):
    """bool [n_intervals, n_episodes]"""
    s, e = iv["start"].to_numpy("datetime64[us]"), iv["end"].to_numpy("datetime64[us]")
    es = (eps["start"] - pad).to_numpy("datetime64[us]")
    ee = (eps["end"] + pad).to_numpy("datetime64[us]")
    m = (s[:, None] <= ee[None, :]) & (e[:, None] > es[None, :])
    scope = iv["scope"].to_numpy()
    mids = eps["midplanes"].tolist()
    for i in np.nonzero(scope != "ALL")[0]:
        for j in np.nonzero(m[i])[0]:
            if scope[i] not in mids[j]:
                m[i, j] = False
    return m


def score(name, iv, eps, split, active_hours, step=HOUR):
    iv = iv[iv["start"] >= split].reset_index(drop=True)
    hit, ben = iv[~iv["benign"]].reset_index(drop=True), iv[iv["benign"]].reset_index(drop=True)
    test = eps[eps["start"] >= split].reset_index(drop=True)
    strict = match_matrix(hit, test, pd.Timedelta(0))
    found = strict.any(axis=0)
    big = (test["n_lines"] >= 100).to_numpy()
    delays, avail = [], []
    for j in np.nonzero(found)[0]:
        first = hit.loc[strict[:, j], "start"].clip(lower=test.at[j, "start"].floor(step)).min()
        delays.append(max(0.0, (first - test.at[j, "start"]).total_seconds() / 60))
        avail.append((first + step - test.at[j, "start"]).total_seconds() / 60)
    ok = match_matrix(hit, eps, PAD).any(axis=1)
    days = pd.Series(active_hours).dt.date.nunique()
    flagged = set()
    for r in hit.itertuples():
        flagged.update(pd.date_range(r.start, r.end - step, freq=step))
    ben_clean = ~match_matrix(ben, eps, pd.Timedelta(0)).any(axis=1) if len(ben) else np.array([])
    return {"method": name, "alerts": len(hit), "flagged_hour_share": round(len(flagged & set(active_hours)) / len(active_hours), 3),
            "test_episodes": len(test), "episode_recall": round(float(found.mean()), 3) if len(test) else None,
            "episodes_ge100": int(big.sum()), "recall_ge100": round(float(found[big].mean()), 3) if big.any() else None,
            "precision": round(float(ok.mean()), 3) if len(hit) else None,
            "false_alarms_per_active_day": round(float((~ok).sum()) / days, 2),
            "median_delay_min": round(float(np.median(delays)), 1) if delays else None,
            "median_alert_ready_min": round(float(np.median(avail)), 1) if avail else None,
            "benign_tags": len(ben), "benign_no_episode_share": round(float(ben_clean.mean()), 3) if len(ben) else None}


def run(dev=False):
    p = Paths(dev)
    meta = read_json(p.meta)
    split = pd.Timestamp(meta["split"])
    det = pd.read_parquet(p.det)
    eps = load_episodes(p, meta)
    active = det.loc[(det["scope"] == "ALL") & (det["hour"] >= split), "hour"].tolist()

    rows = []
    iv_all = intervals(merge_windows(det))
    rows.append(score("LogPulse (D1+D2+D3)", iv_all, eps, split, active))
    recs = read_json(p.anomalies, [])
    hm = pd.DataFrame([{"scope": a["scope"], "start": pd.Timestamp(a["window_start"]),
                        "end": pd.Timestamp(a["window_end"]), "benign": False}
                       for a in recs if a["severity"] in ("High", "Medium") and a["type"] != "benign_burst"])
    rows.append(score("LogPulse High+Medium only", hm, eps, split, active))
    rows.append(score("LogPulse, ALL scope only", iv_all[iv_all["scope"] == "ALL"], eps, split, active))
    rows.append(score("LogPulse, no benign suppression", intervals(merge_windows(det, suppress=False)), eps, split, active))
    for d, n in (("d1", "ablation: D1 only"), ("d2", "ablation: D2 only"), ("d3", "ablation: D3 only")):
        rows.append(score(n, intervals(merge_windows(det, use=(d,))), eps, split, active))
    # naive baselines, system-wide
    b1 = duckdb.connect().execute(f"""
        SELECT DISTINCT date_trunc('hour', ts) AS hour FROM '{p.events.as_posix()}'
        WHERE level IN ('FATAL', 'FAILURE') ORDER BY 1""").df()
    fa = pd.read_parquet(p.feat_all, columns=["scope", "hour", "z_log_count"])
    for name, hours in (("B1: any FATAL/FAILURE in hour", b1["hour"]),
                        ("B2: volume z > 3", fa.loc[fa["z_log_count"] > 3, "hour"])):
        x = pd.DataFrame({"scope": "ALL", "hour": hours.astype("datetime64[us]"), "d1_fired": True, "benign": False})
        rows.append(score(name, intervals(merge_windows(x, use=("d1",))), eps, split, active))
    table = pd.DataFrame(rows)
    table.to_csv(p.out / "eval_bgl.csv", index=False)

    # fill label_match on the anomaly records (the evaluator is the only writer of this field)
    iv = pd.DataFrame([{"scope": a["scope"], "start": pd.Timestamp(a["window_start"]),
                        "end": pd.Timestamp(a["window_end"])} for a in recs])
    strict, padded = match_matrix(iv, eps, pd.Timedelta(0)), match_matrix(iv, eps, PAD)
    ids = eps["episode_id"].to_numpy()
    for i, a in enumerate(recs):
        a["label_match"] = {"period": "test" if iv.at[i, "start"] >= split else "train",
                            "overlaps_episode": bool(strict[i].any()), "matched_pm1h": bool(padded[i].any()),
                            "episode_ids": [int(x) for x in ids[padded[i]]][:20]}
    write_json(p.anomalies, recs)
    with pd.option_context("display.width", 250):
        print(f"TEST from {split:%Y-%m-%d %H:00}; {len(active):,} active hours; delays have hourly granularity")
        print(table.set_index("method").T.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    run(ap.parse_args().dev)

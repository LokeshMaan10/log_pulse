"""Three label-free detectors plus benign-burst suppression. Every threshold is learned on TRAIN only.

D1 statistical spike   robust z on error_count / distinct_templates / n_hosts_error
D2 template pattern    template surprise OR rare/unseen error template OR one error template on >= k hosts
D3 Isolation Forest    on TF-IDF-normalised template-count vectors

Output: one row per (scope, window) with score / fired / reason per detector.
"""
import argparse
import sys
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.detect.common import Paths, read_json, write_json  # noqa: E402

D1_FEATURES = ["error_count", "distinct_templates", "n_hosts_error"]
TARGET_RATE = 0.01
D1_START_Z = 3.5
RARE_TRAIN_COUNT = 5            # a template with <= this many TRAIN lines is "rare or never seen"
SURPRISE_MIN_COUNT = 10
MIN_K_HOSTS = {"all": 64, "midplane": 32}
ROUTINE_DAY_SHARE = 0.30
ROUTINE_MIN_COUNT = 100
ROUTINE_EXCESS_SHARE = 0.80


def routine_templates(p: Paths, split):
    """Frequent templates seen on many TRAIN days: normal operating noise, learned without labels."""
    df = duckdb.connect().execute(f"""
        WITH tr AS (SELECT template_id, CAST(ts AS DATE) AS d FROM '{p.events.as_posix()}' WHERE ts < ?)
        SELECT template_id, count(*) AS train_count, count(DISTINCT d) AS days,
               count(DISTINCT d) * 1.0 / (SELECT count(DISTINCT d) FROM tr) AS day_share
        FROM tr GROUP BY 1""", [split]).df()
    return df[(df["day_share"] >= ROUTINE_DAY_SHARE) & (df["train_count"] >= ROUTINE_MIN_COUNT)]


def d1_spike(w, train, thr=None):
    z = w[[f"z_{c}" for c in D1_FEATURES]].to_numpy()
    score = z.max(axis=1)
    which = np.array(D1_FEATURES)[z.argmax(axis=1)]
    thr = float(np.quantile(score[train], 1 - TARGET_RATE)) if thr is None else thr
    fired = score > thr
    reason = np.where(fired, [f"{f} robust z={s:.1f} > {thr:.1f}" for f, s in zip(which, score)], "")
    return score, fired, reason, thr


def d2_pattern(w, long, train, kind, saved=None):
    key = ["scope", "hour"]
    idx = pd.MultiIndex.from_frame(w[key])
    # (a) surprise: the largest surprise among templates with a meaningful count
    s = long[long["cnt"] >= SURPRISE_MIN_COUNT]
    s = s.loc[s.groupby(key)["surprise"].idxmax()].set_index(key)
    sur = s["surprise"].reindex(idx).fillna(0).to_numpy()
    sur_t = s["template_id"].reindex(idx).fillna(-1).to_numpy()
    thr_s = float(np.quantile(sur[train], 1 - TARGET_RATE)) if saved is None else saved["surprise"]
    f_sur = sur > thr_s
    # (b) rare or unseen template at ERROR level
    r = long[(long["train_count"] <= RARE_TRAIN_COUNT) & (long["err_cnt"] > 0)]
    r = r.sort_values("err_cnt", ascending=False).drop_duplicates(key).set_index(key)
    rare_t = r["template_id"].reindex(idx).fillna(-1).to_numpy()
    f_rare = rare_t >= 0
    # (c) one error template on many hosts
    m = long[long["n_hosts_err"] > 0]
    m = m.sort_values(["n_hosts_err", "err_cnt"], ascending=False, kind="stable").drop_duplicates(key).set_index(key)
    hosts = m["n_hosts_err"].reindex(idx).fillna(0).to_numpy()
    host_t = m["template_id"].reindex(idx).fillna(-1).to_numpy()
    if saved is None:
        k = int(max(MIN_K_HOSTS[kind], np.ceil(np.quantile(hosts[train], 1 - TARGET_RATE))))
    else:
        k = saved["k_hosts"]
    f_multi = hosts >= k

    fired = f_sur | f_rare | f_multi
    reasons = []
    for i in range(len(w)):
        parts = []
        if f_multi[i]:
            parts.append(f"template {int(host_t[i])} on {int(hosts[i])} hosts (k={k})")
        if f_rare[i]:
            parts.append(f"rare/unseen error template {int(rare_t[i])}")
        if f_sur[i]:
            parts.append(f"template {int(sur_t[i])} surprise {sur[i]:.1f} > {thr_s:.1f}")
        reasons.append("; ".join(parts))
    score = np.maximum(sur / max(thr_s, 1e-9), hosts / k)
    extra = dict(d2_multihost=f_multi, d2_rare=f_rare, d2_surprise=f_sur,
                 d2_multi_template=host_t.astype(int), d2_rare_template=rare_t.astype(int),
                 d2_surprise_template=sur_t.astype(int))
    return score, fired, np.array(reasons), extra, {"surprise": thr_s, "k_hosts": k}


def d3_iforest(w, train, fitted=None):
    cols = [c for c in w.columns if c.startswith("t_")]
    x = w[cols].to_numpy(dtype=float)
    if fitted is None:
        tf = TfidfTransformer(sublinear_tf=True).fit(x[train])
        model = IsolationForest(n_estimators=200, contamination=TARGET_RATE, random_state=0, n_jobs=-1)
        model.fit(tf.transform(x[train]))
    else:
        tf, model = fitted
    score = -model.score_samples(tf.transform(x))
    thr = float(-model.offset_)
    fired = score > thr
    reason = np.where(fired, "unusual template mix (Isolation Forest)", "")
    return score, fired, reason, thr, (tf, model)


def benign_flags(w, long, det, routine_ids):
    """Share of the window's excess lines (above each template's TRAIN median) that comes from routine templates."""
    x = long[["scope", "hour", "template_id", "cnt", "base_count"]].copy()
    x["excess"] = (x["cnt"] - x["base_count"]).clip(lower=0)
    x["routine_excess"] = np.where(x["template_id"].isin(routine_ids), x["excess"], 0.0)
    g = x.groupby(["scope", "hour"])[["excess", "routine_excess"]].sum()
    g = g.reindex(pd.MultiIndex.from_frame(w[["scope", "hour"]])).fillna(0)
    share = np.where(g["excess"] > 0, g["routine_excess"] / g["excess"].where(g["excess"] > 0, 1), 0.0)
    # a non-routine multi-host or rare error signature is never hidden behind routine volume
    novel = (det["d2_multihost"] & ~det["d2_multi_template"].isin(routine_ids)) | det["d2_rare"]
    return share, (share >= ROUTINE_EXCESS_SHARE) & ~novel.to_numpy()


def run(dev=False):
    p = Paths(dev)
    meta = read_json(p.meta)
    split = pd.Timestamp(meta["split"])
    routine = routine_templates(p, split.to_pydatetime())
    routine_ids = set(routine["template_id"])
    longs = pd.read_parquet(p.tcounts)
    out, thresholds = [], {"routine_template_ids": sorted(int(i) for i in routine_ids)}
    for kind, path in (("all", p.feat_all), ("midplane", p.feat_mid)):
        w = pd.read_parquet(path)
        long = longs[longs["kind"] == kind]
        train = (w["hour"] < split).to_numpy()
        det = w[["scope", "hour"]].copy()
        det["kind"] = kind
        s1, f1, r1, t1 = d1_spike(w, train)
        s2, f2, r2, extra, t2 = d2_pattern(w, long, train, kind)
        s3, f3, r3, t3, fitted = d3_iforest(w, train)
        joblib.dump(fitted, p.d3_model(kind))
        for name, s, f, r in (("d1", s1, f1, r1), ("d2", s2, f2, r2), ("d3", s3, f3, r3)):
            det[f"{name}_score"], det[f"{name}_fired"], det[f"{name}_reason"] = s, f, r
        for k, v in extra.items():
            det[k] = v
        det["routine_share"], det["benign"] = benign_flags(w, long, det, routine_ids)
        det["benign"] &= det["d1_fired"] | det["d2_fired"] | det["d3_fired"]
        # "very high" = above the TRAIN 99.9th percentile of that detector's score
        very = {n: float(np.quantile(det.loc[train, f"{n}_score"], 0.999)) for n in ("d1", "d2", "d3")}
        thresholds[kind] = {"d1_z": t1, "d1_start_z": D1_START_Z, "d2": t2, "d3_score": t3, "very_high": very,
                            "train_fire_rate": {n: float(det.loc[train, f"{n}_fired"].mean()) for n in ("d1", "d2", "d3")}}
        out.append(det)
    det = pd.concat(out, ignore_index=True)
    det.to_parquet(p.det, index=False)
    write_json(p.out / "thresholds.json", thresholds)
    print(f"detections: {len(det):,} windows | routine templates: {len(routine_ids)} | "
          f"benign-burst windows: {int(det['benign'].sum()):,}")
    for kind in ("all", "midplane"):
        t = thresholds[kind]
        print(f"  {kind}: D1 z>{t['d1_z']:.2f}, D2 surprise>{t['d2']['surprise']:.2f} k={t['d2']['k_hosts']}, "
              f"TRAIN fire rates " + ", ".join(f"{k}={v:.2%}" for k, v in t["train_fire_rate"].items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    run(ap.parse_args().dev)

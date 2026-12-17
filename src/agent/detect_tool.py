"""Run D1-D3 plus benign suppression on a requested period, as an agent tool.

Uses the saved features and the thresholds, routine templates and Isolation Forest learned on TRAIN. Nothing is
re-tuned or re-trained, no ground truth is read, and nothing is written.
"""
import joblib
import pandas as pd

from src.detect.anomalies import DETECTORS, intervals, merge_windows
from src.detect.common import HOUR, read_json
from src.detect.detectors import benign_flags, d1_spike, d2_pattern, d3_iforest


def detect(p, start, end, midplane=None, load=None):
    """Returns (per-window detections for hours in [start, end), list of scope kinds run)."""
    load = load or pd.read_parquet          # load(path, filters=...) lets a caller serve the same tables from memory
    thr = read_json(p.out / "thresholds.json")
    routine = set(thr["routine_template_ids"])
    kinds = [("midplane", p.feat_mid)] if midplane else [("all", p.feat_all), ("midplane", p.feat_mid)]
    period = [("hour", ">=", start), ("hour", "<", end)]
    out = []
    for kind, path in kinds:
        flt = period + ([("scope", "==", midplane)] if midplane else [])
        w = load(path, filters=flt).reset_index(drop=True)
        if w.empty:
            continue
        long = load(p.tcounts, filters=flt + [("kind", "==", kind)])
        t = thr[kind]
        det = w[["scope", "hour"]].copy()
        det["kind"] = kind
        s1, f1, r1, _ = d1_spike(w, slice(None), thr=t["d1_z"])
        s2, f2, r2, extra, _ = d2_pattern(w, long, slice(None), kind, saved=t["d2"])
        s3, f3, r3, _, _ = d3_iforest(w, None, fitted=joblib.load(p.d3_model(kind)))
        f3 = s3 > t["d3_score"]
        for name, s, f, r in (("d1", s1, f1, r1), ("d2", s2, f2, r2), ("d3", s3, f3, r3)):
            det[f"{name}_score"], det[f"{name}_fired"], det[f"{name}_reason"] = s, f, r
        for k, v in extra.items():
            det[k] = v
        det["routine_share"], det["benign"] = benign_flags(w, long, det, routine)
        det["benign"] &= det["d1_fired"] | det["d2_fired"] | det["d3_fired"]
        out.append(det)
    return (pd.concat(out, ignore_index=True) if out else pd.DataFrame()), [k for k, _ in kinds]


def compare_with_records(det, records, start, end, midplane=None):
    """Match live detections to saved anomaly records for the same period, hour by hour."""
    live, groups = set(), []
    if len(det) and det[[f"{d}_fired" for d in DETECTORS]].any(axis=None):
        f = merge_windows(det)
        live = {(r.scope, r.hour, bool(r.is_benign)) for r in f.itertuples()}
        groups = intervals(f).to_dict("records")
    saved, by_key = set(), {}
    for a in records:
        if midplane and a["scope"] != midplane:
            continue
        ws, we = pd.Timestamp(a["window_start"]), pd.Timestamp(a["window_end"])
        if we <= start or ws >= end:
            continue
        benign = a["type"] == "benign_burst"
        for h in pd.date_range(max(ws, start.ceil("h")), min(we, end) - HOUR, freq="h"):
            saved.add((a["scope"], h, benign))
            by_key[(a["scope"], h, benign)] = a
    matched = {by_key[k]["id"]: by_key[k] for k in live if k in by_key}
    return {"groups": groups, "records": list(matched.values()), "live_windows": len(live),
            "only_live": len(live - saved), "only_saved": len(saved - live)}

"""Per-chunk cleaning. Every step records counts in `stats`; ingest writes them to outputs/profiles/cleaning_report.json.

Input: raw parsed chunk from parse.py. Output: DataFrame in the unified event schema (+ line_id for evidence links;
template columns are filled by the ingest driver)."""
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.schema import BGL_ERROR_LEVELS, KNOWN_LEVELS, LEVEL_MAP  # noqa: E402
from src.explore.taxonomy import classify  # noqa: E402

CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
BLK_RE = re.compile(r"blk_-?\d+")
IP_RE = r"(\d{1,3}(?:\.\d{1,3}){3})"
HDFS_ERROR_LEVELS = {"ERROR", "FATAL", "SEVERE", "FAILURE"}


def new_stats():
    return {"rows_in": 0, "rows_out": 0, "control_char_messages_fixed": 0, "whitespace_trimmed_messages": 0,
            "level_standardised": Counter(), "level_unknown": 0, "component_map": {},
            "ts_fallback_to_unix": 0, "ts_unparseable": 0, "out_of_order_rows": 0,
            "host_unknown_set_null": 0, "_max_ts": None}


def _std_level(s: pd.Series, stats):
    raw = s.fillna("").str.strip().str.upper()
    mapped = raw.replace(LEVEL_MAP)
    changed = (mapped != s.fillna(""))
    for k, v in pd.DataFrame({"raw": s[changed], "to": mapped[changed]}).value_counts().items():
        stats["level_standardised"][f"{k[0]}->{k[1]}"] += int(v)
    unknown = ~mapped.isin(KNOWN_LEVELS)
    stats["level_unknown"] += int(unknown.sum())
    return mapped.where(~unknown, "UNKNOWN")


def _std_component(s: pd.Series, stats):
    clean = s.fillna("").str.strip().str.rstrip(":")
    for (r, c), n in pd.DataFrame({"r": s, "c": clean}).value_counts().items():
        stats["component_map"].setdefault(r, {"to": c, "rows": 0})["rows"] += int(n)
    return clean.replace("", "UNKNOWN")


def _std_message(s: pd.Series, stats):
    before = s.fillna("")
    no_ctrl = before.str.replace(CTRL_RE, " ", regex=True)
    stats["control_char_messages_fixed"] += int((no_ctrl != before).sum())
    out = no_ctrl.str.strip()
    stats["whitespace_trimmed_messages"] += int((out != no_ctrl).sum())
    return out


def _track_order(ts: pd.Series, stats):
    v = ts.values.astype("datetime64[us]").astype("int64")
    prev = stats["_max_ts"]
    run = np.maximum.accumulate(v)
    prev_run = np.concatenate([[prev if prev is not None else v[0]], run[:-1]])
    prev_run = np.maximum(prev_run, prev if prev is not None else v[0])
    stats["out_of_order_rows"] += int((v < prev_run).sum())
    stats["_max_ts"] = int(max(run[-1], prev if prev is not None else run[-1]))


def clean_bgl(df: pd.DataFrame, stats) -> pd.DataFrame:
    stats["rows_in"] += len(df)
    dt = pd.to_datetime(df["dt_str"], format="%Y-%m-%d-%H.%M.%S.%f", errors="coerce")
    bad = dt.isna()
    if bad.any():   # fallback: unix seconds, shifted to log-local PDT (UTC-7)
        fb = pd.to_datetime(df.loc[bad, "unix_ts"], unit="s", errors="coerce") - pd.Timedelta(hours=7)
        dt = dt.where(~bad, fb)
        stats["ts_fallback_to_unix"] += int(bad.sum())
        stats["ts_unparseable"] += int(dt.isna().sum())
    keep = ~dt.isna()
    df, dt = df[keep], dt[keep]
    level = _std_level(df["level_raw"], stats)
    msg = _std_message(df["message"], stats)
    unknown_host = df["node"].isin(["-", "NULL"])         # '-' (missing node field) and the literal node name NULL
    host = df["node"].where(~unknown_host, None)
    stats["host_unknown_set_null"] += int(unknown_host.sum())
    stats["host_literal_NULL_set_null"] = stats.get("host_literal_NULL_set_null", 0) + int((df["node"] == "NULL").sum())
    label = df["label_raw"].where(df["label_raw"] != "-", None)
    is_error = level.isin(BGL_ERROR_LEVELS)
    out = pd.DataFrame({
        "ts": dt.astype("datetime64[us]"), "source": "bgl", "service": _std_component(df["component"], stats),
        "host": host, "level": level, "template_id": np.int32(0), "template": None, "message": msg,
        "is_error": is_error, "event_type": classify(level, msg, is_error), "label": label,
        "is_anomalous": label.notna(), "block_ids": None, "request_id": None, "instance_id": None,
        "line_id": df["line_id"].astype("int64"),
    })
    _track_order(out["ts"], stats)
    stats["rows_out"] += len(out)
    return out.reset_index(drop=True)


def clean_hdfs(df: pd.DataFrame, stats, block_label: dict) -> pd.DataFrame:
    stats["rows_in"] += len(df)
    dt = pd.to_datetime(df["date"] + df["time"], format="%y%m%d%H%M%S", errors="coerce")
    keep = ~dt.isna()
    stats["ts_unparseable"] += int((~keep).sum())
    df, dt = df[keep], dt[keep]
    level = _std_level(df["level_raw"], stats)
    msg = _std_message(df["message"], stats)
    host = msg.str.extract(IP_RE, expand=False)
    blocks = [list(dict.fromkeys(BLK_RE.findall(m))) for m in msg.values]
    lab, anom = [], []
    for bl in blocks:
        if not bl:
            lab.append(None); anom.append(False); continue
        flags = [block_label.get(b) for b in bl]
        if any(f is True for f in flags):
            lab.append("Anomaly"); anom.append(True)
        elif any(f is False for f in flags):
            lab.append("Normal"); anom.append(False)
        else:
            lab.append(None); anom.append(False)
    is_error = level.isin(HDFS_ERROR_LEVELS)
    out = pd.DataFrame({
        "ts": dt.astype("datetime64[us]"), "source": "hdfs", "service": _std_component(df["component"], stats),
        "host": host, "level": level, "template_id": np.int32(0), "template": None, "message": msg,
        "is_error": is_error, "event_type": classify(level, msg, is_error), "label": lab,
        "is_anomalous": anom, "block_ids": [b if b else None for b in blocks], "request_id": None, "instance_id": None,
        "line_id": df["line_id"].astype("int64"),
    })
    _track_order(out["ts"], stats)
    stats["rows_out"] += len(out)
    return out.reset_index(drop=True)

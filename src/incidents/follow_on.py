"""How often another incident followed an incident, measured on TRAIN. A historical rate, not a prediction of cause.

    python src/incidents/follow_on.py   -> outputs/incidents/follow_on_rates.json
Reads detections only (no ground truth).
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config  # noqa: E402
from src.incidents.correlator import LOCAL_MIDPLANES, Correlator, normalise  # noqa: E402

RATES = config.OUT / "incidents" / "follow_on_rates.json"
AFTER = pd.Timedelta(hours=6)


def bgl_anomalies(ms, start, end):
    """5-minute D2 over [start, end) as normalised anomalies, built in one pass (no per-tick model calls)."""
    from src.serving.model_service import FIVE
    frames = []
    for kind in ("all", "midplane"):
        w, long = ms._five_frames(start, end, kind)
        det, long = ms.detect_d2_5min(w, long, kind)
        f = det[det["d2_fired"] & ~det["benign"]].copy()
        f["tid"] = np.where(f["d2_multihost"], f["d2_multi_template"], np.where(f["d2_rare"], f["d2_rare_template"], f["d2_surprise_template"]))
        f = f.merge(long[["scope", "hour", "template_id", "cnt"]], left_on=["scope", "hour", "tid"],
                    right_on=["scope", "hour", "template_id"], how="left")
        frames.append(f)
    f = pd.concat(frames, ignore_index=True)
    ms.con.register("req", f[["scope", "hour", "tid"]].assign(rid=np.arange(len(f))))
    hw = ms.con.execute("""
        SELECT r.rid, count(DISTINCT ev.host) AS n_hosts, list(DISTINCT n.midplane) AS midplanes, list(DISTINCT n.rack) AS racks,
               list(DISTINCT n.card_type) AS card_types
        FROM req r JOIN bgl_events ev ON ev.template_id = r.tid AND ev.ts >= r.hour AND ev.ts < r.hour + INTERVAL 5 MINUTE
        LEFT JOIN nodes n ON ev.host = n.host
        WHERE r.scope = 'ALL' OR n.midplane = r.scope GROUP BY r.rid""").df().set_index("rid")
    out = []
    for rid, r in enumerate(f.itertuples()):
        h = hw.loc[rid] if rid in hw.index else None
        clean = lambda v: [] if h is None else sorted(x for x in v if isinstance(x, str))
        tpl = ms.templates.get(int(r.tid), "?")
        rec = {"scope": r.scope, "source": "bgl", "window_start": str(r.hour), "window_end": str(r.hour + FIVE),
               "severity": "High" if r.d2_multihost else "Low", "type": "multi_host_failure" if r.d2_multihost else "rare_template",
               "detectors": ["D2_template"], "observed": {}, "baseline": {}, "scores": {}, "sample_lines": [""],
               "top_templates": [{"template_id": int(r.tid), "template": tpl, "count": int(r.cnt) if r.cnt == r.cnt else 0,
                                  "baseline": 0.0, "surprise": 0.0}],
               "affected": {"n_hosts": 0 if h is None else int(h["n_hosts"]), "midplanes": clean(h["midplanes"] if h is not None else []),
                            "racks": clean(h["racks"] if h is not None else []), "card_types": clean(h["card_types"] if h is not None else []),
                            "top_hosts": []}, "explanation": tpl[:80]}
        out.append(normalise(rec, {}))
    return sorted(out, key=lambda a: (a["start"], a["anomaly_id"]))


def group(anomalies):
    """Run the correlator over precomputed anomalies, tick by tick."""
    c, batch, at = Correlator(), [], None
    for a in anomalies:
        if at is not None and a["start"] != at:
            c.update(pd.Timestamp(at) + pd.Timedelta(minutes=5), batch)
            batch = []
        batch.append(a)
        at = a["start"]
    if batch:
        c.update(pd.Timestamp(at) + pd.Timedelta(minutes=5), batch)
    return c


def build(ms):
    first = pd.Timestamp(ms.meta["start"])
    c = group(bgl_anomalies(ms, first, ms.split))
    inc = sorted(c.incidents.values(), key=lambda i: i["opened_at"])
    t = np.array([i["opened_at"] for i in inc], dtype="datetime64[us]")
    six = np.timedelta64(6, "h")
    windows = np.arange(np.datetime64(first, "us"), np.datetime64(ms.split, "us"), six)
    base = float(np.mean([((t >= w) & (t < w + six)).any() for w in windows]))
    followed = {"any": [], "same_midplane": [], "same_card_type": []}
    for i, a in enumerate(inc):
        later = [b for b in inc[i + 1:] if b["opened_at"] - a["opened_at"] <= AFTER]
        followed["any"].append(bool(later))
        mids = set(a["hardware"]["midplanes"])
        if mids and len(mids) <= LOCAL_MIDPLANES:
            followed["same_midplane"].append(any(mids & set(b["hardware"]["midplanes"]) for b in later))
        cards = set(a["hardware"]["card_types"])
        if cards:
            followed["same_card_type"].append(any(cards & set(b["hardware"]["card_types"]) for b in later))
    per_mid = {}
    for i in inc:
        for m in i["hardware"]["midplanes"]:
            per_mid.setdefault(m, []).append(np.datetime64(i["opened_at"], "us"))
    mid_base = float(np.mean([np.mean([((np.array(v) >= w) & (np.array(v) < w + six)).any() for w in windows]) for v in per_mid.values()]))
    rates = {"period": "TRAIN", "within_hours": 6, "train_incidents": len(inc),
             "any": {"rate": round(float(np.mean(followed["any"])), 3), "base_rate": round(base, 3), "n": len(followed["any"])},
             "same_midplane": {"rate": round(float(np.mean(followed["same_midplane"])), 3), "base_rate": round(mid_base, 3),
                               "n": len(followed["same_midplane"])},
             "same_card_type": {"rate": round(float(np.mean(followed["same_card_type"])), 3), "base_rate": round(base, 3),
                                "n": len(followed["same_card_type"])}}
    RATES.parent.mkdir(parents=True, exist_ok=True)
    RATES.write_text(json.dumps(rates, indent=1), encoding="utf-8")
    load_rates.cache_clear()
    return rates


@lru_cache(maxsize=1)
def load_rates():
    return json.loads(RATES.read_text(encoding="utf-8")) if RATES.exists() else None


def historical_follow_on(incident: dict) -> list:
    r = load_rates()
    if not r:
        return []
    scopes = [("any", "another incident")]
    mids = incident["hardware"]["midplanes"]
    if mids and len(mids) <= LOCAL_MIDPLANES:
        scopes.append(("same_midplane", "another incident on the same midplane"))
    out = []
    for key, words in scopes:
        x = r[key]
        out.append({"text": f"Historical rate, not a prediction of cause: {words} within 6 h followed {x['rate']:.0%} of TRAIN "
                            f"incidents (usual rate for any 6 h: {x['base_rate']:.0%}) [REAL]", "source": "bgl",
                    "rate": x["rate"], "base_rate": x["base_rate"]})
    return out


if __name__ == "__main__":
    from src.serving.model_service import ModelService
    print(build(ModelService()))

"""Data functions of the ops console. No Streamlit here: the pages call these, and tests call them directly.

Everything is read at or before the replay clock `now`. Incident data comes from the precomputed demo replays in the
incident store (as of `now`), or from a live replay of a custom range, held in a separate temporary store.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import config  # noqa: E402
from src.incidents.explain import render_text  # noqa: E402
from src.incidents.store import IncidentStore  # noqa: E402
from src.replay.engine import ReplayEngine  # noqa: E402
from src.serving.model_service import ModelService  # noqa: E402
from src.sim.service_map import DEPENDENCIES  # noqa: E402

CONSOLE_OUT = config.OUT / "console"
CUSTOM_STORE = CONSOLE_OUT / "custom_replays.duckdb"
COLORS = {"ok": "#1fae78", "warn": "#f0a500", "crit": "#d64545", "predicted": "#8e5ad7", "none": "#b8bcc4"}
KEY_METRICS = ("cpu_pct", "mem_pct", "latency_p95_ms", "error_rate", "req_rate", "queue_depth", "db_conn_used_pct")
LABELS = {"cpu_pct": "CPU %", "mem_pct": "Memory %", "latency_p95_ms": "Latency p95 (ms)", "error_rate": "Error rate",
          "req_rate": "Requests/s", "queue_depth": "Queue depth", "db_conn_used_pct": "DB connections %"}
SHORT = {"cpu_pct": "CPU", "mem_pct": "Memory", "latency_p95_ms": "Latency", "error_rate": "Errors", "req_rate": "Requests",
         "queue_depth": "Queue", "db_conn_used_pct": "DB connections"}
DEFAULT_NOW = {"demo1": "2005-10-21 15:30", "demo2": "2005-10-17 02:30", "demo3": "2005-11-15 19:30", "demo3b": "2005-11-15 19:30",
               "demo4": "2005-11-23 20:30", "s4": "2005-10-18 13:40"}


class Resources:
    """ModelService, the demo store and the demo list, loaded once."""

    def __init__(self):
        self.ms = ModelService()
        self.store = IncidentStore(read_only=True)
        self.demos = demo_windows(self.store)
        self.services = self.ms.services
        self._custom = None

    def custom(self, start, end, sources=("bgl", "sim")):
        """A live replay of a custom range: stepped on demand, stored apart from the demo replays."""
        key = (str(pd.Timestamp(start)), str(pd.Timestamp(end)), tuple(sources))
        if not self._custom or self._custom["key"] != key:
            CONSOLE_OUT.mkdir(parents=True, exist_ok=True)
            if self._custom:
                self._custom["store"].close()
            if CUSTOM_STORE.exists():
                CUSTOM_STORE.unlink()
            store = IncidentStore(CUSTOM_STORE)
            engine = ReplayEngine(start, end, ms=self.ms, store=store, sources=sources, replay_id="custom")
            self._custom = {"key": key, "engine": engine, "store": store}
        return self._custom

    def advance_custom(self, now):
        c = self._custom
        while c["engine"].now < pd.Timestamp(now):
            c["engine"].step()


def demo_windows(store) -> list:
    path = config.OUT / "incidents" / "demo_windows.json"
    demos = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    have = {r[0]: r for r in store.con.execute("SELECT replay_id, start, \"end\" FROM replays").fetchall()}
    listed = {d["replay_id"] for d in demos}
    for rid, (_, start, end) in have.items():
        if rid not in listed:
            demos.append({"replay_id": rid, "title": f"Replay {rid} (SIMULATED CPU saturation)" if rid == "s4" else f"Replay {rid}",
                          "start": str(start), "end": str(end), "sources": ["bgl", "sim"]})
    return sorted(demos, key=lambda d: d["replay_id"])


def source_for(res: Resources, replay_id: str):
    """(store, replay_id) holding the incidents of a replay."""
    if replay_id == "custom" and res._custom:
        return res._custom["store"], "custom"
    return res.store, replay_id


def incidents_at(res: Resources, replay_id: str, now) -> list:
    store, rid = source_for(res, replay_id)
    return store.asof(rid, now)


def incident_state(inc: dict) -> str:
    """open / predicted / closed, as of the snapshot."""
    return inc.get("status") or "open"


# ------------------------------------------------------------------ page 1: service health
def service_tiles(res: Resources, replay_id: str, now) -> list:
    now = pd.Timestamp(now)
    health = res.ms.health_snapshot(now)
    incs = incidents_at(res, replay_id, now)
    tiles = []
    for s in res.services:
        h = health.get(s)
        mine = [i for i in incs if s in (i.get("services") or [])]
        tile = {"service": s, "status": h["status"] if h else "none", "values": {k: h[k] for k in KEY_METRICS if h and k in h} if h else {},
                "forecast": [f"{SHORT[b['metric']]} limit in ~{b['eta_minutes']:.0f} min" for b in (h or {}).get("forecast", [])],
                "forecast_raw": (h or {}).get("forecast", []),
                "n_open": sum(i["status"] == "open" for i in mine), "n_predicted": sum(i["status"] == "predicted" for i in mine),
                "source": "SIMULATED", "spark": []}
        if h:
            metric = (tile["forecast_raw"][0]["metric"] if tile["forecast_raw"] else
                      max((m for m in tile["values"] if m in ("cpu_pct", "mem_pct")), key=lambda m: tile["values"][m] / config.threshold_for(s, m), default="cpu_pct"))
            ser = res.ms._series(s, metric, now - pd.Timedelta(minutes=45), now)
            tile["spark_metric"], tile["spark"] = metric, ser["v"].round(3).tolist()
        tiles.append(tile)
    return tiles


def dependency_layout() -> dict:
    """Layered positions for the 7 services: callers above the services they call."""
    depth = {s: 0 for s in {a for a, _ in DEPENDENCIES} | {b for _, b in DEPENDENCIES}}
    for _ in range(len(depth)):
        for a, b in DEPENDENCIES:
            depth[b] = max(depth[b], depth[a] + 1)
    layers = {}
    for s, d in sorted(depth.items(), key=lambda kv: (kv[1], kv[0])):
        layers.setdefault(d, []).append(s)
    pos = {}
    for d, names in layers.items():
        for i, s in enumerate(names):
            pos[s] = ((i + 1) / (len(names) + 1), -d)
    return {"pos": pos, "edges": list(DEPENDENCIES)}


def hardware_view(res: Resources, replay_id: str, now, level: str = "rack", window_min: int = 60) -> dict:
    anomalies = []
    for i in incidents_at(res, replay_id, now):
        if i.get("data_label") in ("REAL", "MIXED") and i["status"] != "closed":
            anomalies.append({"source": "bgl", "severity": i["severity"], "benign": False, "midplanes": (i.get("hardware") or {}).get("midplanes", [])})
    return res.ms.infra_health(now, level, window_min, anomalies)


# ------------------------------------------------------------------ page 2: service detail
def service_detail(res: Resources, replay_id: str, service: str, now, hours: float = 3.0) -> dict:
    now = pd.Timestamp(now)
    start = now - pd.Timedelta(hours=hours)
    d = res.ms.service_detail(service, start, now, incidents_at(res, replay_id, now))
    d["intervals"] = [{"start": a["start"], "end": a["end"], "metric": a["metric"], "breached": a["breached"], "severity": a["severity"]}
                      for a in res.ms.metric_anomalies(start, now, [service])]
    d["now"] = str(now)
    return d


def forecast_cone(d: dict, metric: str):
    """Points of the forecast from `now`: a centre line and the 80% interval, up to the threshold; None if not trending."""
    for f in d["forecasts"]:
        if f["metric"] == metric and f.get("eta_minutes") is not None:
            now, thr, cur = pd.Timestamp(f["now"]), f["threshold"], f["current"]
            lo, hi = f.get("eta_interval_80") or [f["eta_minutes"], f["eta_minutes"]]
            hi = hi if hi is not None else f["eta_minutes"] * 1.5
            at = lambda m: now + pd.Timedelta(minutes=float(m))
            return {"now": now, "current": cur, "threshold": thr, "eta": at(f["eta_minutes"]), "lo": at(lo), "hi": at(hi), "eta_minutes": f["eta_minutes"]}
    return None


# ------------------------------------------------------------------ page 3: conditions
def run_conditions(res: Resources, conditions: list, logic: str, mode: str, now, start=None, end=None, window_min: int = 15,
                   group_by: str = "service", agg: str = "max") -> dict:
    now = pd.Timestamp(now)
    if mode == "now":
        return res.ms.query_conditions(conditions, logic, at=now, window_min=window_min, group_by=group_by, agg=agg)
    return res.ms.query_conditions(conditions, logic, at=now, start=start, end=min(pd.Timestamp(end), now), group_by=group_by, agg=agg)


def conditions_table(r: dict) -> pd.DataFrame:
    rows = []
    for m in r["matches"]:
        cur = m.get("current") or {}
        rows.append({"entity": m["entity"], "service": m["service"], "status": m["status"], "matched": "; ".join(m["matched"]),
                     "current": ", ".join(f"{k} {v:g}" for k, v in cur.items() if v is not None) or None,
                     "peak": ", ".join(f"{k} {v:g}" for k, v in (m.get("peak") or {}).items() if v is not None),
                     "baseline": ", ".join(f"{k} {v:g}" for k, v in (m.get("baseline") or {}).items()),
                     "minutes matching": m["minutes_matching"], "first breach": m.get("first_breach"), "last breach": m.get("last_breach")})
    return pd.DataFrame(rows)


def episodes_frame(r: dict) -> pd.DataFrame:
    rows = [{"entity": m["entity"], "start": e["start"], "end": e["end"], "minutes": e["minutes"]} for m in r["matches"] for e in m.get("episodes", [])]
    return pd.DataFrame(rows, columns=["entity", "start", "end", "minutes"])


# ------------------------------------------------------------------ page 4: incidents
def incident_feed(res: Resources, replay_id: str, now, status="any", severity="any", service="any", source="any") -> pd.DataFrame:
    rows = []
    for i in incidents_at(res, replay_id, now):
        label = i.get("data_label") or "SIMULATED"
        if status != "any" and i["status"] != status or severity != "any" and i["severity"] != severity:
            continue
        if service != "any" and service not in (i.get("services") or []) or source != "any" and label != source:
            continue
        fw = ((i.get("explanation") or {}).get("what_next") or {}).get("first_warning")
        rows.append({"id": i["incident_id"], "status": i["status"], "severity": i["severity"], "source": label, "title": i["title"],
                     "risk": i.get("risk"), "opened": str(i["opened_at"])[11:16],
                     "first warning lead (min)": None if not fw else fw.get("lead_min") if fw.get("actual_breach_at") else fw.get("eta_min")})
    return pd.DataFrame(rows, columns=["id", "status", "severity", "source", "title", "risk", "opened", "first warning lead (min)"])


def incident_detail(res: Resources, replay_id: str, incident_id: str, now) -> dict:
    store, rid = source_for(res, replay_id)
    rows = store.asof(rid, now, incident_id)
    if not rows:
        return {}
    inc = rows[0]
    e = inc.get("explanation") or {}
    return {"incident": inc, "explanation": e, "text": render_text(e) if e else "", "timeline": inc.get("timeline", [])}


# ------------------------------------------------------------------ page 6: evaluation (numbers straight from saved files)
def evaluation_numbers() -> dict:
    def j(p):
        p = Path(p)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    out = {}
    ev = pd.read_csv(config.OUT / "anomalies" / "eval_bgl.csv").set_index("method") if (config.OUT / "anomalies" / "eval_bgl.csv").exists() else None
    out["bgl"] = ev
    a, b = j(config.OUT / "serving" / "eval_phase_a.json"), j(config.OUT / "incidents" / "eval_phase_b.json")
    out["phase_a"], out["phase_b"] = a, b
    out["agent"] = j(config.OUT / "agent" / "eval_agent.json")
    out["benchmark"] = j(config.OUT / "agent" / "llm_benchmark.json")
    return out

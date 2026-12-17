"""The agent's 8 tools over ModelService and the incident store. Compact JSON, never raises to the model.

All times default to the replay clock held in the context (`now`), so a tool can never see later data.
"""
import json
import re
from typing import Literal

import pandas as pd
from langchain_core.tools import StructuredTool

from src.incidents.explain import warning_line
from src.incidents.runbook import load_runbook

Metric = Literal["cpu_pct", "mem_pct", "latency_p95_ms", "error_rate", "req_rate", "queue_depth", "db_conn_used_pct"]
Op = Literal[">", "<", ">=", "<=", "x_baseline>", "z>"]
MAX_INCIDENT_CHARS = 1500


class Context:
    def __init__(self, ms, store, replay_id: str, now):
        self.ms, self.store, self.replay_id, self.now = ms, store, replay_id, pd.Timestamp(now)

    def incidents(self):
        return self.store.asof(self.replay_id, self.now)

    def incident(self, incident_id):
        rows = self.store.asof(self.replay_id, self.now, incident_id.upper())
        return rows[0] if rows else None


def _t(ts):
    return None if ts is None else str(ts)[11:16]


def _ok(source, **data):
    return json.dumps({"ok": True, "source": source, **data}, default=str, separators=(",", ":"))


def _err(message):
    return json.dumps({"ok": False, "error": message, "source": "none"}, separators=(",", ":"))


def compact_incident(inc: dict) -> dict:
    """The explanation object cut down to what a small model can read (at most about 1,500 characters)."""
    e = inc.get("explanation")
    head = {"id": inc["incident_id"], "status": inc["status"], "severity": inc["severity"], "data": inc.get("data_label"),
            "title": inc["title"], "opened": _t(inc["opened_at"]), "root_cause": inc["root_cause"],
            "confidence": inc["root_confidence"]}
    if not e:
        return head
    w, nxt, todo = e["where"], e["what_next"], e["what_to_do"]
    first = todo["actions"][0]
    head.update({
        "services": w["services"], "hosts": w["n_hosts"], "card_type": "/".join(w["card_types"]), "midplanes": w["midplanes"][:4],
        "reason": e["why"]["root_reasoning"][:150], "risk": e["why"]["risk"],
        "abnormal": [f"{h['signal'][:45]}={h['observed']:g} (usual {h['baseline']:g})" for h in e["how_abnormal"][:3]],
        "evidence": [f"{x['ts'][11:19]} {x['host']} {x['level']} {x['message'][:80]}" for x in e["why"]["evidence_lines"][:3]],
        "first_warning": warning_line(nxt["first_warning"]) if nxt.get("first_warning") else None,
        "next": [f"{f['service']} {f['metric']} hits {f['threshold']:g} in {f['eta_minutes']:.0f} min" for f in nxt["forecasts"][:2]]
                + [x["text"][:140] for x in nxt["follow_on"][:1]],
        "do": [a["step"] for a in todo["actions"]], "recovery_min": first["expected_recovery_min"],
        "action_confidence": first["confidence"], "verify": todo["verify_after"][:100]})
    head = {k: v for k, v in head.items() if v not in (None, [], "", 0) or k in ("risk",)}
    for key in ("verify", "next", "midplanes", "reason", "abnormal", "evidence"):
        if len(json.dumps(head, default=str)) <= MAX_INCIDENT_CHARS:
            break
        if isinstance(head.get(key), list) and len(head[key]) > 1:
            head[key] = head[key][:1]
        else:
            head.pop(key, None)
    return head


def search_runbook_text(query: str, top: int = 2) -> list:
    words = {w for w in re.findall(r"[a-z]{3,}", query.lower())} - {"the", "and", "what", "should", "about", "for", "how", "with",
                                                                      "simulated", "errors", "error"}
    scored = []
    for e in load_runbook():
        text = " ".join([e["id"], e["diagnosis"], json.dumps(e["match"])] + [a["step"] for a in e["actions"]]).lower().replace("_", " ")
        score = sum(2 if w in e["id"] else 1 for w in words if w in text)
        if score:
            scored.append((score, e["id"], e))
    return [e for _, _, e in sorted(scored, key=lambda x: (-x[0], x[1]))[:top]]


def build_tools(ctx: Context) -> list:
    def list_incidents(status: Literal["open", "predicted", "closed", "any"] = "any",
                       severity: Literal["High", "Medium", "Low", "any"] = "any") -> str:
        rows = [i for i in ctx.incidents() if status in ("any", i["status"]) and severity in ("any", i["severity"])]
        return _ok("incident store", now=str(ctx.now), count=len(rows), incidents=[
            {"id": i["incident_id"], "status": i["status"], "severity": i["severity"], "data": i.get("data_label"),
             "title": i["title"], "opened": _t(i["opened_at"]), "root_cause": i["root_cause"]} for i in rows[-6:]])

    def get_incident(incident_id: str) -> str:
        inc = ctx.incident(incident_id)
        return _ok(inc.get("data_label"), incident=compact_incident(inc)) if inc else _err(f"no incident {incident_id} at this time")

    def incident_timeline(incident_id: str) -> str:
        inc = ctx.incident(incident_id)
        if not inc:
            return _err(f"no incident {incident_id} at this time")
        return _ok(inc.get("data_label"), id=inc["incident_id"], events=[
            f"{_t(x['at'])} [{'REAL' if x['source'] == 'bgl' else 'SIMULATED'}] {x['summary'][:100]}" for x in inc["timeline"][:8]])

    def _clock_time(text):
        text = str(text).strip()
        return pd.Timestamp(f"{ctx.now:%Y-%m-%d} {text}") if len(text) <= 5 else pd.Timestamp(text)

    def query_metrics(metric: Metric, op: Op, value: float, window_min: int = 15, group_by: Literal["service", "host"] = "service",
                      start: str | None = None, end: str | None = None) -> str:
        cond = [{"metric": metric, "op": op, "value": value}]
        if start and end:                                      # a range always ends at the replay clock at the latest
            if _clock_time(start) >= ctx.now:
                return _err(f"the range starts at {_clock_time(start):%H:%M}, which is not before the current time {ctx.now:%H:%M}")
            r =ctx.ms.query_conditions(cond, "AND", at=ctx.now, start=_clock_time(start), end=_clock_time(end), group_by=group_by)
            return _ok("SIMULATED", mode="range", what=r["conditions"][0], start=_t(r["start"]), end=_t(r["end"]), at=str(ctx.now),
                       n_checked=r["n_entities"], matches=[
                           {"entity": m["entity"], "peak": list(m["peak"].values())[0], "minutes": m["minutes_matching"],
                            "first": _t(m["first_breach"]), "last": _t(m["last_breach"])} for m in r["matches"][:8]])
        r = ctx.ms.query_conditions(cond, "AND", at=ctx.now, window_min=window_min, group_by=group_by)
        return _ok("SIMULATED", mode="point", what=r["conditions"][0], metric=r["conditions"][0].split()[0], op=op, value=float(value),
                   window_min=r["window_min"], at=str(ctx.now), n_checked=r["n_entities"],
                   matches=[{group_by: m["entity"], "value": list(m["current"].values())[0]} for m in r["matches"][:8]])

    def forecast_metric(service: str, metric: Metric, threshold: float | None = None) -> str:
        f = ctx.ms.forecast(service.lower(), metric, ctx.now, threshold)
        eta = f.get("eta_minutes")
        return _ok("SIMULATED", service=f["service"], metric=f["metric"], threshold=f["threshold"], current=f.get("current"),
                   eta_minutes=None if eta is None else round(eta),
                   reaches_at=None if eta is None else _t(ctx.now + pd.Timedelta(minutes=round(eta))),
                   note=None if eta is not None else "not trending toward the threshold")

    def search_logs(service_or_host: str | None = None, level: Literal["ERROR", "WARNING", "FATAL", "any"] = "any",
                    minutes: int = 30, limit: int = 5) -> str:
        kw = {}
        if service_or_host:
            x = service_or_host.strip()
            if x.lower() in ctx.ms.services:
                kw["service"] = x.lower()
            elif x.upper() in ("KERNEL", "APP", "DISCOVERY", "MMCS", "HARDWARE", "MONITOR", "LINKCARD"):
                kw["service"] = x.upper()
            else:
                kw["host"] = x.upper() if x.upper().startswith("R") else x.lower()
        rows = ctx.ms.query_logs(ctx.now - pd.Timedelta(minutes=max(1, min(int(minutes), 1440))), ctx.now,
                                 level=None if level == "any" else level, limit=max(1, min(int(limit), 8)), newest=True, **kw)
        return _ok("/".join(sorted({"REAL" if r["source"] == "bgl" else "SIMULATED" for r in rows})) or "none", count=len(rows),
                   lines=[f"{r['ts'][11:19]} [{'REAL' if r['source'] == 'bgl' else 'SIMULATED'}] {r['host']} {r['level']} "
                          f"{r['message'][:90]}" for r in rows])

    def search_runbook(query: str) -> str:
        hits = search_runbook_text(query)
        if not hits:
            return _err("no runbook entry matches")
        return _ok("runbook (heuristic estimates)", entries=[
            {"id": e["id"], "diagnosis": e["diagnosis"], "actions": [a["step"] for a in e["actions"]],
             "confidence": e["base_confidence"], "recovery_min": e["expected_recovery_min"], "verify": e["verify_after"]} for e in hits])

    def service_health() -> str:
        h = ctx.ms.health_snapshot(ctx.now)
        out = {}
        for s, v in h.items():
            out[s] = {"status": v["status"], "cpu": round(v.get("cpu_pct", 0), 1), "mem": round(v.get("mem_pct", 0), 1),
                      "err_pct": round(100 * v.get("error_rate", 0), 1), "latency_ms": round(v.get("latency_p95_ms", 0))}
            if v["forecast"]:
                out[s]["forecast"] = [f"{b['metric']} limit in {b['eta_minutes']:.0f} min" for b in v["forecast"]]
        return _ok("SIMULATED", at=str(ctx.now), services=out)

    descriptions = {
        list_incidents: "List current incidents. Use for 'what is happening' or 'what failed'.",
        get_incident: "Explain one incident: cause, evidence, hardware, confidence, what to do.",
        incident_timeline: "Events of one incident in time order.",
        query_metrics: "Which services have a metric above/below a value now, or in a time range (start, end as HH:MM). op x_baseline> = multiple of its usual level, z> = standard deviations above it.",
        forecast_metric: "When a service metric will reach a threshold.",
        search_logs: "Recent log lines of a service or host.",
        search_runbook: "What to do about a kind of problem.",
        service_health: "Current CPU, memory, errors and latency of every service.",
    }

    def safe(fn):
        def wrapped(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except Exception as e:                   # the model gets an error object, never a traceback
                return _err(str(e)[:200])
        wrapped.__name__, wrapped.__signature__ = fn.__name__, __import__("inspect").signature(fn)
        wrapped.__annotations__ = fn.__annotations__
        return wrapped

    return [StructuredTool.from_function(safe(fn), name=fn.__name__, description=d, handle_validation_error=lambda e: _err("bad arguments"))
            for fn, d in descriptions.items()]

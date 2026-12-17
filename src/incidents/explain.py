"""The explanation object of an incident, and its plain-text rendering. Deterministic; no model writes anything."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.incidents.follow_on import historical_follow_on  # noqa: E402
from src.incidents.runbook import match_runbook  # noqa: E402
from src.sim.service_map import DEPENDENCIES  # noqa: E402

FIELDS = ("what", "where", "when", "how_abnormal", "why", "what_next", "what_to_do", "data_sources")
WHY_FIELDS = ("evidence_lines", "correlated_anomalies", "risk", "top_features", "root_cause", "root_confidence", "root_reasoning")


def _evidence(inc, ms, now, limit=5):
    """Real lines from the event data: the lead BGL message first, then non-INFO simulated lines of affected services."""
    real = sorted((a for a in inc["anomalies"].values() if not a["benign"]), key=lambda a: (a["start"], a["anomaly_id"]))
    lines, seen = [], set()

    def take(rows, n):
        for r in rows:
            key = (r["source"], r["line_id"])
            if key not in seen and n > 0:
                seen.add(key)
                lines.append(r)
                n -= 1

    bgl = [a for a in real if a["source"] == "bgl" and a["template"] == inc["lead_template"]]
    if bgl:
        a = bgl[0]
        rows = ms.query_logs(a["start"], min(pd.Timestamp(a["end"]), now), template_id=a["template_id"], limit=200)
        if a["scope"] != "ALL":
            rows = [r for r in rows if r["host"] and r["host"].startswith(a["scope"])]
        take(rows, 3)
    for s in inc["services"]:
        mine = [a for a in real if a["service"] == s]
        if not mine:
            continue
        start = min(pd.Timestamp(a["onset"]) for a in mine)
        rows = ms.query_logs(start, now, service=s, level="ERROR", limit=2) + ms.query_logs(start, now, service=s, level="WARNING", limit=2)
        take(rows, 2)
    return lines[:limit + 2]


def _warning(inc, real, now):
    """The first forecast made for this incident, and how it turned out once the breach has been seen."""
    warnings = inc.get("warnings") or {}
    if not warnings:
        return None
    root = (inc.get("root_service"), inc.get("root_metric"))
    key = root if root in warnings else min(warnings, key=lambda k: (warnings[k]["first"]["made_at"], k))
    w = {**warnings[key]["first"], "source": "sim", "actual_breach_at": None, "lead_min": None, "eta_error_min": None,
         "errors_began_at": None, "failure_time": None}
    metric = [a for a in real if a["kind"] == "metric"]
    breaches = [a["first_breach"] for a in metric if (a["service"], a["metric"]) == key and a.get("first_breach")]
    if breaches:
        actual = pd.Timestamp(min(breaches))
        if actual <= now:
            w.update(actual_breach_at=str(actual), lead_min=round((actual - pd.Timestamp(w["made_at"])).total_seconds() / 60, 1),
                     eta_error_min=round((pd.Timestamp(w["predicted_breach_at"]) - actual).total_seconds() / 60, 1))
    errors = [a["first_breach"] for a in metric if a["metric"] == "error_rate" and a.get("first_breach")]
    if errors:
        w["errors_began_at"] = w["failure_time"] = min(errors)      # failure = the first minute errors passed their limit
    return w


def build_explanation(inc: dict, ms, now) -> dict:
    now = pd.Timestamp(now)
    real = sorted((a for a in inc["anomalies"].values() if not a["benign"]), key=lambda a: (a["onset"], a["anomaly_id"]))
    metric = [a for a in real if a["kind"] == "metric"]
    logs = sorted((a for a in real if a["kind"] == "log"), key=lambda a: -a.get("surprise", 0))
    how = [{"signal": f"{a['service']}.{a['metric']}", "observed": a["peak"], "baseline": a["baseline"], "z": a["z"],
            "source": "sim"} for a in sorted(metric, key=lambda a: -a["z"])[:5]]
    how += [{"signal": f"log: {a['template'][:70]}", "observed": a["count"], "baseline": a["usual"], "z": a["surprise"],
             "source": a["source"]} for a in logs[:4]]
    scored = max((a for a in real if a.get("risk") is not None), key=lambda a: a["risk"], default=None)
    best = match_runbook(inc)[0]
    warnings = inc.get("warnings") or {}
    latest = [{**{k: v["latest"].get(k) for k in ("service", "metric", "eta_minutes", "eta_interval_80", "threshold", "method",
                                                   "made_at", "current")}, "source": "sim"} for v in warnings.values()]
    follow = []
    root = inc.get("root_service")
    if root:
        at_risk = [a for a, b in DEPENDENCIES if b == root and a not in inc["services"]]
        if at_risk:
            follow.append({"text": f"Callers of {root} not yet affected (dependency map): {', '.join(at_risk)}", "source": "sim"})
    if any(a["source"] == "bgl" for a in real):
        follow += historical_follow_on(inc)
    if not real:
        f = inc["predicted"]
        how = [{"signal": f"{f['service']}.{f['metric']}", "observed": f["current"], "baseline": f["threshold"], "z": 0.0, "source": "sim"}]
    sources = {a["source"] for a in real} or {"sim"}
    label = inc.get("data_label", "SIMULATED")
    return {
        "what": f"[{label}] {inc['title']}",
        "where": {"services": inc["services"], "n_hosts": inc["hardware"]["n_hosts"], "midplanes": inc["hardware"]["midplanes"][:12],
                  "n_midplanes": len(inc["hardware"]["midplanes"]), "card_types": inc["hardware"]["card_types"]},
        "when": {"first_onset": min((a["onset"] for a in real), default=str(inc["opened_at"])), "opened_at": str(inc["opened_at"]),
                 "last_activity": str(inc["last_activity"]), "status": inc["status"], "as_of": str(now)},
        "how_abnormal": how,
        "why": {"evidence_lines": _evidence(inc, ms, now),
                "correlated_anomalies": [{"id": a["anomaly_id"], "summary": a["summary"], "at": a["onset"], "source": a["source"]}
                                         for a in real[:8]],
                "risk": inc["risk"], "top_features": (scored or {}).get("risk_features", []), "root_cause": inc["root_cause"],
                "root_confidence": inc["root_confidence"], "root_reasoning": inc["root_reasoning"]},
        "what_next": {"first_warning": _warning(inc, real, now), "forecasts": latest, "follow_on": follow},
        "what_to_do": {"actions": [{"step": a["step"], "rationale": a["rationale"], "confidence": best["confidence"],
                                    "expected_recovery_min": best["expected_recovery_min"], "runbook_id": best["id"]}
                                   for a in best["actions"]], "verify_after": best["verify_after"]},
        "data_sources": {**({"bgl": "REAL BGL log events"} if "bgl" in sources else {}),
                         **({"sim": "SIMULATED service metrics and logs"} if "sim" in sources else {})},
    }


TAG = {"bgl": "REAL", "sim": "SIMULATED"}


def warning_line(w: dict) -> str:
    line = (f"{w['made_at'][11:16]}: predicted {w['service']} {w['metric']} {w['threshold']:g} at {w['predicted_breach_at'][11:16]} "
            f"({w['eta_min']:.0f} min ahead)")
    if w.get("actual_breach_at"):
        line += f"; breached {w['actual_breach_at'][11:16]}"
    if w.get("errors_began_at"):
        line += f"; errors began {w['errors_began_at'][11:16]}"
    return line + " [SIMULATED]"


def render_text(e: dict) -> str:
    w, when, why, nxt = e["where"], e["when"], e["why"], e["what_next"]
    where = ", ".join(w["services"]) if w["services"] else ""
    if w["n_hosts"]:
        where += ("; " if where else "") + f"{w['n_hosts']:,} BGL hosts in {w['n_midplanes']} midplane(s), card type {'/'.join(w['card_types']) or '?'}"
    L = []
    if nxt.get("first_warning"):
        L.append("FIRST WARNING " + warning_line(nxt["first_warning"]))
    L += [f"WHAT: {e['what']}", f"WHERE: {where or '-'}",
          f"WHEN: first sign {when['first_onset']}, incident opened {when['opened_at']}, {when['status']} as of {when['as_of']}",
          "HOW ABNORMAL:"]
    L += [f"  - [{TAG[h['source']]}] {h['signal']}: {h['observed']:,g} against {'a limit of' if not why['correlated_anomalies'] else 'a usual'} "
          f"{h['baseline']:,g}" + (f" (score {h['z']:.1f})" if h["z"] else "") for h in e["how_abnormal"][:5]]
    L.append(f"WHY: root cause {why['root_cause']} (confidence {why['root_confidence']:.2f}). {why['root_reasoning']}.")
    if why["risk"] is not None:
        top = ", ".join(f["name"][:50] for f in why["top_features"][:3])
        L.append(f"  Risk model: {why['risk']:.2f}" + (f"; driven by {top}" if top else ""))
    if why["evidence_lines"]:
        L.append("  Evidence:")
        L += [f"    [{TAG[x['source']]}] {x['ts'][:19]} {x['host'] or '-'} {x['level']} {x['message'][:100]}" for x in why["evidence_lines"][:5]]
    L.append("WHAT NEXT:")
    L += [f"  - [SIMULATED] {f['service']} {f['metric']} reaches {f['threshold']:g} in about {f['eta_minutes']:.0f} min "
          f"(forecast made {f['made_at'][11:16]})" for f in nxt["forecasts"]]
    L += [f"  - {x['text']}" for x in nxt["follow_on"]]
    if not nxt["forecasts"] and not nxt["follow_on"]:
        L.append("  - no forecast")
    todo = e["what_to_do"]
    first = todo["actions"][0]
    L.append(f"WHAT TO DO (heuristic estimate: confidence {first['confidence']:.2f}, recovery {first['expected_recovery_min']} min):")
    L += [f"  {i}. {a['step']} - {a['rationale']}" for i, a in enumerate(todo["actions"], 1)]
    L.append(f"  Confirm recovery: {todo['verify_after']}")
    L.append("DATA: " + "; ".join(e["data_sources"].values()))
    return "\n".join(L)

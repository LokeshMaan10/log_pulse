"""Match an incident to runbook entries. Deterministic; no model."""
import re
from functools import lru_cache
from pathlib import Path

import yaml

RUNBOOK = Path(__file__).resolve().parents[2] / "config" / "runbook.yaml"


@lru_cache(maxsize=1)
def load_runbook():
    return yaml.safe_load(RUNBOOK.read_text(encoding="utf-8"))


def match_score(entry: dict, incident: dict) -> float:
    m = entry["match"]
    best = 0.0
    if incident.get("type") in m.get("types", []):
        best = 1.0 if entry["id"] != "generic_error_spike" else 0.5
    lead = incident.get("lead_template") or ""
    for rx in m.get("templates", []):
        if re.search(rx, lead, re.I):
            best = max(best, 1.0)
        elif any(re.search(rx, t, re.I) for t in incident.get("templates", [])):
            best = max(best, 0.6)
    root = (incident.get("root_service"), incident.get("root_metric"))
    for want in m.get("metrics", []):
        service_ok = lambda s: want.get("service") in (None, s)
        if root[1] == want["metric"] and service_ok(root[0]):
            best = max(best, 0.9)
        elif any(met == want["metric"] and service_ok(s) for s, met in incident.get("metrics", [])):
            best = max(best, 0.4)
    return best


def match_runbook(incident: dict, top: int = 3) -> list:
    """Ranked entries with match_score and confidence = base_confidence x match_score x evidence factor."""
    risk = incident.get("risk")
    strength = risk if risk is not None else (1.0 if incident.get("breached") else 0.4)
    factor = min(1.0, 0.7 + 0.15 * (len(incident.get("detectors", [])) >= 2) + 0.15 * strength)
    out = []
    for e in load_runbook():
        s = match_score(e, incident)
        if s > 0:
            out.append({**e, "match_score": s, "confidence": round(e["base_confidence"] * s * factor, 3),
                        "evidence_factor": round(factor, 3)})
    if not out:
        e = next(e for e in load_runbook() if e["id"] == "generic_error_spike")
        out = [{**e, "match_score": 0.3, "confidence": round(e["base_confidence"] * 0.3 * factor, 3),
                "evidence_factor": round(factor, 3)}]
    return sorted(out, key=lambda e: (-e["match_score"], -e["confidence"], e["id"]))[:top]

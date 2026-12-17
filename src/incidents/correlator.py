"""Group anomalies into incidents by time, hardware location and the service dependency map; rank the root cause.

Deterministic. The service map (and so every sim relationship) is SIMULATED.
"""
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.sim.service_map import DEPENDENCIES, upstream_depth  # noqa: E402

WINDOW = pd.Timedelta(minutes=30)
LOCAL_MIDPLANES = 8          # wider BGL anomalies cover every rack; they merge by template, not by location
SEV = {"Low": 0, "Medium": 1, "High": 2}
RESOURCE = {"mem_pct": "memory_leak", "db_conn_used_pct": "db_pool_exhaustion", "queue_depth": "queue_backlog",
            "cpu_pct": "cpu_saturation"}
OTHER_TYPES = {"latency_p95_ms": "latency_cascade", "error_rate": "error_spike"}
PHRASE = {"memory_leak": "memory leak", "db_pool_exhaustion": "connection pool exhaustion", "queue_backlog": "queue backlog",
          "cpu_saturation": "CPU saturation", "latency_cascade": "latency rise", "error_spike": "error spike"}
BGL_PHRASES = [("Lustre mount FAILED", "Lustre mount failure"), ("kernel terminated", "Kernel terminated"),
               ("data TLB error", "Data TLB errors"), ("data storage interrupt", "Data storage interrupts"),
               ("tree network", "Tree network errors"), ("Error loading", "Job launch failures"),
               ("CioStream", "I/O daemon socket errors"), ("idoproxydb", "Management service assertions"),
               ("rts panic", "Run-time system panic")]


def callers_of(service):
    """Every service that depends on this one, directly or through others."""
    out, stack = set(), [service]
    while stack:
        s = stack.pop()
        for a, b in DEPENDENCIES:
            if b == s and a not in out:
                out.add(a)
                stack.append(a)
    return out


def normalise(record: dict, service_midplanes: dict, onset: str | None = None) -> dict:
    """One shape for log records and metric records."""
    if "metric" in record:
        s = record["service"]
        return {"anomaly_id": record["id"], "kind": "metric", "source": "sim", "scope": s, "service": s,
                "metric": record["metric"], "start": record["start"], "end": record["end"], "onset": onset or record["start"],
                "severity": record["severity"], "risk": None, "benign": record["benign_load"], "breached": record["breached"],
                "peak": record["peak"], "baseline": record["baseline"], "z": record["z"], "hosts": record["hosts"],
                "first_breach": record.get("first_breach"), "threshold": record.get("threshold"),
                "midplanes": service_midplanes.get(s, []), "detectors": ["metric_z"],
                "summary": f"SIMULATED {s} {record['metric']} peak {record['peak']:g} vs usual {record['baseline']:g}"}
    aff = record["affected"]
    lead = record["top_templates"][0] if record["top_templates"] else None
    sim = record["source"] == "sim"
    template = lead["template"] if lead else record["sample_lines"][0]
    tid = lead["template_id"] if lead else template
    return {"anomaly_id": f"{record['scope']}|{tid}|{record['window_start']}", "kind": "log", "source": record["source"],
            "scope": record["scope"], "service": record["scope"] if sim else None, "metric": None,
            "start": record["window_start"], "end": record["window_end"], "onset": record["window_start"],
            "severity": record["severity"], "risk": record.get("risk"), "benign": record["type"] == "benign_burst",
            "type": record["type"], "template_id": tid, "template": template,
            "count": lead["count"] if lead else record["observed"]["count"],
            "usual": lead["baseline"] if lead else record["baseline"]["count"],
            "surprise": lead["surprise"] if lead else record["scores"]["sim_template_z"],
            "n_hosts": aff.get("n_hosts", 0), "midplanes": service_midplanes.get(record["scope"], []) if sim else aff.get("midplanes", []),
            "racks": [] if sim else aff.get("racks", []), "card_types": aff.get("card_types", []),
            "top_hosts": aff.get("top_hosts", []), "detectors": record["detectors"],
            "co_templates": [t["template"] for t in record["top_templates"][1:3]
                             if lead and t["count"] >= max(0.9 * lead["count"], 100)] if not sim else [],
            "risk_features": record.get("risk_features", []), "breached": False,
            "summary": ("SIMULATED " if sim else "") + record["explanation"].replace("SIMULATED ", "")}


class Correlator:
    def __init__(self, hosts_lookup=None):
        self.hosts_lookup = hosts_lookup      # (template_id, start, end) -> distinct hosts and hardware over a span
        self.incidents = {}
        self.owner = {}            # anomaly_id -> incident_id
        self.counter = 0

    # ------------------------------------------------------------------ matching
    def _match(self, inc, a):
        """Score > 0 if the anomaly belongs to the incident."""
        best = 0
        predicted = inc.get("predicted")
        if predicted and not inc["anomalies"] and a["source"] == "sim" and not a["benign"]:
            s = predicted["service"]
            best = 3 if a["service"] == s else 2 if (a["service"], s) in DEPENDENCIES else 1 if (s, a["service"]) in DEPENDENCIES else 0
        for b in inc["anomalies"].values():
            if b["benign"]:
                continue
            if a["source"] == "sim" and b["source"] == "sim":
                if a["service"] == b["service"]:
                    best = max(best, 3)
                elif (a["service"], b["service"]) in DEPENDENCIES:       # a calls b: a symptom of b
                    best = max(best, 2)
                elif (b["service"], a["service"]) in DEPENDENCIES:
                    best = max(best, 1)
            elif a["source"] == "bgl" and b["source"] == "bgl":
                if a["template_id"] == b["template_id"]:
                    best = max(best, 3)
                elif len(a["midplanes"]) <= LOCAL_MIDPLANES and len(b["midplanes"]) <= LOCAL_MIDPLANES and (
                        set(a["midplanes"]) & set(b["midplanes"]) or set(a["racks"]) & set(b["racks"])):
                    best = max(best, 2)
            else:
                bgl, sim = (a, b) if a["source"] == "bgl" else (b, a)
                if len(bgl["midplanes"]) <= LOCAL_MIDPLANES and set(bgl["midplanes"]) & set(sim["midplanes"]):
                    best = max(best, 1)
        return best

    def update(self, now, anomalies: list, forecasts: list = ()):
        """Fold new or extended anomalies into incidents. Returns (opened, updated, closed) incident ids."""
        now = pd.Timestamp(now)
        opened, updated, closed = set(), set(), set()
        for a in sorted(anomalies, key=lambda x: (x["start"], x["anomaly_id"])):
            iid = self.owner.get(a["anomaly_id"])
            if iid and self.incidents[iid]["status"] != "closed":
                inc = self.incidents[iid]
            else:
                cands = []
                for inc in self.incidents.values():
                    if inc["status"] != "closed" and pd.Timestamp(a["start"]) - inc["last_activity"] <= WINDOW:
                        s = self._match(inc, a)
                        if s:
                            cands.append((s, inc["last_activity"], inc["incident_id"]))
                if cands:
                    inc = self.incidents[max(cands)[2]]
                elif a["benign"]:
                    continue                                              # benign never opens an incident
                else:
                    self.counter += 1
                    inc = {"incident_id": f"I{self.counter:04d}", "opened_at": now, "last_activity": pd.Timestamp(a["end"]),
                           "closed_at": None, "status": "open", "anomalies": {}, "trace": [], "explanation": None}
                    self.incidents[inc["incident_id"]] = inc
                    opened.add(inc["incident_id"])
                    inc["trace"].append(f"{now}: opened by {a['summary']}")
            if a["anomaly_id"] not in inc["anomalies"] and inc["incident_id"] not in opened:
                inc["trace"].append(f"{now}: added {a['anomaly_id']}")
            inc["anomalies"][a["anomaly_id"]] = a
            if not a["benign"]:
                inc.setdefault("first_anomaly_at", now)
                if inc["status"] == "predicted":
                    inc["status"] = "open"
                    inc["trace"].append(f"{now}: predicted incident confirmed by {a['summary']}")
            self.owner[a["anomaly_id"]] = inc["incident_id"]
            if not a["benign"]:
                inc["last_activity"] = max(inc["last_activity"], pd.Timestamp(a["end"]))
            updated.add(inc["incident_id"])
        for iid in updated:                      # so the forecast check below sees each incident's services
            self._summarise(self.incidents[iid], now, forecasts)
        # a forecast under 60 minutes for a service with no live incident opens a "predicted" one
        for f in sorted(forecasts, key=lambda f: (f["eta_minutes"] if f["eta_minutes"] is not None else 1e9, f["service"])):
            eta = f["eta_minutes"]
            if eta is None or eta <= 0 or eta >= 60:
                continue
            live = [i for i in self.incidents.values() if i["status"] != "closed"
                    and (f["service"] in i.get("services", []) or (i.get("predicted") or {}).get("service") == f["service"])]
            if live:
                for i in live:
                    if i["status"] == "predicted":
                        i["predicted"] = f
                        i["last_activity"] = now
                        updated.add(i["incident_id"])
                continue
            self.counter += 1
            iid = f"I{self.counter:04d}"
            self.incidents[iid] = {"incident_id": iid, "opened_at": now, "last_activity": now, "closed_at": None,
                                   "status": "predicted", "predicted": f, "predicted_at": now, "anomalies": {},
                                   "trace": [f"{now}: forecast {f['service']} {f['metric']} reaches {f['threshold']:g} in {eta:.0f} min"],
                                   "explanation": None}
            opened.add(iid)
        for iid in updated | opened:
            self._summarise(self.incidents[iid], now, forecasts)
        for inc in self.incidents.values():
            if inc["status"] != "closed" and now - inc["last_activity"] >= WINDOW:
                inc.update(status="closed", closed_at=now, updated_at=now)
                inc["trace"].append(f"{now}: closed after 30 quiet minutes")
                closed.add(inc["incident_id"])
        return sorted(opened), sorted(updated - opened - closed), sorted(closed)

    # ------------------------------------------------------------------ summary and root cause
    def _predicted(self, inc, now):
        f = inc["predicted"]
        service, metric = f["service"], f["metric"]
        kind = RESOURCE.get(metric) or OTHER_TYPES.get(metric, "error_spike")
        inc.update(updated_at=now, services=[service], anomaly_ids=[], detectors=["forecast"], breached=False, risk=None,
                   templates=[], metrics=[(service, metric)], lead_template=None, root_service=service, root_metric=metric,
                   type=kind, root_cause=f"{service}: {PHRASE[kind]} (predicted)", root_confidence=0.4, root_components={},
                   root_reasoning="forecast only; no anomaly yet", data_label="SIMULATED",
                   severity="High" if f["eta_minutes"] < 15 else "Medium",
                   hardware={"n_hosts": 0, "midplanes": [], "racks": [], "card_types": [], "shared_hint": None},
                   title=f"Predicted: {service} {metric} to {f['threshold']:g} in ~{f['eta_minutes']:.0f} min")

    def _summarise(self, inc, now, forecasts):
        if not inc["anomalies"]:
            self._predicted(inc, now)
            return
        real = [a for a in inc["anomalies"].values() if not a["benign"]] or list(inc["anomalies"].values())
        sim = [a for a in real if a["source"] == "sim"]
        bgl = [a for a in real if a["source"] == "bgl"]
        services = sorted({a["service"] for a in sim})
        sources = {a["source"] for a in real}
        inc["data_label"] = "MIXED" if len(sources) > 1 else "REAL" if sources == {"bgl"} else "SIMULATED"
        inc["updated_at"] = now
        inc["services"] = services
        inc["anomaly_ids"] = sorted(inc["anomalies"])
        inc["detectors"] = sorted({d for a in real for d in a["detectors"]})
        inc["breached"] = any(a["breached"] for a in sim)
        risks = [a["risk"] for a in bgl if a["risk"] is not None]
        inc["risk"] = max(risks) if risks else None
        inc["templates"] = sorted({a["template"] for a in real if a["kind"] == "log"})
        inc["metrics"] = sorted({(a["service"], a["metric"]) for a in sim if a["kind"] == "metric"})

        midplanes = sorted({m for a in bgl for m in a["midplanes"]})
        lead = max(bgl, key=lambda a: (a["n_hosts"], a["count"]), default=None)
        n_hosts = lead["n_hosts"] if lead else 0
        card_types = sorted({c for a in bgl if lead and a["template_id"] == lead["template_id"] for c in a["card_types"]})
        if lead and self.hosts_lookup:
            same = [a for a in bgl if a["template_id"] == lead["template_id"]]
            union = self.hosts_lookup(lead["template_id"], min(a["start"] for a in same), min(max(pd.Timestamp(a["end"]) for a in same), now))
            n_hosts, card_types = union["n_hosts"], union["card_types"]
            midplanes = sorted(set(midplanes) | set(union["midplanes"]))
            co = []                 # another message that reached as many hosts over the incident is named too, not hidden
            for tid in dict.fromkeys(a["template_id"] for a in bgl if a["template_id"] != lead["template_id"]):
                other = [a for a in bgl if a["template_id"] == tid]
                u = self.hosts_lookup(tid, min(a["start"] for a in bgl), min(max(pd.Timestamp(a["end"]) for a in bgl), now))
                if u["n_hosts"] >= max(0.9 * n_hosts, 64):
                    co.append(other[0]["template"])
            lead = {**lead, "co_templates": list(dict.fromkeys(list(lead.get("co_templates") or []) + co))}
        inc["hardware"] = {"n_hosts": n_hosts, "midplanes": midplanes, "racks": sorted({r for a in bgl for r in a["racks"]}),
                           "card_types": card_types, "shared_hint": None}
        inc["lead_template"] = lead["template"] if lead else None
        severity = max((a["severity"] for a in real), key=SEV.get, default="Low")
        if any(a.get("type") == "multi_host_failure" for a in bgl) or any(
                f["service"] in services and f["eta_minutes"] is not None and f["eta_minutes"] < 15 for f in forecasts):
            severity = "High"
        inc["severity"] = severity

        # A widespread real BGL failure outranks simulated symptoms (errors, latency) with no simulated resource precursor.
        real_leads = lead is not None and n_hosts >= 64 and not any(a.get("metric") in RESOURCE for a in sim)
        if sim and not real_leads:
            self._root_sim(inc, sim)
        else:
            self._root_bgl(inc, lead, midplanes, n_hosts, card_types)
            if sim:
                inc["title"] += f" -> simulated {', '.join(services)} errors/latency"

    def _root_sim(self, inc, sim):
        services = inc["services"]
        onset = {s: min(pd.Timestamp(a["onset"]) for a in sim if a["service"] == s) for s in services}
        first = min(onset.values())
        resource = [a for a in sim if a["kind"] == "metric" and a["metric"] in RESOURCE]
        lead_resource = min(resource, key=lambda a: (a["onset"], a["service"]))["service"] if resource else None
        scores = {}
        for s in services:
            parts = {"earliest_onset": round(3 * max(0.0, 1 - (onset[s] - first) / WINDOW), 2),
                     "upstream_depth": round(upstream_depth(s) / 3, 2),
                     "dependents_affected": round(2 * len(callers_of(s) & set(services)) / max(1, len(services) - 1), 2),
                     "first_resource_precursor": 1.5 if s == lead_resource else 0.0}
            scores[s] = {**parts, "total": round(sum(parts.values()), 2)}
        ranked = sorted(services, key=lambda s: (-scores[s]["total"], s))
        root = ranked[0]
        top, second = scores[root]["total"], scores[ranked[1]]["total"] if len(ranked) > 1 else 0.0
        mine = [a for a in resource if a["service"] == root]
        if mine:
            metric = min(mine, key=lambda a: a["onset"])["metric"]
            kind = RESOURCE[metric]
        else:
            metrics = [a for a in sim if a["service"] == root and a["kind"] == "metric"]
            metric = min(metrics, key=lambda a: a["onset"])["metric"] if metrics else None
            kind = OTHER_TYPES.get(metric, "error_spike")
        inc.update(root_service=root, root_metric=metric, type=kind, root_cause=f"{root}: {PHRASE[kind]}",
                   root_confidence=round(min(0.95, 0.5 + (top - second) / (2 * top)), 2), root_components=scores,
                   root_reasoning=(f"{root} scored {top} (onset {onset[root]:%H:%M}, depth {upstream_depth(root)}, "
                                   f"{len(callers_of(root) & set(services))} affected dependents)"
                                   + (f"; next {ranked[1]} {second}" if len(ranked) > 1 else "; only service affected")))
        others = [s for s in ("gateway", "order", "auth", "worker", "payment", "queue", "db") if s in services and s != root
                  and any(a["service"] == s and a.get("metric") in ("error_rate", "latency_p95_ms") for a in sim)]
        inc["title"] = f"{root} {PHRASE[kind]}" + (f" -> {others[0]} errors/latency" if others else "")

    def _root_bgl(self, inc, lead, midplanes, n_hosts, card_types):
        phrase = next((p for k, p in BGL_PHRASES if k.lower() in lead["template"].lower()), None) or \
            " ".join(w for w in lead["template"].split() if not w.startswith("<"))[:45]
        for t in (lead.get("co_templates") or [])[:1]:          # two messages of the same size on the same hosts: name both
            other = next((p for k, p in BGL_PHRASES if k.lower() in t.lower()), None)
            if other and other != phrase:
                phrase = f"{phrase} and {other.lower()}"
        cards = {("I",): "I/O cards", ("C",): "compute cards"}.get(tuple(card_types), "hosts")
        shared = n_hosts >= 64 and (len(midplanes) >= 2 or len(card_types) == 1)
        if shared:
            hint = (f"{n_hosts:,} hosts with one message, all I/O cards -> shared file system / I/O path" if card_types == ["I"]
                    else f"{n_hosts:,} hosts with one message, all compute cards -> shared job, runtime or internal network"
                    if card_types == ["C"] else f"{n_hosts:,} hosts across {len(midplanes)} midplanes with one message")
            root, conf, why = "shared dependency suspected", 0.7, hint
            inc["hardware"]["shared_hint"] = hint
        elif n_hosts == 1:
            root, conf = lead["top_hosts"][0] if lead["top_hosts"] else lead["scope"], 0.6
            why = "all lines of the lead message come from one host"
        else:
            common = Counter(m for m in midplanes).most_common(1)
            root, conf = (midplanes[0] if len(midplanes) == 1 else common[0][0] if common else lead["scope"]), 0.4
            why = f"lead message seen on {n_hosts} hosts in {len(midplanes)} midplane(s)"
        inc.update(root_service=None, root_metric=None, root_cause=root, root_confidence=conf, root_reasoning=why,
                   root_components={},
                   type="error_spike",
                   title=f"{phrase} on {n_hosts:,} {cards if n_hosts != 1 else cards[:-1]}")

"""Incident store in DuckDB: what each replay detected, grouped, explained and recommended."""
import json
import sys
from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config  # noqa: E402

DB = config.PROCESSED / "incidents.duckdb"
SCHEMA = {
    "replays": "replay_id VARCHAR, start TIMESTAMP, \"end\" TIMESTAMP, tick_min INTEGER, created_at TIMESTAMP",
    "anomalies": "replay_id VARCHAR, anomaly_id VARCHAR, kind VARCHAR, source VARCHAR, scope VARCHAR, start TIMESTAMP, "
                 "\"end\" TIMESTAMP, severity VARCHAR, risk DOUBLE, payload_json VARCHAR",
    "incidents": "replay_id VARCHAR, incident_id VARCHAR, opened_at TIMESTAMP, updated_at TIMESTAMP, closed_at TIMESTAMP, "
                 "status VARCHAR, severity VARCHAR, risk DOUBLE, title VARCHAR, root_cause VARCHAR, root_confidence DOUBLE, "
                 "services VARCHAR[], hardware_json VARCHAR, anomaly_ids VARCHAR[], explanation_json VARCHAR, trace_json VARCHAR",
    "forecasts": "replay_id VARCHAR, \"at\" TIMESTAMP, service VARCHAR, metric VARCHAR, eta_min DOUBLE, eta_lo DOUBLE, "
                 "eta_hi DOUBLE, method VARCHAR",
    "history": "replay_id VARCHAR, incident_id VARCHAR, \"at\" TIMESTAMP, row_json VARCHAR",
    "actions": "replay_id VARCHAR, incident_id VARCHAR, action VARCHAR, confidence DOUBLE, expected_recovery_min DOUBLE, "
               "runbook_id VARCHAR",
}


def _py(t):
    return None if t is None else pd.Timestamp(t).to_pydatetime()


def _j(x):
    return json.dumps(x, default=str)


class IncidentStore:
    def __init__(self, path=DB, read_only=False):
        self.con = duckdb.connect(str(path), read_only=read_only)
        if not read_only:
            for name, cols in SCHEMA.items():
                self.con.execute(f"CREATE TABLE IF NOT EXISTS {name} ({cols})")

    def close(self):
        self.con.close()

    def start_replay(self, replay_id: str, start, end, tick_min: int):
        self.delete_replay(replay_id)
        self.con.execute("INSERT INTO replays VALUES (?, ?, ?, ?, ?)",
                         [replay_id, _py(start), _py(end), tick_min, datetime.now()])

    def delete_replay(self, replay_id: str):
        for name in SCHEMA:
            self.con.execute(f"DELETE FROM {name} WHERE replay_id = ?", [replay_id])

    def add_anomalies(self, replay_id: str, anomalies: list):
        """Insert or replace normalised anomalies (see correlator.normalise)."""
        for a in anomalies:
            self.con.execute("DELETE FROM anomalies WHERE replay_id = ? AND anomaly_id = ?", [replay_id, a["anomaly_id"]])
            self.con.execute("INSERT INTO anomalies VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                             [replay_id, a["anomaly_id"], a["kind"], a["source"], a["scope"], _py(a["start"]), _py(a["end"]),
                              a["severity"], a.get("risk"), _j(a)])

    def upsert_incident(self, replay_id: str, inc: dict, at=None):
        if at is not None:                          # what was known about the incident at that moment
            snap = {k: inc.get(k) for k in ("incident_id", "opened_at", "updated_at", "closed_at", "status", "severity", "risk",
                                            "title", "data_label", "root_cause", "root_confidence", "root_reasoning",
                                            "root_service", "root_metric", "root_components", "services", "anomaly_ids",
                                            "lead_template", "type", "templates", "metrics", "explanation")}
            snap["hardware"] = inc["hardware"]
            snap["timeline"] = [{"at": a["onset"], "id": a["anomaly_id"], "kind": a["kind"], "source": a["source"], "scope": a["scope"],
                                 "severity": a["severity"], "summary": a["summary"]}
                                for a in sorted(inc["anomalies"].values(), key=lambda a: (a["onset"], a["anomaly_id"]))]
            self.con.execute("INSERT INTO history VALUES (?, ?, ?, ?)", [replay_id, inc["incident_id"], _py(at), _j(snap)])
        self.con.execute("DELETE FROM incidents WHERE replay_id = ? AND incident_id = ?", [replay_id, inc["incident_id"]])
        self.con.execute("INSERT INTO incidents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", [
            replay_id, inc["incident_id"], _py(inc["opened_at"]), _py(inc["updated_at"]), _py(inc.get("closed_at")),
            inc["status"], inc["severity"], inc.get("risk"), inc["title"], inc["root_cause"], inc["root_confidence"],
            inc["services"], _j(inc["hardware"]), inc["anomaly_ids"], _j(inc.get("explanation")), _j(inc.get("trace", []))])
        self.con.execute("DELETE FROM actions WHERE replay_id = ? AND incident_id = ?", [replay_id, inc["incident_id"]])
        for a in ((inc.get("explanation") or {}).get("what_to_do") or {}).get("actions", []):
            self.con.execute("INSERT INTO actions VALUES (?, ?, ?, ?, ?, ?)",
                             [replay_id, inc["incident_id"], a["step"], a["confidence"], a["expected_recovery_min"],
                              a["runbook_id"]])

    def add_forecasts(self, replay_id: str, at, forecasts: list):
        for f in forecasts:
            lo, hi = (f.get("eta_interval_80") or [None, None])
            self.con.execute("INSERT INTO forecasts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                             [replay_id, _py(at), f["service"], f["metric"], f["eta_minutes"], lo, hi, f["method"]])

    def _rows(self, sql, args):
        cur = self.con.execute(sql, args)
        cols = [d[0] for d in cur.description]
        out = []
        for row in cur.fetchall():
            r = dict(zip(cols, row))
            for k in list(r):
                if k.endswith("_json"):
                    r[k[:-5]] = json.loads(r.pop(k) or "null")
            out.append(r)
        return out

    def get_incident(self, incident_id: str, replay_id: str | None = None):
        sql, args = "SELECT * FROM incidents WHERE incident_id = ?", [incident_id]
        if replay_id:
            sql, args = sql + " AND replay_id = ?", args + [replay_id]
        rows = self._rows(sql + " ORDER BY updated_at DESC", args)
        return rows[0] if rows else None

    def list_incidents(self, at=None, status: str | None = None, severity: str | None = None, replay_id: str | None = None):
        """Incidents of a replay. With `at`, only those opened before it, with status as of that moment."""
        where, args = ["1=1"], []
        if replay_id:
            where.append("replay_id = ?")
            args.append(replay_id)
        if at is not None:
            where.append("opened_at <= ?")
            args.append(_py(at))
        if severity:
            where.append("severity = ?")
            args.append(severity)
        rows = self._rows(f"SELECT * FROM incidents WHERE {' AND '.join(where)} ORDER BY opened_at, incident_id", args)
        if at is not None:
            for r in rows:
                r["status"] = "closed" if r["closed_at"] and r["closed_at"] <= _py(at) else "open"
        return [r for r in rows if not status or r["status"] == status]

    def asof(self, replay_id: str, at, incident_id: str | None = None):
        """Latest snapshot of each incident taken at or before `at` (nothing later is visible)."""
        sql, args = 'SELECT incident_id, arg_max(row_json, "at") FROM history WHERE replay_id = ? AND "at" <= ?', [replay_id, _py(at)]
        if incident_id:
            sql, args = sql + " AND incident_id = ?", args + [incident_id]
        rows = self.con.execute(sql + " GROUP BY incident_id ORDER BY incident_id", args).fetchall()
        return [json.loads(r[1]) for r in rows]

    def save_briefing(self, replay_id: str, incident_id: str, briefing: str, trace: list):
        row = self.get_incident(incident_id, replay_id)
        if row:
            old = [t for t in (row.get("trace") or []) if not (isinstance(t, dict) and "briefing" in t)]
            self.con.execute("UPDATE incidents SET trace_json = ? WHERE replay_id = ? AND incident_id = ?",
                             [_j(old + [{"briefing": briefing, "agent_trace": trace}]), replay_id, incident_id])

    def timeline(self, incident_id: str, replay_id: str | None = None):
        """Anomalies of an incident in time order."""
        inc = self.get_incident(incident_id, replay_id)
        if not inc:
            return []
        rows = self._rows("SELECT * FROM anomalies WHERE replay_id = ? AND list_contains(?, anomaly_id) ORDER BY start, anomaly_id",
                          [inc["replay_id"], inc["anomaly_ids"]])
        return [{"at": str(r["start"]), "anomaly_id": r["anomaly_id"], "kind": r["kind"], "source": r["source"],
                 "scope": r["scope"], "severity": r["severity"], "summary": r["payload"]["summary"]} for r in rows]

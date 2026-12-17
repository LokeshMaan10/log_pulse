"""Condition queries over SIMULATED service metrics, a per-service detail view and a REAL hardware health view.

These are methods of ModelService (mixed in). Like every ModelService method they read only rows before `at`/`end`,
never read a label or a simulator scenario, and answer from the TRAIN-learned time-of-day baselines.
"""
import numpy as np
import pandas as pd

from src.common import config

PRESETS = {name: spec for name, spec in config.CONDITION_PRESETS.items()}
CONDITION_OPS = (">", ">=", "<", "<=", "x_baseline>", "z>")
AGG_FUNCS = {"max": lambda v: float(np.nanmax(v)), "mean": lambda v: float(np.nanmean(v)),
             "last": lambda v: float(v[~np.isnan(v)][-1]), "p95": lambda v: float(np.nanpercentile(v, 95))}
RELATIVE = ("x_baseline>", "z>")
SERIES_POINTS = 30
EPISODE_GAP_MIN = 2


def _py(t):
    return pd.Timestamp(t).to_pydatetime()


def _cmp(v, op, x):
    return {">": v > x, ">=": v >= x, "<": v < x, "<=": v <= x}[op]


def describe_condition(c):
    unit = {"x_baseline>": "x baseline >", "z>": "z >"}.get(c["op"], c["op"])
    return f"{c['metric']} {unit} {c['value']:g}"


class ConditionQueries:
    # ------------------------------------------------------------------ helpers
    def _check_conditions(self, conditions, logic, group_by, agg):
        if not conditions:
            raise ValueError("give at least one condition")
        if logic not in ("AND", "OR"):
            raise ValueError("logic must be 'AND' or 'OR'")
        if group_by not in ("service", "host"):
            raise ValueError("group_by must be 'service' or 'host'")
        if agg not in AGG_FUNCS:
            raise ValueError(f"unknown agg {agg!r}; use one of {tuple(AGG_FUNCS)}")
        out = []
        for c in conditions:
            metric = self._metric_name(c["metric"])
            if c["op"] not in CONDITION_OPS:
                raise ValueError(f"unknown op {c['op']!r}; use one of {CONDITION_OPS}")
            if metric == "req_rate" and c["op"] == "z>":
                raise ValueError("z> is not available for req_rate; use x_baseline>")
            out.append({"metric": metric, "op": c["op"], "value": float(c["value"])})
        return out

    def _metric_name(self, m):
        from src.serving.model_service import ALIASES, QUERY_METRICS
        m = ALIASES.get(m, m)
        if m not in QUERY_METRICS:
            raise ValueError(f"unknown metric {m!r}; use one of {QUERY_METRICS}")
        return m

    def _baseline_arrays(self, service, metric, hours):
        """(median, scale) of one service's metric at each hour of day, learned on TRAIN only."""
        if metric == "req_rate":
            med = self.metric_base_req(service, hours)[0]
            return med, np.maximum(0.2 * med, 1.0)
        return self._base_for(service, metric, hours)

    def _frame(self, lo, hi, metrics):
        cols = ", ".join(sorted(set(metrics)))
        return self.con.execute(f"SELECT ts, service, host, {cols} FROM metrics WHERE ts >= ? AND ts < ? ORDER BY ts, host",
                                [_py(lo), _py(hi)]).df()

    def _entities(self, df, group_by, metrics):
        """{entity: (service, minute index, {metric: per-minute values})} (max over hosts when grouping by service)."""
        out = {}
        keys = ["service"] if group_by == "service" else ["service", "host"]
        for key, g in df.groupby(keys, sort=True):
            key = (key,) if isinstance(key, str) else tuple(key)
            service, name = key[0], key[-1]
            by_ts = g.groupby("ts")[sorted(set(metrics))].max() if group_by == "service" else g.set_index("ts")[sorted(set(metrics))]
            out[name] = (service, by_ts.index, {m: by_ts[m].to_numpy(dtype=float) for m in set(metrics)})
        return out

    def _rel_values(self, service, metric, idx, values, op):
        med, scale = self._baseline_arrays(service, metric, idx.hour)
        if op == "x_baseline>":
            with np.errstate(divide="ignore", invalid="ignore"):
                return values / np.where(med > 0, med, np.nan), med
        return (values - med) / scale, med

    def _status(self, service, metric, value):
        thr = config.threshold_for(service, metric) if metric in config.ALERT_THRESHOLDS or metric == "latency_p95_ms" else None
        if thr is None or value is None or np.isnan(value):
            return "ok"
        return "crit" if value > thr else "warn" if value > (0.66 if metric == "latency_p95_ms" else 0.85) * thr else "ok"

    # ------------------------------------------------------------------ 1. condition queries
    def query_conditions(self, conditions: list, logic: str = "AND", at=None, start=None, end=None, window_min: int = 15,
                         group_by: str = "service", agg: str = "max"):
        """Which services or hosts match conditions on SIMULATED metrics.

        conditions: [{metric, op, value}], op one of > >= < <= x_baseline> z> (x_baseline> is a multiple of the TRAIN
        time-of-day median, z> a robust z-score against it). Point mode (at): the last window_min minutes before `at`, each
        metric aggregated by agg (max/mean/last/p95). Range mode (start, end): per minute, with first/last breach, minutes
        matching, peak values and the episodes (contiguous matching intervals). With both `at` and a range, the range ends at `at`."""
        conds = self._check_conditions(conditions, logic, group_by, agg)
        if at is None and (start is None or end is None):
            raise ValueError("give `at` (point mode) or both `start` and `end` (range mode)")
        range_mode = start is not None and end is not None
        if range_mode:
            lo, hi = pd.Timestamp(start), pd.Timestamp(end)
            if at is not None:
                hi = min(hi, pd.Timestamp(at))
        else:
            if not 1 <= int(window_min) <= 10080:
                raise ValueError("window_min must be between 1 and 10080")
            hi = pd.Timestamp(at)
            lo = hi - pd.Timedelta(minutes=int(window_min))
        metrics = [c["metric"] for c in conds]
        df = self._frame(lo, hi, metrics)
        head = {"source": "sim", "mode": "range" if range_mode else "point", "logic": logic, "group_by": group_by, "agg": agg,
                "conditions": [describe_condition(c) for c in conds], "start": str(lo), "end": str(hi), "at": str(hi),
                "window_min": int(window_min)}
        rows, n_entities = [], 0
        for name, (service, idx, vals) in self._entities(df, group_by, metrics).items():
            if not any(np.isfinite(vals[c["metric"]]).any() for c in conds):
                continue                                       # this service does not report any of the metrics asked about
            n_entities += 1
            per_min, current, peak, base = [], {}, {}, {}
            for c in conds:
                v = vals[c["metric"]]
                if not np.isfinite(v).any():                   # e.g. db connections exist only on db: cannot match here
                    per_min.append(np.zeros(len(v), dtype=bool) if range_mode else False)
                    current[c["metric"]], peak[c["metric"]] = None, None
                    continue
                if c["op"] in RELATIVE:
                    rel, med = self._rel_values(service, c["metric"], idx, v, c["op"])
                    base[c["metric"]] = round(float(np.nanmedian(med)), 4)
                    test = rel
                else:
                    test = v
                    if c["metric"] != "req_rate":
                        base[c["metric"]] = round(float(np.nanmedian(self._baseline_arrays(service, c["metric"], idx.hour)[0])), 4)
                if range_mode:
                    ok = _cmp(test, ">" if c["op"] in RELATIVE else c["op"], c["value"]) & ~np.isnan(test)
                    per_min.append(ok)
                else:
                    agg_v = AGG_FUNCS[agg](test) if np.isfinite(test).any() else np.nan
                    ok = bool(np.isfinite(agg_v) and _cmp(agg_v, ">" if c["op"] in RELATIVE else c["op"], c["value"]))
                    per_min.append(ok)
                    current[c["metric"]] = None if not np.isfinite(v).any() else round(AGG_FUNCS[agg](v), 4)
                finite = v[np.isfinite(v)]
                peak[c["metric"]] = round(float(finite.max()), 4) if len(finite) else None
            if range_mode:
                m = np.logical_and.reduce(per_min) if logic == "AND" else np.logical_or.reduce(per_min)
                if not m.any():
                    continue
                hit = np.flatnonzero(m)
                runs = np.split(hit, np.flatnonzero(np.diff(hit) > EPISODE_GAP_MIN) + 1)
                episodes = [{"start": str(idx[r[0]]), "end": str(idx[r[-1]] + pd.Timedelta(minutes=1)), "minutes": int(len(r))} for r in runs]
                shown = [c for c, ok in zip(conds, per_min) if ok.any()]
                first = conds[0]["metric"]
                row = {"entity": name, "service": service, "matched": [describe_condition(c) for c in shown],
                       "peak": {k: v for k, v in peak.items()}, "baseline": base, "minutes_matching": int(m.sum()),
                       "first_breach": str(idx[hit[0]]), "last_breach": str(idx[hit[-1]]), "episodes": episodes,
                       "status": self._status(service, first, peak[first]),
                       "series": [[str(t), None if np.isnan(x) else round(float(x), 4)]
                                  for t, x in list(zip(idx, vals[first]))[-SERIES_POINTS:]]}
            else:
                m = np.logical_and.reduce(per_min) if logic == "AND" else np.logical_or.reduce(per_min)
                if not m:
                    continue
                first = conds[0]["metric"]
                row = {"entity": name, "service": service, "matched": [describe_condition(c) for c, ok in zip(conds, per_min) if ok],
                       "current": current, "peak": peak, "baseline": base,
                       "minutes_matching": int(np.sum(np.logical_and.reduce([self._minute_ok(c, vals, idx, service) for c in conds])
                                                    if logic == "AND" else np.logical_or.reduce(
                                                        [self._minute_ok(c, vals, idx, service) for c in conds]))),
                       "first_breach": None, "last_breach": None,
                       "status": self._status(service, first, current.get(first)),
                       "series": [[str(t), None if np.isnan(x) else round(float(x), 4)]
                                  for t, x in list(zip(idx, vals[first]))[-SERIES_POINTS:]]}
            rows.append(row)
        rows.sort(key=lambda r: (-r["minutes_matching"], r["entity"]))
        return {**head, "n_entities": n_entities, "matches": rows, "no_match": not rows}

    def _minute_ok(self, c, vals, idx, service):
        v = vals[c["metric"]]
        if c["op"] in RELATIVE:
            v, _ = self._rel_values(service, c["metric"], idx, v, c["op"])
            return _cmp(v, ">", c["value"]) & ~np.isnan(v)
        return _cmp(v, c["op"], c["value"]) & ~np.isnan(v)

    # ------------------------------------------------------------------ 2. one service in detail
    def service_detail(self, service: str, start, end, incidents: list | None = None, band_z: float = 3.0):
        """Everything the console shows for one SIMULATED service in [start, end): per-metric series (max and mean over hosts,
        per host), the TRAIN time-of-day baseline band, threshold lines, live forecasts, recent log lines, dependency neighbours
        with their status, and (passed in by the caller from the incident store) the incidents touching the service."""
        if service not in self.services:
            raise ValueError(f"unknown service {service!r}; use one of {self.services}")
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        df = self._window(start, end, [service])
        metrics = [m for m in ("cpu_pct", "mem_pct", "latency_p95_ms", "error_rate", "req_rate", "queue_depth", "db_conn_used_pct")
                   if len(df) and df[m].notna().any()]
        out = {"source": "sim", "service": service, "start": str(start), "end": str(end), "metrics": {}, "hosts": sorted(df["host"].unique().tolist()) if len(df) else []}
        if len(df):
            ts = df.groupby("ts").size().index
            out["ts"] = [str(t) for t in ts]
            for m in metrics:
                wide = df.pivot(index="ts", columns="host", values=m)
                med, scale = self._baseline_arrays(service, m, ts.hour)
                out["metrics"][m] = {
                    "max": [None if np.isnan(x) else round(float(x), 4) for x in wide.max(axis=1)],
                    "mean": [None if np.isnan(x) else round(float(x), 4) for x in wide.mean(axis=1)],
                    "hosts": {h: [None if np.isnan(x) else round(float(x), 4) for x in wide[h]] for h in wide.columns},
                    "baseline": [round(float(x), 4) for x in med],
                    "band_lo": [round(float(x), 4) for x in med - band_z * scale], "band_hi": [round(float(x), 4) for x in med + band_z * scale],
                    "threshold": config.threshold_for(service, m) if (m in config.ALERT_THRESHOLDS or m == "latency_p95_ms") else None}
        now = end
        out["forecasts"] = [f for f in (self.forecast(service, m, now) for m in metrics if m not in ("error_rate", "req_rate"))
                            if f.get("eta_minutes") is not None]
        out["logs"] = [{**r, "tag": "REAL" if r["source"] == "bgl" else "SIMULATED"} for r in
                       self.query_logs(start, end, service=service, limit=12, newest=True)]
        health = self.health_snapshot(now)
        from src.sim.service_map import DEPENDENCIES
        callers = sorted(a for a, b in DEPENDENCIES if b == service)
        callees = sorted(b for a, b in DEPENDENCIES if a == service)
        out["upstream"] = [{"service": s, "status": health.get(s, {}).get("status", "ok")} for s in callers]
        out["downstream"] = [{"service": s, "status": health.get(s, {}).get("status", "ok")} for s in callees]
        out["incidents"] = [i for i in (incidents or []) if service in (i.get("services") or [])]
        first = next((i["explanation"]["what_next"]["first_warning"] for i in out["incidents"]
                      if i.get("explanation") and i["explanation"]["what_next"].get("first_warning")), None)
        out["first_warning"] = first
        return out

    # ------------------------------------------------------------------ 3. REAL hardware health
    def infra_health(self, at, level: str = "rack", window_min: int = 60, anomalies: list | None = None):
        """REAL BGL hardware status in the window_min minutes before `at`, per rack or midplane.

        error_lines: lines at ERROR level or above; fatal_lines: FATAL or FAILURE lines; n_hosts_error: distinct hosts with errors.
        status crit: >= 64 hosts with errors or >= 100 fatal lines, or a High active anomaly; warn: any fatal line or
        >= 20 error lines; else ok. `anomalies` (optional, records of the same replay) adds the active-anomaly count."""
        if level not in ("rack", "midplane"):
            raise ValueError("level must be 'rack' or 'midplane'")
        at = pd.Timestamp(at)
        lo = at - pd.Timedelta(minutes=int(window_min))
        df = self.con.execute(f"""
            SELECT n.{level} AS unit, any_value(n.rack) AS rack, count(*) AS lines, sum(ev.is_error::int) AS error_lines,
                   sum((ev.level IN ('FATAL', 'FAILURE'))::int) AS fatal_lines,
                   count(DISTINCT CASE WHEN ev.is_error THEN ev.host END) AS n_hosts_error
            FROM bgl_events ev JOIN nodes n ON ev.host = n.host WHERE ev.ts >= ? AND ev.ts < ? GROUP BY 1 ORDER BY 1""",
                              [_py(lo), _py(at)]).df()
        top = self.con.execute(f"""
            SELECT unit, template_id, n FROM (
              SELECT n.{level} AS unit, ev.template_id, count(*) AS n, row_number() OVER (PARTITION BY n.{level} ORDER BY count(*) DESC, ev.template_id) AS r
              FROM bgl_events ev JOIN nodes n ON ev.host = n.host WHERE ev.ts >= ? AND ev.ts < ? AND ev.is_error GROUP BY 1, 2) WHERE r = 1""",
                               [_py(lo), _py(at)]).df().set_index("unit")
        active = {}
        for a in anomalies or []:
            if a.get("source") == "bgl" and a.get("severity") == "High" and not a.get("benign"):
                for mp in a.get("midplanes", []):
                    active[mp if level == "midplane" else mp.split("-")[0]] = active.get(mp if level == "midplane" else mp.split("-")[0], 0) + 1
        rows = []
        for r in df.itertuples():
            n_act = active.get(r.unit, 0)
            status = "crit" if (r.n_hosts_error >= 64 or r.fatal_lines >= 100 or n_act) else "warn" if (r.fatal_lines > 0 or r.error_lines >= 20) else "ok"
            t = top.loc[r.unit] if r.unit in top.index else None
            rows.append({"unit": r.unit, "rack": r.rack, "lines": int(r.lines), "error_lines": int(r.error_lines),
                         "fatal_lines": int(r.fatal_lines), "n_hosts_error": int(r.n_hosts_error), "active_anomalies": n_act,
                         "top_template": None if t is None else str(self.templates.get(int(t["template_id"]), "?"))[:70],
                         "status": status, "source": "bgl"})
        return {"source": "bgl", "level": level, "at": str(at), "window_min": int(window_min), "units": rows}

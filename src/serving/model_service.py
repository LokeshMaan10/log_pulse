"""ModelService: every trained artifact loaded once and used live, behind typed, read-only methods.

Every method takes a window [start, end) or a `now`/`at` time and never reads a row at or after it. Hourly windows
are only scored once they are complete. Ground truth (labels, episodes, simulator scenarios) is never read here.
"""
import inspect
import sys
import warnings
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.agent.detect_tool import detect as detect_hourly  # noqa: E402
from src.common import config  # noqa: E402
from src.detect.anomalies import explain, intervals, merge_windows, severity_of, type_of  # noqa: E402
from src.detect.common import HOUR, Paths, read_json, write_json  # noqa: E402
from src.detect.detectors import benign_flags, d2_pattern  # noqa: E402
from src.detect.features import SURPRISE_FLOOR, Z_FLOOR, BASE_COLS, aggregate, template_baseline  # noqa: E402
from src.detect.supervised import transform  # noqa: E402
from src.serving.conditions import ConditionQueries  # noqa: E402

FIVE = pd.Timedelta(minutes=5)
THRESHOLDS_5MIN = config.OUT / "anomalies" / "thresholds_5min.json"
BASELINE_5MIN = config.PROCESSED / "template_baseline_5min.parquet"
METRIC_Z = 6.0
MIN_MINUTES = 3
METRIC_FLOOR = {"cpu_pct": 3.0, "mem_pct": 3.0, "error_rate": 0.0015, "queue_depth": 40.0, "db_conn_used_pct": 3.0}
SIM_METRICS = ("cpu_pct", "mem_pct", "latency_p95_ms", "error_rate", "queue_depth", "db_conn_used_pct")
QUERY_METRICS = SIM_METRICS + ("req_rate",)
ALIASES = {"cpu": "cpu_pct", "mem": "mem_pct", "memory": "mem_pct", "latency": "latency_p95_ms", "errors": "error_rate",
           "queue": "queue_depth", "db_conn": "db_conn_used_pct", "requests": "req_rate"}
OPS = {">": ">", ">=": ">=", "<": "<", "<=": "<=", "==": "="}
AGGS = {"max": "max", "mean": "avg", "last": "arg_max"}
LOG_COLS = "ts, source, service, host, level, template_id, message, line_id"


def _ts(x):
    return pd.Timestamp(x).to_pydatetime()


class ModelService(ConditionQueries):
    def __init__(self, dev=False):
        self.p = Paths(dev)
        self.meta = read_json(self.p.meta)
        self.split = pd.Timestamp(self.meta["split"])
        self.thr = read_json(self.p.out / "thresholds.json")
        self.routine = set(self.thr["routine_template_ids"])
        self.con = duckdb.connect()
        self.con.execute(f"CREATE VIEW bgl_events AS SELECT * FROM '{self.p.events.as_posix()}'")
        self.con.execute(f"CREATE VIEW sim_events AS SELECT * FROM '{config.EVENTS_SIM.as_posix()}'")
        self.con.execute(f"CREATE TABLE metrics AS SELECT * FROM '{config.METRICS_SIM.as_posix()}'")
        self.con.execute(f"CREATE TABLE nodes AS SELECT * FROM '{self.p.nodes.as_posix()}'")
        tm = pd.read_parquet(self.p.templates, columns=["template_id", "template"])
        self.templates = tm.set_index("template_id")["template"].to_dict()
        self.tables = {str(self.p.feat_all): pd.read_parquet(self.p.feat_all),
                       str(self.p.feat_mid): pd.read_parquet(self.p.feat_mid),
                       str(self.p.tcounts): pd.read_parquet(self.p.tcounts)}
        self.d3 = {k: joblib.load(self.p.d3_model(k)) for k in ("all", "midplane")}
        self.gb = {k: joblib.load(config.MODELS_DIR / f"gb_{k}.joblib") for k in ("all", "midplane")}
        self._explainers = {}
        self.service_map = read_json(config.SERVICE_MAP)
        self.services = self.service_map["services"]
        self._learn_metric_baseline()
        self._learn_template_baselines()
        self._load_5min()

    # ------------------------------------------------------------------ TRAIN-only baselines
    def _learn_metric_baseline(self):
        """Median and MAD per service, metric and hour of day, over TRAIN minutes."""
        parts = []
        for m in SIM_METRICS:
            parts.append(self.con.execute(f"""
                WITH b AS (SELECT service, hour(ts) AS h, median({m}) AS med FROM metrics WHERE ts < ? AND {m} IS NOT NULL GROUP BY 1, 2)
                SELECT t.service, '{m}' AS metric, b.h, b.med, median(abs(t.{m} - b.med)) AS mad
                FROM metrics t JOIN b ON t.service = b.service AND hour(t.ts) = b.h
                WHERE t.ts < ? AND t.{m} IS NOT NULL GROUP BY 1, 2, 3, 4""", [_ts(self.split), _ts(self.split)]).df())
        self.metric_base = pd.concat(parts, ignore_index=True).set_index(["service", "metric", "h"]).sort_index()

    def _learn_template_baselines(self):
        """Hourly per-template baseline from TRAIN (for as-of features) and simulated-log baselines."""
        longs = self.tables[str(self.p.tcounts)]
        self.hourly_tbase = {}
        for kind, path in (("all", self.p.feat_all), ("midplane", self.p.feat_mid)):
            tl = longs[(longs["kind"] == kind) & (longs["hour"] < self.split)]
            n = int((self.tables[str(path)]["hour"] < self.split).sum())
            self.hourly_tbase[kind] = template_baseline(tl, n).set_index("template_id")
        self.sim_base = self.con.execute("""
            WITH c AS (SELECT service, template_id, time_bucket(INTERVAL 5 MINUTE, ts) AS w, count(*) AS n
                       FROM sim_events WHERE ts < ? GROUP BY ALL),
                 tot AS (SELECT count(DISTINCT w) AS windows FROM c)
            SELECT service, template_id, sum(ln(1 + n)) / (SELECT windows FROM tot) AS mean_log FROM c GROUP BY 1, 2""",
            [_ts(self.split)]).df().set_index(["service", "template_id"])["mean_log"]

    def _five_frames(self, start, end, kind, midplane=None):
        """5-minute (scope, window) and (scope, window, template) frames from raw events in [start, end)."""
        self.con.execute("DROP TABLE IF EXISTS e")
        self.con.execute(f"""
            CREATE TEMP TABLE e AS
            SELECT time_bucket(INTERVAL 5 MINUTE, ev.ts) AS hour, ev.host, n.midplane, ev.template_id, ev.event_type, ev.is_error
            FROM bgl_events ev LEFT JOIN nodes n ON ev.host = n.host
            WHERE ev.ts >= ? AND ev.ts < ? {"AND n.midplane = '" + midplane + "'" if midplane else ""}""", [_ts(start), _ts(end)])
        if self.con.execute("SELECT count(*) FROM e").fetchone()[0] == 0:
            return None, None
        expr, where = ("'ALL'", "") if kind == "all" else ("midplane", "WHERE midplane IS NOT NULL")
        return aggregate(self.con, expr, where)       # same aggregation as the hourly features; "hour" = window start

    def _add_surprise(self, long, base):
        long = long.join(base[["t_med", "t_mad", "train_count"]], on="template_id")
        long[["t_med", "t_mad", "train_count"]] = long[["t_med", "t_mad", "train_count"]].fillna(0)
        long["surprise"] = (np.log1p(long["cnt"]) - long["t_med"]) / np.maximum(1.4826 * long["t_mad"], SURPRISE_FLOOR)
        long["base_count"] = np.expm1(long["t_med"]).round(1)
        return long

    def _load_5min(self):
        """Learn (once) or load D2's 5-minute thresholds and per-template baselines. TRAIN only."""
        if THRESHOLDS_5MIN.exists() and BASELINE_5MIN.exists():
            self.thr5 = read_json(THRESHOLDS_5MIN)
            self.tbase5 = {k: g.set_index("template_id") for k, g in pd.read_parquet(BASELINE_5MIN).groupby("kind")}
            return
        self.thr5, self.tbase5, saved = {"learned_before": str(self.split), "window_min": 5}, {}, []
        first = pd.Timestamp(self.meta["start"])
        for kind in ("all", "midplane"):
            w, long = self._five_frames(first, self.split, kind)
            base = template_baseline(long, len(w)).set_index("template_id")
            base["train_count"] = long.groupby("template_id")["cnt"].sum()
            long = self._add_surprise(long, base)
            train = np.ones(len(w), dtype=bool)
            *_, learned = d2_pattern(w, long, train, kind)
            self.thr5[kind] = learned
            self.tbase5[kind] = base
            saved.append(base.reset_index().assign(kind=kind))
        pd.concat(saved).to_parquet(BASELINE_5MIN, index=False)
        write_json(THRESHOLDS_5MIN, self.thr5)

    def _table(self, path, filters=None):
        """Stands in for pandas.read_parquet inside detect_tool.detect, serving the in-memory tables."""
        df = self.tables[str(path)]
        mask = np.ones(len(df), dtype=bool)
        for col, op, val in filters or []:
            s = df[col]
            mask &= {">=": s >= val, "<": s < val, "==": s == val}[op].to_numpy()
        return df[mask]

    # ------------------------------------------------------------------ 1. log detection
    def _records(self, det, long, step, resolution):
        """Anomaly records (same fields as outputs/anomalies) from fired windows of one call."""
        if det.empty or not det[[c for c in ("d1_fired", "d2_fired", "d3_fired") if c in det]].any(axis=None):
            return []
        use = tuple(d for d in ("d1", "d2", "d3") if f"{d}_fired" in det)
        f = merge_windows(det, use=use, step=step)
        out = []
        for gid, rows in f.groupby("group"):
            scope, kind = rows["scope"].iloc[0], rows["kind"].iloc[0]
            benign = bool(rows["is_benign"].iloc[0])
            peak = rows.loc[(rows["d2_score"] + 100 * rows["d2_multihost"]).idxmax()]
            fired_by = [d for d in use if rows[f"{d}_fired"].any()]
            lk = long[(long["scope"] == scope) & (long["hour"] == peak["hour"])].copy()
            lead = {True: None}
            if benign:
                lk["lead"] = lk["template_id"].isin(self.routine)
            elif peak["d2_multihost"]:
                lk["lead"] = lk["template_id"] == peak["d2_multi_template"]
            elif peak["d2_rare"]:
                lk["lead"] = lk["template_id"] == peak["d2_rare_template"]
            elif peak["d2_surprise"]:
                lk["lead"] = lk["template_id"] == peak["d2_surprise_template"]
            else:
                lk["lead"] = lk["err_cnt"] > 0
            lk["excess"] = (lk["cnt"] - lk["base_count"]).clip(lower=0)
            top = lk.sort_values(["lead", "excess", "cnt"], ascending=False).head(5)
            lead = top.iloc[0]
            ws, we = rows["hour"].min(), rows["hour"].max() + step
            ev = self.con.execute(f"""
                SELECT ev.ts, ev.host, ev.service, ev.level, ev.message, n.rack, n.midplane, n.card_type
                FROM bgl_events ev LEFT JOIN nodes n ON ev.host = n.host
                WHERE ev.ts >= ? AND ev.ts < ? AND ev.template_id = ? {"AND n.midplane = '" + scope + "'" if scope != "ALL" else ""}
                ORDER BY ev.is_error DESC, ev.ts, ev.line_id""",
                [_ts(peak["hour"]), _ts(peak["hour"] + step), int(lead["template_id"])]).df()
            hh = ev[ev["host"].notna()]
            affected = {"n_hosts": int(hh["host"].nunique()), "card_types": sorted(hh["card_type"].dropna().unique().tolist()),
                        "racks": sorted(hh["rack"].dropna().unique().tolist()),
                        "midplanes": sorted(hh["midplane"].dropna().unique().tolist()),
                        "top_hosts": hh["host"].value_counts().head(5).index.tolist()}
            lines = [f"{r.ts:%Y-%m-%d %H:%M:%S.%f} {r.host if isinstance(r.host, str) else '-'} {r.service} {r.level} {r.message}"
                     for r in ev.head(5).itertuples()]
            very = self.thr[kind]["very_high"]
            rec = {"id": None, "scope": scope, "window_start": str(ws), "window_end": str(we),
                   "detectors": [{"d1": "D1_spike", "d2": "D2_template", "d3": "D3_iforest"}[d] for d in fired_by],
                   "scores": {f"{d}": round(float(rows[f"{d}_score"].max()), 3) for d in use},
                   "severity": "Low" if benign else severity_of(rows, fired_by, very),
                   "type": type_of(rows, fired_by, benign), "baseline": {}, "observed": {"lines_of_lead_template": int(lead["cnt"])},
                   "top_templates": [{"template_id": int(r.template_id), "template": self.templates.get(int(r.template_id), "?"),
                                      "count": int(r.cnt), "baseline": float(r.base_count), "surprise": round(float(r.surprise), 2)}
                                     for r in top.itertuples()],
                   "sample_lines": lines, "affected": affected, "explanation": "", "label_match": None,
                   "resolution": resolution, "source": "bgl"}
            rec["explanation"] = explain(rec, rec["top_templates"][0], len(ev))
            out.append(rec)
        out.sort(key=lambda a: (a["window_start"], a["scope"]))
        for a in out:
            a["id"] = f"L{resolution}-{pd.Timestamp(a['window_start']):%m%d%H%M}-{a['scope']}"
        return out

    def _sim_log_records(self, start, end, services=None):
        """Per-service template counts in 5-minute windows against the TRAIN mean (log scale)."""
        c = self.con.execute("""
            SELECT service, template_id, any_value(message) AS message, time_bucket(INTERVAL 5 MINUTE, ts) AS w, count(*) AS n,
                   max(level) AS level
            FROM sim_events WHERE ts >= ? AND ts < ? AND level <> 'INFO' GROUP BY service, template_id, w ORDER BY w""",
            [_ts(start), _ts(end)]).df()
        out = []
        for r in c.itertuples():
            if services and r.service not in services:
                continue
            base = float(self.sim_base.get((r.service, r.template_id), 0.0))
            z = (np.log1p(r.n) - base) / 0.3
            if r.n >= 2 and z > 3.5:
                out.append({"id": f"S-{r.w:%m%d%H%M}-{r.service}-{r.template_id}", "scope": r.service,
                            "window_start": str(r.w), "window_end": str(r.w + FIVE), "detectors": ["sim_template_z"],
                            "scores": {"sim_template_z": round(float(z), 2)}, "severity": "Medium" if r.level == "ERROR" else "Low",
                            "type": "sim_log_pattern", "baseline": {"count": round(float(np.expm1(base)), 2)},
                            "observed": {"count": int(r.n)}, "top_templates": [], "sample_lines": [r.message],
                            "affected": {"services": [r.service]},
                            "explanation": f"SIMULATED log '{r.message}' appeared {r.n}x in 5 min on {r.service}.",
                            "label_match": None, "resolution": "5min", "source": "sim"})
        return out

    def detect_logs(self, start, end, resolution: str = "5min", scope: str | None = None):
        """Detect log anomalies in [start, end). resolution '5min' (D2) or '1h' (D1-D3, complete hours only).
        scope: None (system-wide and midplanes), a midplane such as 'R30-M0', or a service name (simulated logs)."""
        if resolution not in ("5min", "1h"):
            raise ValueError("resolution must be '5min' or '1h'")
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        if scope in self.services:
            return self._sim_log_records(start, end, [scope])
        if scope not in (None, "ALL") and not pd.Series([scope]).str.fullmatch(r"R\d\d-M\d")[0]:
            raise ValueError(f"unknown scope {scope!r}")
        midplane = None if scope in (None, "ALL") else scope
        records = []
        if resolution == "1h":
            det, _ = detect_hourly(self.p, start.ceil("h"), end.floor("h"), midplane, load=self._table)
            if len(det):
                if scope == "ALL":
                    det = det[det["scope"] == "ALL"]
                longs = self.tables[str(self.p.tcounts)]
                longs = longs[(longs["hour"] >= start.ceil("h")) & (longs["hour"] < end.floor("h"))]
                records = self._records(det, longs, HOUR, "1h")
        else:
            lo, hi = start.ceil("5min"), end.floor("5min")
            kinds = ["midplane"] if midplane else ["all"] if scope == "ALL" else ["all", "midplane"]
            for kind in kinds:
                w, long = self._five_frames(lo, hi, kind, midplane)
                if w is None:
                    continue
                det, long = self.detect_d2_5min(w, long, kind)
                records += self._records(det, long, FIVE, "5min")
            records.sort(key=lambda a: (a["window_start"], a["scope"]))
        if scope is None:
            records += self._sim_log_records(start, end)
        return records

    def detect_d2_5min(self, w, long, kind):
        long = self._add_surprise(long, self.tbase5[kind])
        score, fired, reason, extra, _ = d2_pattern(w, long, slice(None), kind, saved=self.thr5[kind])
        det = w[["scope", "hour"]].copy()
        det["kind"] = kind
        det["d2_score"], det["d2_fired"], det["d2_reason"] = score, fired, reason
        for k, v in extra.items():
            det[k] = v
        det["routine_share"], det["benign"] = benign_flags(w, long, det, self.routine)
        det["benign"] &= det["d2_fired"]
        return det, long

    # ------------------------------------------------------------------ 2. risk
    def _asof_features(self, scope, hour, as_of):
        """Feature row for [hour, min(hour+1h, as_of)): saved row if the hour is complete, else built from raw events."""
        kind = "all" if scope == "ALL" else "midplane"
        feat = self.tables[str(self.p.feat_all if kind == "all" else self.p.feat_mid)]
        sc = feat[feat["scope"] == scope]
        if hour + HOUR <= as_of:
            return kind, sc[sc["hour"] == hour].head(1)
        where = "" if scope == "ALL" else f"AND n.midplane = '{scope}'"
        base = f"""FROM bgl_events ev LEFT JOIN nodes n ON ev.host = n.host WHERE ev.ts >= ? AND ev.ts < ? {where}"""
        args = [_ts(hour), _ts(as_of)]
        agg = self.con.execute(f"""
            SELECT count(*) AS log_count, sum(is_error::int) AS error_count, count(DISTINCT template_id) AS distinct_templates,
                   sum((event_type='restart')::int) AS restart_ct, sum((event_type='timeout')::int) AS timeout_ct,
                   count(DISTINCT ev.host) AS n_hosts_active, count(DISTINCT CASE WHEN is_error THEN ev.host END) AS n_hosts_error {base}""",
            args).df()
        if not agg["log_count"].iloc[0]:
            return kind, agg.iloc[0:0]
        t = self.con.execute(f"SELECT template_id, count(*) AS cnt {base} GROUP BY 1", args).df()
        row = agg.fillna(0).iloc[0].to_dict()
        longs = self.tables[str(self.p.tcounts)]
        seen = set(longs.loc[(longs["kind"] == kind) & (longs["scope"] == scope) & (longs["hour"] < hour), "template_id"])
        row["new_templates"] = int((~t["template_id"].isin(seen)).sum())
        tb = self.hourly_tbase[kind].reindex(t["template_id"]).fillna(0)
        row["max_surprise"] = float(((np.log1p(t["cnt"].to_numpy()) - tb["t_med"].to_numpy())
                                     / np.maximum(1.4826 * tb["t_mad"].to_numpy(), SURPRISE_FLOOR)).max())
        past = sc[(sc["hour"] >= hour - pd.Timedelta(days=7)) & (sc["hour"] < hour)]
        for c in BASE_COLS:
            v = np.log1p(past[c].to_numpy(dtype=float))
            med = float(np.median(v)) if len(v) >= 12 else 0.0
            mad = float(np.median(np.abs(v - med))) if len(v) >= 12 else 0.0
            row[f"z_{c}"] = (np.log1p(row[c]) - med) / max(1.4826 * mad, Z_FLOOR)
            row[f"{c}_med"] = float(np.expm1(med))
        counts = t.set_index("template_id")["cnt"]
        ids = [c for c in self.gb[kind]["cols"] if c.startswith("t_") and c != "t_other"]
        known = 0
        for c in ids:
            row[c] = float(counts.get(int(c[2:]), 0))
            known += row[c]
        row["t_other"] = row["log_count"] - known
        return kind, pd.DataFrame([row])

    def _contributions(self, kind, x):
        art = self.gb[kind]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if kind not in self._explainers:
                import shap
                try:
                    ex = shap.TreeExplainer(art["model"])
                    ex.shap_values(x)
                    self._explainers[kind] = ("shap_tree", ex)
                except Exception:
                    try:
                        ex = shap.Explainer(art["model"].predict_proba, art["background"])
                        ex(x)
                        self._explainers[kind] = ("shap_background", ex)
                    except Exception:
                        self._explainers[kind] = ("median_x_importance", None)
            method, ex = self._explainers[kind]
            if method == "shap_tree":
                v = np.asarray(ex.shap_values(x))
                v = v[..., 1] if v.ndim == 3 else v
                return method, v[0]
            if method == "shap_background":
                v = np.asarray(ex(x).values)
                return method, (v[..., 1] if v.ndim == 3 else v)[0]
        return method, (x[0] - art["train_median"]) * art["importance"]

    def score_risk(self, records: list):
        """Add model risk (Gradient Boosting probability), top-5 feature contributions and severities to log records."""
        out = []
        for r in records:
            r = dict(r)
            r["rule_severity"] = r.get("rule_severity", r["severity"])
            if r.get("source") == "sim":
                r.update(risk=None, risk_features=[], risk_method="not applicable to simulated logs", model_severity=None)
                out.append(r)
                continue
            end = pd.Timestamp(r["window_end"])
            hour = (end - pd.Timedelta(seconds=1)).floor("h")
            kind, row = self._asof_features(r["scope"], hour, end)
            if row.empty:
                r.update(risk=None, risk_features=[], risk_method="no feature row", model_severity=None)
                out.append(r)
                continue
            art = self.gb[kind]
            x = transform(row, art["cols"])
            prob = float(art["model"].predict_proba(x)[0, 1])
            method, contrib = self._contributions(kind, x)
            order = np.argsort(-np.abs(contrib))[:5]
            feats = []
            for i in order:
                c = art["cols"][i]
                label = c
                if c.startswith("t_") and c[2:].isdigit():
                    label = f"count of '{str(self.templates.get(int(c[2:]), '?'))[:60]}'"
                feats.append({"feature": c, "name": label, "value": float(row[c].iloc[0]), "contribution": round(float(contrib[i]), 4)})
            multi = r["type"] == "multi_host_failure"
            sev = "High" if prob >= 0.7 or multi else "Medium" if prob >= 0.4 else "Low"
            r.update(risk=round(prob, 4), risk_features=feats, risk_method=method, model_severity=sev,
                     severity=sev if r["type"] != "benign_burst" else "Low", risk_window=[str(hour), str(min(hour + HOUR, end))])
            out.append(r)
        return out

    # ------------------------------------------------------------------ 3. metric anomalies
    def _base_for(self, service, metric, hours):
        b = self.metric_base.loc[(service, metric)].reindex(hours)
        floor = METRIC_FLOOR.get(metric, 0.12 * config.SERVICE_LATENCY_BASE_MS[service])
        return b["med"].to_numpy(), np.maximum(1.4826 * b["mad"].to_numpy(), floor)

    def _window(self, start, end, services=None):
        sql = "SELECT * FROM metrics WHERE ts >= ? AND ts < ?"
        args = [_ts(start), _ts(end)]
        if services:
            sql += f" AND service IN ({','.join('?' * len(services))})"
            args += list(services)
        return self.con.execute(sql + " ORDER BY ts, host", args).df()

    def metric_anomalies(self, start, end, services: list | None = None):
        """SIMULATED metrics in [start, end) that are far above their time-of-day TRAIN baseline or over a threshold."""
        bad = set(services or []) - set(self.services)
        if bad:
            raise ValueError(f"unknown service(s) {sorted(bad)}")
        df = self._window(start, end, services)
        out = []
        for service, g in df.groupby("service", sort=False):
            wide = {m: g.pivot(index="ts", columns="host", values=m) for m in QUERY_METRICS if g[m].notna().any()}
            hours = wide["cpu_pct"].index.hour
            req_med, _ = self.metric_base_req(service, hours)
            for m in SIM_METRICS:
                if m not in wide:
                    continue
                med, scale = self._base_for(service, m, hours)
                values = wide[m].to_numpy()
                z = (values - med[:, None]) / scale[:, None]
                thr = config.threshold_for(service, m)
                flag = (z > METRIC_Z) | (values > thr)
                any_ = flag.any(axis=1)
                idx = np.flatnonzero(any_)
                if not len(idx):
                    continue
                for run in np.split(idx, np.flatnonzero(np.diff(idx) > 3) + 1):
                    if len(run) < MIN_MINUTES:
                        continue
                    lo, hi = run[0], run[-1] + 1
                    peak = float(values[lo:hi].max())
                    k = lo + int(values[lo:hi].max(axis=1).argmax())
                    ts = wide[m].index
                    rec = {"id": f"M-{ts[lo]:%m%d%H%M}-{service}-{m}", "source": "sim", "service": service,
                           "hosts": [h for j, h in enumerate(wide[m].columns) if flag[lo:hi, j].any()], "metric": m,
                           "start": str(ts[lo]), "end": str(ts[hi - 1] + pd.Timedelta(minutes=1)), "peak": round(peak, 4),
                           "baseline": round(float(med[k]), 4), "z": round(float(z[lo:hi].max()), 1),
                           "threshold": thr, "breached": bool((values[lo:hi] > thr).any()),
                           "series": [[str(t), round(float(v), 4)] for t, v in
                                      zip(ts[max(0, lo - 10):hi], values[max(0, lo - 10):hi].max(axis=1))][-60:],
                           "benign_load": False}
                    rec["first_breach"] = str(ts[lo + int(np.argmax((values[lo:hi] > thr).any(axis=1)))]) if rec["breached"] else None
                    if m == "cpu_pct" and not rec["breached"]:
                        req_ratio = float(np.mean(wide["req_rate"].to_numpy()[lo:hi].mean(axis=1) / req_med[lo:hi]))
                        err_ok = float(wide["error_rate"].to_numpy()[lo:hi].mean()) < 0.01
                        lat_ok = float(wide["latency_p95_ms"].to_numpy()[lo:hi].mean()) < 1.5 * config.SERVICE_LATENCY_BASE_MS[service]
                        cpu_ratio = float(np.mean(values[lo:hi].mean(axis=1) / med[lo:hi]))
                        rec["benign_load"] = bool(req_ratio >= 1.5 and cpu_ratio <= 1.2 * req_ratio and err_ok and lat_ok)
                    rec["severity"] = "Low" if rec["benign_load"] else "High" if rec["breached"] else "Medium"
                    out.append(rec)
        return sorted(out, key=lambda r: (r["start"], r["service"], r["metric"]))

    def metric_base_req(self, service, hours):
        if not hasattr(self, "_req_base"):
            self._req_base = self.con.execute(
                "SELECT service, hour(ts) AS h, median(req_rate) AS med FROM metrics WHERE ts < ? GROUP BY 1, 2",
                [_ts(self.split)]).df().set_index(["service", "h"])["med"].sort_index()
        return self._req_base.loc[service].reindex(hours).to_numpy(), None

    # ------------------------------------------------------------------ 4. forecast
    def _series(self, service, metric, start, end):
        return self.con.execute(f"SELECT ts, max({metric}) AS v FROM metrics WHERE service = ? AND ts >= ? AND ts < ? "
                                "GROUP BY ts ORDER BY ts", [service, _ts(start), _ts(end)]).df().dropna()

    def _forecast_values(self, v, threshold):
        n = len(v)
        t = np.arange(n, dtype=float)
        slope, icpt = np.polyfit(t, v, 1)
        fit = icpt + slope * t
        resid = v - fit
        sxx = ((t - t.mean()) ** 2).sum()
        se = np.sqrt((resid ** 2).sum() / max(n - 2, 1) / sxx)
        tstat = float(slope / se) if se > 0 else 0.0
        r2 = float(1 - (resid ** 2).sum() / max(((v - v.mean()) ** 2).sum(), 1e-12))
        out = {"current": round(float(v[-1]), 4), "slope_per_min": round(float(slope), 5), "t_stat": round(tstat, 2),
               "eta_minutes": None, "eta_interval_80": None, "method": "linear", "r2": round(r2, 3)}
        if v[-1] >= threshold:
            out.update(eta_minutes=0.0, eta_interval_80=[0.0, 0.0], method="already over threshold")
            return out
        if slope <= 0 or tstat <= 3:
            return out
        eta = max((threshold - fit[-1]) / slope, 0.0)
        method = "linear"
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                holt = ExponentialSmoothing(v, trend="add", damped_trend=True, initialization_method="estimated").fit()
            if float(((v - holt.fittedvalues) ** 2).sum()) < float((resid ** 2).sum()):
                path = holt.forecast(240)
                over = np.flatnonzero(path >= threshold)
                method = "damped_holt"
                eta = float(over[0] + 1) if len(over) else None
        except Exception:
            pass
        out["method"] = method
        if eta is None:
            return out
        rng = np.random.default_rng(0)
        boot = v.mean() * 0 + fit + resid[rng.integers(0, n, (300, n))]
        s_b = ((boot - boot.mean(axis=1, keepdims=True)) * (t - t.mean())).sum(axis=1) / sxx
        now_b = boot.mean(axis=1) + s_b * (t[-1] - t.mean())
        etas = np.where(s_b > 0, np.maximum(threshold - now_b, 0) / np.where(s_b > 0, s_b, 1), np.inf)
        lo, hi = np.percentile(etas, [10, 90])
        out["eta_minutes"] = round(float(eta), 1)
        out["eta_interval_80"] = [round(float(min(lo, eta)), 1), round(float(max(hi, eta)), 1) if np.isfinite(hi) else None]
        return out

    def forecast(self, service: str, metric: str, now, threshold: float | None = None, lookback_min: int = 45):
        """Minutes until a SIMULATED metric (max over the service's hosts) reaches its threshold, from [now-lookback, now)."""
        metric = ALIASES.get(metric, metric)
        if service not in self.services:
            raise ValueError(f"unknown service {service!r}; use one of {self.services}")
        if metric not in SIM_METRICS:
            raise ValueError(f"unknown metric {metric!r}; use one of {SIM_METRICS}")
        threshold = float(threshold if threshold is not None else config.threshold_for(service, metric))
        now = pd.Timestamp(now)
        s = self._series(service, metric, now - pd.Timedelta(minutes=lookback_min), now)
        head = {"source": "sim", "service": service, "metric": metric, "threshold": threshold, "now": str(now)}
        if len(s) < 10:
            return {**head, "eta_minutes": None, "method": "not enough data", "current": None}
        return {**head, **self._forecast_values(s["v"].to_numpy(dtype=float), threshold)}

    def onset(self, service: str, metric: str, start, now, z: float = 3.0, back_min: int = 120):
        """First minute of the run, ending at `start`, in which the metric stayed above z standard deviations."""
        start = min(pd.Timestamp(start), pd.Timestamp(now))
        s = self._series(service, metric, start - pd.Timedelta(minutes=back_min), start)
        if s.empty:
            return str(start)
        med, scale = self._base_for(service, metric, s["ts"].dt.hour)
        high = ((s["v"].to_numpy() - med) / scale) > z
        i = len(high)
        while i > 0 and high[max(0, i - 4):i].any():
            i -= 1
        later = np.flatnonzero(high[i:])
        return str(s["ts"].iloc[i + later[0]]) if len(later) else str(start)

    # ------------------------------------------------------------------ 5-6. queries
    def query_metrics(self, metric: str, op: str, value: float, window_min: int, at, group_by: str = "service",
                      agg: str = "max"):
        """Services or hosts whose SIMULATED metric (max/mean/last over the last window_min minutes) satisfies op value."""
        metric = ALIASES.get(metric, metric)
        if metric not in QUERY_METRICS:
            raise ValueError(f"unknown metric {metric!r}; use one of {QUERY_METRICS}")
        if op not in OPS:
            raise ValueError(f"unknown op {op!r}; use one of {tuple(OPS)}")
        if group_by not in ("service", "host"):
            raise ValueError("group_by must be 'service' or 'host'")
        if agg not in AGGS:
            raise ValueError(f"unknown agg {agg!r}; use one of {tuple(AGGS)}")
        if not 1 <= int(window_min) <= 10080:
            raise ValueError("window_min must be between 1 and 10080")
        at = pd.Timestamp(at)
        expr = f"arg_max({metric}, ts)" if agg == "last" else f"{AGGS[agg]}({metric})"
        rows = self.con.execute(f"""
            SELECT {group_by} AS name, {expr} AS v FROM metrics
            WHERE ts >= ? AND ts < ? AND {metric} IS NOT NULL GROUP BY 1 HAVING {expr} {OPS[op]} ? ORDER BY v DESC""",
            [_ts(at - pd.Timedelta(minutes=int(window_min))), _ts(at), float(value)]).fetchall()
        return {"source": "sim", "metric": metric, "op": op, "value": float(value), "window_min": int(window_min), "agg": agg,
                "at": str(at), "matches": [{group_by: n, "value": round(float(v), 4)} for n, v in rows]}

    def query_logs(self, start, end, service: str | None = None, host: str | None = None, template_id: int | None = None,
                   level: str | None = None, limit: int = 20, newest: bool = False):
        """Real BGL lines and SIMULATED service lines in [start, end). No label columns are read."""
        where, args = ["ts >= ?", "ts < ?"], [_ts(start), _ts(end)]
        for col, val in (("service", service), ("host", host), ("template_id", template_id), ("level", level)):
            if val is not None:
                where.append(f"{col} = ?")
                args.append(val.upper() if col == "level" else val)
        w = " AND ".join(where)
        limit = max(1, min(int(limit), 200))
        df = self.con.execute(f"SELECT * FROM (SELECT {LOG_COLS} FROM bgl_events WHERE {w} UNION ALL "
                              f"SELECT {LOG_COLS} FROM sim_events WHERE {w}) ORDER BY ts {'DESC' if newest else 'ASC'}, line_id LIMIT {limit}",
                              args + args).df()
        df["ts"] = df["ts"].astype(str)
        return df.astype(object).where(df.notna(), None).to_dict("records")

    def hosts_for(self, template_id: int, start, end, scope: str = "ALL"):
        """Distinct BGL hosts (and their hardware) that logged one template in [start, end)."""
        where = "" if scope == "ALL" else f"AND n.midplane = '{scope}'"
        df = self.con.execute(f"""
            SELECT DISTINCT ev.host, n.midplane, n.rack, n.card_type FROM bgl_events ev JOIN nodes n ON ev.host = n.host
            WHERE ev.ts >= ? AND ev.ts < ? AND ev.template_id = ? {where}""", [_ts(start), _ts(end), int(template_id)]).df()
        return {"n_hosts": int(df["host"].nunique()), "midplanes": sorted(df["midplane"].dropna().unique().tolist()),
                "racks": sorted(df["rack"].dropna().unique().tolist()),
                "card_types": sorted(df["card_type"].dropna().unique().tolist())}

    def load_driven(self, service: str, now):
        """True if a service's current CPU is explained by traffic: requests well up, errors and latency normal."""
        now = pd.Timestamp(now)
        r = self.con.execute("SELECT avg(req_rate), avg(error_rate), avg(latency_p95_ms) FROM metrics WHERE service = ? AND ts >= ? AND ts < ?",
                             [service, _ts(now - pd.Timedelta(minutes=5)), _ts(now)]).fetchone()
        if r[0] is None:
            return False
        usual = float(self.metric_base_req(service, [now.hour])[0][0])
        return bool(r[0] >= 1.5 * usual and r[1] < 0.01 and r[2] < 1.5 * config.SERVICE_LATENCY_BASE_MS[service])

    # ------------------------------------------------------------------ 7. health
    def health_snapshot(self, at):
        """Per service: latest SIMULATED metrics before `at`, status ok/warn/crit and forecasts due within 60 minutes."""
        at = pd.Timestamp(at)
        df = self._window(at - pd.Timedelta(minutes=45), at)
        out = {}
        for service, g in df.groupby("service", sort=False):
            latest = g[g["ts"] == g["ts"].max()]
            vals, status, badges = {}, "ok", []
            for m in SIM_METRICS:
                if latest[m].isna().all():
                    continue
                v = float(latest[m].max())
                thr = config.threshold_for(service, m)
                vals[m] = round(v, 4)
                if v > thr:
                    status = "crit"
                elif v > (0.85 if m != "latency_p95_ms" else 0.66) * thr and status == "ok":
                    status = "warn"
                series = g.groupby("ts")[m].max().to_numpy(dtype=float)
                if 0.7 * thr < v <= thr and len(series) >= 10:
                    f = self._forecast_values(series, thr)
                    if f["eta_minutes"] is not None and f["eta_minutes"] < 60:
                        badges.append({"metric": m, "eta_minutes": f["eta_minutes"], "threshold": thr})
            out[service] = {"source": "sim", "at": str(latest["ts"].iloc[0]), **vals, "status": status, "forecast": badges}
        return out

    # ------------------------------------------------------------------ 8. tool specs
    def describe(self):
        """Short tool specs (name, description, typed parameters) for the Phase C agent."""
        text = {"detect_logs": "Find log anomalies in a time window.",
                "score_risk": "Score anomaly records with the risk model.",
                "metric_anomalies": "Find abnormal service metrics in a time window (simulated).",
                "forecast": "Minutes until a service metric reaches its limit (simulated).",
                "query_metrics": "List services or hosts whose metric passes a value (simulated).",
                "query_logs": "Fetch real log lines.",
                "health_snapshot": "Current status of every service (simulated).",
                "query_conditions": "Services or hosts matching metric conditions now or over a time range (simulated).",
                "service_detail": "All metrics, baseline bands, forecasts, logs and neighbours of one service (simulated).",
                "infra_health": "Real BGL hardware status per rack or midplane."}
        specs = []
        for name, desc in text.items():
            params = []
            for p in inspect.signature(getattr(self, name)).parameters.values():
                ann = p.annotation if p.annotation is not inspect._empty else "datetime"
                params.append({"name": p.name, "type": getattr(ann, "__name__", str(ann)),
                               "required": p.default is inspect._empty,
                               **({} if p.default is inspect._empty else {"default": p.default})})
            specs.append({"name": name, "description": desc, "parameters": params})
        return specs

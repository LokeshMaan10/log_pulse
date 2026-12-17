"""Replay engine: a simulated clock that walks through the logs and SIMULATED telemetry, tick by tick.

    python -m src.replay.engine --start "2005-11-15 18:00" --end "2005-11-15 21:00" --precompute [--replay-id demo3]

Every model call is made for [.., now) only, where now is the end of the current tick.
"""
import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.incidents.correlator import SEV, Correlator, normalise  # noqa: E402
from src.incidents.explain import build_explanation  # noqa: E402
from src.incidents.store import IncidentStore  # noqa: E402
from src.serving.model_service import SIM_METRICS, ModelService  # noqa: E402

MAX_SCORED_PER_TICK = 20


@dataclass
class TickResult:
    now: pd.Timestamp
    new_anomalies: list = field(default_factory=list)
    opened: list = field(default_factory=list)
    updated: list = field(default_factory=list)
    closed: list = field(default_factory=list)
    health_snapshot: dict = field(default_factory=dict)
    forecasts: list = field(default_factory=list)
    seconds: float = 0.0


class ReplayEngine:
    def __init__(self, start, end, tick_min: int = 5, sources=("bgl", "sim"), replay_id: str | None = None,
                 ms: ModelService | None = None, store: IncidentStore | None = None, persist: bool = True):
        self.start = pd.Timestamp(start).floor(f"{tick_min}min")
        self.end = pd.Timestamp(end).ceil(f"{tick_min}min")
        self.tick = pd.Timedelta(minutes=tick_min)
        self.tick_min = tick_min
        self.sources = tuple(sources)
        self.replay_id = replay_id or f"r{self.start:%m%d%H%M}"
        self.ms = ms or ModelService()
        self.store = (store or IncidentStore()) if persist else None
        self.service_midplanes = self.ms.service_map["midplanes"]
        self.reset()

    # ------------------------------------------------------------------ control
    def reset(self):
        self.now = self.start
        self.correlator = Correlator(lambda tid, start, end: self.ms.hosts_for(tid, start, self._guard("hosts_for", end)))
        self.active = {}            # (kind, key) -> anomaly still being extended
        self.warnings = {}          # (service, metric) -> first and latest forecast
        self.tick_seconds = []
        self.calls = []             # (method, end passed to the model, now at the time)
        if self.store:
            self.store.start_replay(self.replay_id, self.start, self.end, self.tick_min)

    def seek(self, ts):
        """Restart the replay from a new time (nothing before it is remembered)."""
        self.start = pd.Timestamp(ts).floor(f"{self.tick_min}min")
        self.reset()

    def run(self, until=None, on_tick=None):
        until = pd.Timestamp(until) if until else self.end
        results = []
        while self.now < min(until, self.end):
            r = self.step()
            results.append(r)
            if on_tick:
                on_tick(r)
        return results

    def _guard(self, method, end):
        assert pd.Timestamp(end) <= self.now, f"{method} asked for data up to {end} at time {self.now}"
        self.calls.append((method, pd.Timestamp(end), self.now))
        return end

    # ------------------------------------------------------------------ one tick
    def _logs(self):
        now = self.now
        recs = self.ms.detect_logs(now - self.tick, self._guard("detect_logs", now), "5min")
        if now.minute == 0:
            hourly = self.ms.detect_logs(now - pd.Timedelta(hours=1), self._guard("detect_logs 1h", now), "1h")
            # the hourly pass only adds what the 5-minute pass did not already see in that hour
            seen = {a["template_id"] for key, a in self.active.items()
                    if key[0] == "log" and pd.Timestamp(a["end"]) > now - pd.Timedelta(hours=1)}
            recs += [r for r in hourly if r["source"] == "bgl" and r["type"] != "benign_burst" and
                     (r["type"] == "multi_host_failure" or set(r["detectors"]) & {"D1_spike", "D3_iforest"})
                     and r["top_templates"][0]["template_id"] not in seen]
        recs = [r for r in recs if r["source"] in self.sources]
        bgl = sorted((r for r in recs if r["source"] == "bgl" and r["type"] != "benign_burst"),
                     key=lambda r: -r["affected"]["n_hosts"])[:MAX_SCORED_PER_TICK]
        scored = {r["id"]: r for r in self.ms.score_risk(bgl)}
        out = []
        for r in recs:
            a = normalise(scored.get(r["id"], r), self.service_midplanes)
            key = ("log", a["scope"], a["template_id"])
            prev = self.active.get(key)
            if prev and pd.Timestamp(a["start"]) - pd.Timestamp(prev["end"]) <= pd.Timedelta(minutes=10) and prev["benign"] == a["benign"]:
                prev["end"] = max(prev["end"], a["end"], key=pd.Timestamp)
                prev["count"] = max(prev["count"], a["count"])
                if a["source"] == "bgl":          # distinct hosts over the whole span seen so far
                    hw = self.ms.hosts_for(prev["template_id"], prev["start"], self._guard("hosts_for", min(pd.Timestamp(prev["end"]), self.now)), prev["scope"])
                    prev.update(hw)
                prev["severity"] = max(prev["severity"], a["severity"], key=SEV.get)
                if a["risk"] is not None and (prev["risk"] is None or a["risk"] > prev["risk"]):
                    prev["risk"], prev["risk_features"] = a["risk"], a["risk_features"]
                out.append(prev)
            else:
                self.active[key] = a
                out.append(a)
        return out

    def _metrics(self):
        if "sim" not in self.sources:
            return []
        now = self.now
        recs = self.ms.metric_anomalies(now - pd.Timedelta(minutes=60), self._guard("metric_anomalies", now))
        out = []
        for r in recs:
            key = ("metric", r["service"], r["metric"])
            prev = self.active.get(key)
            if prev and pd.Timestamp(r["start"]) <= pd.Timestamp(prev["end"]) + pd.Timedelta(minutes=5):
                if pd.Timestamp(r["end"]) > pd.Timestamp(prev["end"]):
                    prev.update(end=r["end"], peak=max(prev["peak"], r["peak"]), z=max(prev["z"], r["z"]),
                                breached=prev["breached"] or r["breached"])
                    prev["first_breach"] = prev.get("first_breach") or r.get("first_breach")
                    prev["severity"] = "Low" if prev["benign"] else "High" if prev["breached"] else "Medium"
                    prev["benign"] = prev["benign"] and r["benign_load"]
                    out.append(prev)
            else:
                onset = self.ms.onset(r["service"], r["metric"], r["start"], self._guard("onset", now))
                a = normalise(r, self.service_midplanes, onset)
                self.active[key] = a
                out.append(a)
        return out

    def _forecasts(self, health):
        out = []
        for service, h in health.items():
            if h["status"] == "ok" and not h["forecast"]:
                continue
            for metric in SIM_METRICS:
                if metric in h and metric != "error_rate":
                    from src.common import config
                    thr = config.threshold_for(service, metric)
                    if 0.7 * thr < h[metric] <= thr:
                        f = self.ms.forecast(service, metric, self._guard("forecast", self.now))
                        if f["eta_minutes"] is not None and f["eta_minutes"] <= 240 and not (
                                metric == "cpu_pct" and self.ms.load_driven(service, self._guard("load_driven", self.now))):
                            out.append(f)
        return out

    def step(self) -> TickResult:
        t0 = time.time()
        self.now = self.now + self.tick
        anomalies = self._logs() + self._metrics()
        health = self.ms.health_snapshot(self._guard("health_snapshot", self.now)) if "sim" in self.sources else {}
        forecasts = self._forecasts(health)
        opened, updated, closed = self.correlator.update(self.now, anomalies, forecasts)
        for f in forecasts:                      # remember the first and the latest warning per service and metric
            key = (f["service"], f["metric"])
            warned = self.warnings.get(key)
            if not warned or self.now - pd.Timestamp(warned["latest"]["made_at"]) > pd.Timedelta(minutes=30):
                self.warnings[key] = warned = {"first": {
                    "made_at": str(self.now), "eta_min": f["eta_minutes"], "threshold": f["threshold"], "service": f["service"],
                    "metric": f["metric"], "predicted_breach_at": str(self.now + pd.Timedelta(minutes=round(f["eta_minutes"])))}}
            warned["latest"] = {**f, "made_at": str(self.now)}
        changed = sorted(set(opened + updated + closed))
        for iid in changed:
            inc = self.correlator.incidents[iid]
            mine = {k: v for k, v in self.warnings.items() if k[0] in inc["services"]}
            inc.setdefault("warnings", {}).update({k: v for k, v in mine.items() if k not in inc["warnings"]})
            for k, v in mine.items():
                inc["warnings"][k]["latest"] = v["latest"]
            if inc["status"] == "closed":                 # keep the explanation as it stood while the incident was live
                if inc["explanation"]:
                    inc["explanation"]["when"].update(status="closed", as_of=str(self.now))
            elif inc["severity"] in ("High", "Medium") or inc["explanation"]:
                inc["explanation"] = build_explanation(inc, self.ms, self._guard("explain", self.now))
        if self.store:
            self.store.add_anomalies(self.replay_id, anomalies)
            for iid in changed:
                self.store.upsert_incident(self.replay_id, self.correlator.incidents[iid], self.now)
            self.store.add_forecasts(self.replay_id, self.now, forecasts)
        seconds = time.time() - t0
        self.tick_seconds.append(seconds)
        return TickResult(self.now, anomalies, opened, updated, closed, health, forecasts, round(seconds, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--tick", type=int, default=5)
    ap.add_argument("--replay-id")
    ap.add_argument("--precompute", action="store_true", help="write the whole replay to the incident store")
    a = ap.parse_args()
    engine = ReplayEngine(a.start, a.end, a.tick, replay_id=a.replay_id, persist=a.precompute)

    def show(r):
        for iid in r.opened:
            inc = engine.correlator.incidents[iid]
            print(f"{r.now:%m-%d %H:%M}  OPEN  {iid} {inc['severity']:6} {inc['title']}")

    engine.run(on_tick=show)
    s = pd.Series(engine.tick_seconds)
    print(f"replay {engine.replay_id}: {len(s)} ticks, median {s.median():.2f} s, p95 {s.quantile(.95):.2f} s, "
          f"{len(engine.correlator.incidents)} incidents" + (" (stored)" if a.precompute else ""))


if __name__ == "__main__":
    main()

"""SIMULATED service telemetry and service logs (source="sim") with injected failure scenarios.

    python src/sim/telemetry.py

Outputs: data/processed/metrics_sim.parquet, events_sim.parquet, the scenario ground-truth file,
outputs/sim/sim_report.json, outputs/sim/plots/<type>.png

The scenario list and the BGL episode list are ground truth: this module writes the first and reads the second
(to place scenarios away from large episodes and to add symptoms to 10 real TEST episodes). Nothing in detection,
forecasting or serving reads either one.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config  # noqa: E402
from src.common.schema import EVENT_SCHEMA  # noqa: E402
from src.detect.common import Paths, read_json  # noqa: E402
from src.detect.evaluate import load_episodes  # noqa: E402
from src.explore.taxonomy import classify  # noqa: E402
from src.sim import service_map as sm  # noqa: E402

METRICS = ["cpu_pct", "mem_pct", "latency_p95_ms", "error_rate", "req_rate", "queue_depth", "db_conn_used_pct"]
REQ_BASE = {"gateway": 900, "auth": 300, "order": 420, "payment": 180, "db": 1100, "queue": 250, "worker": 240}
CPU_BASE = {"gateway": 32, "auth": 28, "order": 40, "payment": 36, "db": 45, "queue": 22, "worker": 48}
TYPES = ["memory_leak", "db_pool_exhaustion", "queue_backlog", "cpu_saturation", "benign_burst"]
ROOT = {"memory_leak": "order", "db_pool_exhaustion": "db", "queue_backlog": "queue", "cpu_saturation": "payment",
        "benign_burst": None}
AFFECTED = {"memory_leak": ["order", "gateway"], "db_pool_exhaustion": ["db", "order", "auth", "gateway"],
            "queue_backlog": ["queue", "worker", "order"], "cpu_saturation": ["payment"], "benign_burst": ["gateway"]}
PER_PERIOD = 3                      # instances of each type in TRAIN and in TEST
LINKED_EPISODES = 10


def ar1(rng, n, phi, sigma):
    return lfilter([1.0], [1.0, -phi], rng.normal(0, sigma * np.sqrt(1 - phi * phi), n))


def baseline(rng, grid):
    """Normal behaviour: dict[service][metric] -> float32 array (hosts, minutes)."""
    n = len(grid)
    minute = (grid.hour * 60 + grid.minute).to_numpy()
    daily = 1 + 0.30 * np.sin(2 * np.pi * (minute - 540) / 1440)
    weekly = np.where(grid.day_of_week.to_numpy() >= 5, 0.78, 1.0)
    season = daily * weekly
    out = {}
    for s in sm.SERVICES:
        d = {m: np.full((sm.HOSTS_PER_SERVICE, n), np.nan, dtype=np.float32) for m in METRICS}
        for h in range(sm.HOSTS_PER_SERVICE):
            load = season * (1 + ar1(rng, n, 0.9, 0.05))
            d["req_rate"][h] = REQ_BASE[s] / sm.HOSTS_PER_SERVICE * load
            d["cpu_pct"][h] = np.clip(CPU_BASE[s] * (0.45 + 0.55 * load) + ar1(rng, n, 0.8, 2.5), 3, 74)
            period = int(rng.integers(150, 240))
            saw = ((np.arange(n) + rng.integers(0, period)) % period) / period       # climbs, then a GC dip
            d["mem_pct"][h] = np.clip(51 + 9 * saw + ar1(rng, n, 0.9, 1.2), 30, 72)
            d["latency_p95_ms"][h] = config.SERVICE_LATENCY_BASE_MS[s] * np.exp(ar1(rng, n, 0.7, 0.12))
            d["error_rate"][h] = np.clip(0.0045 + ar1(rng, n, 0.8, 0.0012), 0.002, 0.008)
            if s == "queue":
                d["queue_depth"][h] = np.clip(110 * load + ar1(rng, n, 0.9, 20), 5, 400)
            if s == "db":
                d["db_conn_used_pct"][h] = np.clip(32 + 14 * load + ar1(rng, n, 0.9, 3), 5, 72)
        out[s] = d
    return out


def ramp(a, b, n):
    return np.linspace(a, b, max(n, 1), dtype=np.float32)


def put(data, service, metric, lo, values, rng, noise=0.0, mode="set"):
    """Write a profile into every host of a service starting at minute index lo."""
    n = len(values)
    for h in range(sm.HOSTS_PER_SERVICE):
        v = values * (1 + rng.normal(0, noise, n)) if noise else values
        seg = data[service][metric][h, lo:lo + n]
        v = v[:len(seg)]
        data[service][metric][h, lo:lo + n] = seg * v if mode == "mul" else (np.maximum(seg, v) if mode == "max" else v)


def inject(data, kind, lo, rng):
    """Apply one scenario starting at minute index lo. Returns (failure offset, end offset, log events)."""
    lat = config.SERVICE_LATENCY_BASE_MS
    ev = []                                   # (offset, service, level, template, args)
    if kind == "memory_leak":
        dur = int(rng.integers(90, 151))
        put(data, "order", "mem_pct", lo, ramp(55, 97, dur), rng, 0.004)
        put(data, "order", "latency_p95_ms", lo + dur - 30, ramp(1.1, 4.2, 30), rng, 0.04, "mul")
        out_len = int(rng.integers(10, 16))
        put(data, "order", "mem_pct", lo + dur, ramp(38, 55, out_len), rng, 0.01)
        put(data, "order", "error_rate", lo + dur, np.full(out_len, 0.45, np.float32), rng, 0.05)
        put(data, "gateway", "error_rate", lo + dur, np.full(out_len, 0.22, np.float32), rng, 0.05)
        for k in range(int(dur * 0.45), dur, 6):
            ev.append((k, "order", "WARNING", "GC pause <NUM> ms", [int(200 + 8 * k)]))
        ev.append((dur, "order", "ERROR", "OutOfMemoryError: heap exhausted, restarting", []))
        ev += [(dur + k, "gateway", "ERROR", "request timeout calling order", []) for k in range(0, out_len, 2)]
        return dur, dur + out_len, ev
    if kind == "db_pool_exhaustion":
        climb = int(rng.integers(30, 46))
        hold = int(rng.integers(10, 16))
        put(data, "db", "db_conn_used_pct", lo, np.concatenate([ramp(45, 99, climb), np.full(hold, 100, np.float32)]),
            rng, 0.005)
        put(data, "db", "latency_p95_ms", lo + climb - 6, np.concatenate([ramp(1.2, 5, 6), np.full(hold, 5, np.float32)]),
            rng, 0.05, "mul")
        for s, e in (("order", 0.18), ("auth", 0.16), ("gateway", 0.27)):
            put(data, s, "error_rate", lo + climb, np.full(hold, e, np.float32), rng, 0.05)
        put(data, "order", "latency_p95_ms", lo + climb - 2, np.full(hold + 2, 3.6, np.float32), rng, 0.05, "mul")
        ev += [(k, "db", "ERROR", "connection pool exhausted (<NUM>/<NUM>)", [100, 100]) for k in range(climb - 4, climb + hold, 2)]
        ev += [(climb + k, s, "ERROR", "request timeout calling db", []) for k in range(0, hold, 2) for s in ("order", "auth")]
        return climb, climb + hold, ev
    if kind == "queue_backlog":
        grow = int(rng.integers(40, 61))
        hold = 15
        put(data, "queue", "queue_depth", lo, np.concatenate([ramp(120, 6000, grow), np.full(hold, 6000, np.float32)]), rng, 0.02)
        put(data, "worker", "cpu_pct", lo + grow // 3, np.concatenate([ramp(55, 98, grow - grow // 3), np.full(hold, 98, np.float32)]),
            rng, 0.006)
        put(data, "order", "latency_p95_ms", lo + grow - 10, np.concatenate([ramp(1.3, 3.8, 10), np.full(hold, 3.8, np.float32)]),
            rng, 0.04, "mul")
        ev += [(k, "queue", "WARNING", "queue lag <NUM> s", [int(k * 3)]) for k in range(grow // 3, grow + hold, 4)]
        ev += [(grow + k, "order", "ERROR", "request timeout calling queue", []) for k in range(0, hold, 3)]
        return grow, grow + hold, ev
    if kind == "cpu_saturation":
        up, hold = 30, 40
        put(data, "payment", "cpu_pct", lo, np.concatenate([ramp(40, 95, up), np.full(hold, 95, np.float32)]), rng, 0.008)
        put(data, "payment", "latency_p95_ms", lo + up - 8, np.concatenate([ramp(1.2, 3.8, 8), np.full(hold, 3.8, np.float32)]),
            rng, 0.04, "mul")
        put(data, "payment", "error_rate", lo + up, np.full(hold, 0.09, np.float32), rng, 0.06)
        ev += [(up + k, "order", "ERROR", "request timeout calling payment", []) for k in range(0, hold, 4)]
        return up, up + hold, ev
    # benign burst: 3x traffic, proportional CPU below the threshold, errors and latency untouched
    dur = int(rng.integers(30, 61))
    for h in range(sm.HOSTS_PER_SERVICE):
        data["gateway"]["req_rate"][h, lo:lo + dur] *= 3.0
        seg = data["gateway"]["cpu_pct"][h, lo:lo + dur]
        data["gateway"]["cpu_pct"][h, lo:lo + dur] = np.minimum(seg * 1.9, 74)
    return None, dur, []


def place(rng, grid, split, blocked):
    """Random start indexes with no large episode within 6 h and 12 h between scenarios."""
    n = len(grid)
    cut = int(np.searchsorted(grid.values, np.datetime64(split)))
    taken, plan = blocked.copy(), []
    for period, lo, hi in (("TRAIN", 9 * 1440, cut - 400), ("TEST", cut + 1440, n - 400)):
        for _ in range(PER_PERIOD):
            for kind in TYPES:
                for _try in range(20000):
                    i = int(rng.integers(lo, hi))
                    if not taken[i - 360:i + 540].any():
                        break
                else:
                    raise RuntimeError("no free slot for a scenario")
                taken[i - 720:i + 720] = True
                plan.append((i, kind, period))
    return sorted(plan), taken


def noisy(data, services, lo, hi, rng, factor):
    """Multiply the normal noise of some services' metrics by about `factor` inside [lo, hi)."""
    extra = np.sqrt(max(factor ** 2 - 1, 0))
    n = hi - lo
    for s in services:
        for h in range(sm.HOSTS_PER_SERVICE):
            data[s]["cpu_pct"][h, lo:hi] += (ar1(rng, n, 0.8, 2.5) * extra).astype(np.float32)
            data[s]["mem_pct"][h, lo:hi] += (ar1(rng, n, 0.9, 1.2) * extra).astype(np.float32)
            data[s]["latency_p95_ms"][h, lo:hi] *= np.exp(ar1(rng, n, 0.7, 0.12) * extra).astype(np.float32)
            data[s]["error_rate"][h, lo:hi] = np.clip(data[s]["error_rate"][h, lo:hi] + ar1(rng, n, 0.8, 0.0012) * extra, 0.0005, None)


def slow_leak(data, lo, rng):
    dur = int(rng.integers(360, 481))
    put(data, "order", "mem_pct", lo, ramp(55, 97, dur), rng, 0.015)
    put(data, "order", "latency_p95_ms", lo + dur - 30, ramp(1.1, 4.2, 30), rng, 0.08, "mul")
    put(data, "order", "mem_pct", lo + dur, ramp(38, 55, 12), rng, 0.01)
    put(data, "order", "error_rate", lo + dur, np.full(12, 0.45, np.float32), rng, 0.08)
    put(data, "gateway", "error_rate", lo + dur, np.full(12, 0.22, np.float32), rng, 0.08)
    ev = [(k, "order", "WARNING", "GC pause <NUM> ms", [200 + 3 * k]) for k in range(dur // 2, dur, 12)]
    ev.append((dur, "order", "ERROR", "OutOfMemoryError: heap exhausted, restarting", []))
    ev += [(dur + k, "gateway", "ERROR", "request timeout calling order", []) for k in range(0, 12, 2)]
    return dur, dur + 12, ev


def near_threshold_burst(data, lo, rng):
    dur = int(rng.integers(35, 56))
    for h in range(sm.HOSTS_PER_SERVICE):
        data["gateway"]["req_rate"][h, lo:lo + dur] *= 3.0
        data["gateway"]["cpu_pct"][h, lo:lo + dur] = np.clip(77.5 + rng.normal(0, 0.7, dur), 76, 79)
    return None, dur, []


def hard_scenarios(data, grid, split, taken, scenarios, events, count):
    """Harder TEST variants. They use their own random stream, so the easy scenarios and normal data do not change."""
    rng = np.random.default_rng(config.SIM_SEED + 1)
    cut = int(np.searchsorted(grid.values, np.datetime64(split)))

    def slot(length):
        for _ in range(100000):
            i = int(rng.integers(cut + 1440, len(grid) - length - 400))
            if not taken[i - 360:i + length + 180].any():
                taken[i - 720:i + length + 360] = True
                return i
        raise RuntimeError("no free slot for a hard scenario")

    def record(tag, kind, i, fail, end, ev, note, group=None):
        events.extend((i, e) for e in ev)
        count[kind] = count.get(kind, 0) + 1
        firsts = [x for x in (breaches(data, s, i, i + end + 1) for s in AFFECTED[kind]) if x is not None]
        scenarios.append({"id": f"H-{tag}", "type": kind, "source": "sim", "root_service": ROOT[kind],
                          "affected_services": AFFECTED[kind], "precursor_start": str(grid[i]),
                          "first_breach_time": str(grid[min(firsts)]) if firsts and kind != "benign_burst" else None,
                          "failure_time": str(grid[i + fail]) if fail is not None else None, "end": str(grid[i + end]),
                          "benign": kind == "benign_burst", "period": "TEST", "difficulty": "hard", "note": note,
                          "group": group})

    i = slot(500)
    fail, end, ev = slow_leak(data, i, rng)
    record("SLOWLEAK", "memory_leak", i, fail, end, ev, "6-8 h noisy ramp")

    i = slot(120)
    fail, end, ev = inject(data, "db_pool_exhaustion", i, rng)
    for h in range(sm.HOSTS_PER_SERVICE):             # benign traffic burst on gateway during the db problem
        data["gateway"]["req_rate"][h, i + 5:i + 50] *= 3.0
        data["gateway"]["cpu_pct"][h, i + 5:i + 50] = np.minimum(data["gateway"]["cpu_pct"][h, i + 5:i + 50] * 1.9, 74)
    record("DBBURST", "db_pool_exhaustion", i, fail, end, ev, "overlaps a benign traffic burst")

    i = slot(90)
    fail, end, ev = near_threshold_burst(data, i, rng)
    assert all(breaches(data, s, i, i + end) is None for s in sm.SERVICES), "near-threshold burst breached"
    record("NEARBURST", "benign_burst", i, fail, end, ev, "benign, cpu peaks 76-79%")

    i = slot(140)
    fail, end, ev = inject(data, "cpu_saturation", i, rng)
    record("SIM-CPU", "cpu_saturation", i, fail, end, ev, "simultaneous with a queue backlog", "simultaneous")
    fail, end, ev = inject(data, "queue_backlog", i + 5, rng)
    record("SIM-QUEUE", "queue_backlog", i + 5, fail, end, ev, "simultaneous with a cpu saturation", "simultaneous")

    i = slot(140)
    noisy(data, ["payment", "order"], i - 120, i + 120, rng, 2.0)
    fail, end, ev = inject(data, "cpu_saturation", i, rng)
    record("NOISY", "cpu_saturation", i, fail, end, ev, "2x normal noise")


def breaches(data, service, lo, hi):
    """First minute index in [lo, hi) where any host of the service breaches any threshold, or None."""
    first = None
    for m in METRICS:
        thr = config.threshold_for(service, m)
        if thr is None:
            continue
        a = data[service][m][:, lo:hi]
        idx = np.flatnonzero((np.nan_to_num(a, nan=-1) > thr).any(axis=0))
        if len(idx):
            first = lo + idx[0] if first is None else min(first, lo + idx[0])
    return first


def write_metrics(data, grid):
    schema = pa.schema([("ts", pa.timestamp("us")), ("source", pa.string()), ("service", pa.string()), ("host", pa.string())]
                       + [(m, pa.float32()) for m in METRICS])
    names = [h for s in sm.SERVICES for h in sm.hosts(s)]
    svc = [s for s in sm.SERVICES for _ in sm.hosts(s)]
    step, rows = 15 * 1440, 0
    with pq.ParquetWriter(config.METRICS_SIM, schema, compression="zstd") as w:
        for lo in range(0, len(grid), step):
            g = grid[lo:lo + step]
            k = len(g)
            cols = {"ts": np.repeat(g.values.astype("datetime64[us]"), len(names)), "source": np.full(k * len(names), "sim"),
                    "service": np.tile(np.array(svc), k), "host": np.tile(np.array(names), k)}
            for m in METRICS:
                block = np.vstack([data[s][m][:, lo:lo + k] for s in sm.SERVICES])   # (21, k)
                cols[m] = block.T.ravel()
            df = pd.DataFrame(cols)
            w.write_table(pa.Table.from_pandas(df, schema=schema, preserve_index=False))
            rows += len(df)
    return rows


def write_events(rng, grid, scenario_events):
    """Routine INFO noise (one line per service every 5 minutes) plus scenario log lines."""
    templates = {}
    ts, service, level, tmpl, msg = [], [], [], [], []
    noise = ["health check ok in <NUM> ms", "processed <NUM> requests", "config refresh completed"]
    slots = np.arange(0, len(grid), 5)
    for s in sm.SERVICES:
        pick = rng.integers(0, len(noise), len(slots))
        val = rng.integers(1, 500, len(slots))
        offset = rng.integers(0, 5 * 60, len(slots))
        t = grid.values[slots] + offset.astype("timedelta64[s]")
        ts.append(t)
        service += [s] * len(slots)
        level += ["INFO"] * len(slots)
        tmpl += [noise[p] for p in pick]
        msg += [noise[p].replace("<NUM>", str(v)) for p, v in zip(pick, val)]
    rows_t = []
    for base, (off, s, lv, tm, args) in scenario_events:
        rows_t.append(grid.values[base + off] + np.timedelta64(int(rng.integers(0, 60)), "s"))
        service.append(s)
        level.append(lv)
        tmpl.append(tm)
        text = tm
        for a in args:
            text = text.replace("<NUM>", str(a), 1)
        msg.append(text)
    ts.append(np.array(rows_t, dtype=grid.values.dtype))
    for t in tmpl:
        templates.setdefault(t, 100000 + len(templates))
    df = pd.DataFrame({"ts": np.concatenate(ts).astype("datetime64[us]"), "source": "sim", "service": service,
                       "level": level, "template": tmpl, "message": msg})
    df["host"] = [f"{s}-{i}" for s, i in zip(df["service"], rng.integers(1, sm.HOSTS_PER_SERVICE + 1, len(df)))]
    df["template_id"] = df["template"].map(templates).astype("int32")
    df["is_error"] = df["level"] == "ERROR"
    df["event_type"] = classify(df["level"], df["message"], df["is_error"])
    for c in ("label", "is_anomalous", "block_ids", "request_id", "instance_id"):
        df[c] = None
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    df["line_id"] = np.arange(1, len(df) + 1, dtype="int64")
    schema = EVENT_SCHEMA.append(pa.field("line_id", pa.int64()))
    pq.write_table(pa.Table.from_pandas(df[[f.name for f in schema]], schema=schema, preserve_index=False),
                   config.EVENTS_SIM, compression="zstd")
    return len(df), len(templates)


def plots(data, grid, scenarios):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = {"memory_leak": [("order", "mem_pct"), ("order", "latency_p95_ms"), ("gateway", "error_rate")],
            "db_pool_exhaustion": [("db", "db_conn_used_pct"), ("db", "latency_p95_ms"), ("gateway", "error_rate")],
            "queue_backlog": [("queue", "queue_depth"), ("worker", "cpu_pct"), ("order", "latency_p95_ms")],
            "cpu_saturation": [("payment", "cpu_pct"), ("payment", "latency_p95_ms"), ("payment", "error_rate")],
            "benign_burst": [("gateway", "req_rate"), ("gateway", "cpu_pct"), ("gateway", "error_rate")]}
    out = config.OUT / "sim" / "plots"
    out.mkdir(parents=True, exist_ok=True)
    for kind, panels in show.items():
        sc = [s for s in scenarios if s["type"] == kind and s["period"] == "TEST"][0]
        i0 = int(np.searchsorted(grid.values, np.datetime64(sc["precursor_start"]))) - 60
        i1 = int(np.searchsorted(grid.values, np.datetime64(sc["end"]))) + 60
        fig, ax = plt.subplots(len(panels), 1, figsize=(9, 6), sharex=True)
        for a, (s, m) in zip(ax, panels):
            a.plot(grid[i0:i1], data[s][m][:, i0:i1].mean(axis=0))
            thr = config.threshold_for(s, m)
            if thr is not None:
                a.axhline(thr, color="red", ls="--", lw=0.8)
            a.set_ylabel(f"{s}\n{m}", fontsize=8)
            for key, color in (("precursor_start", "grey"), ("failure_time", "black")):
                if sc.get(key):
                    a.axvline(pd.Timestamp(sc[key]), color=color, lw=0.8)
        fig.suptitle(f"SIMULATED: {kind} ({sc['id']}, {sc['period']}). Red = alert threshold")
        fig.tight_layout()
        fig.savefig(out / f"{kind}.png", dpi=100)
        plt.close(fig)


def main():
    config.ensure_dirs()
    sm.build()
    rng = np.random.default_rng(config.SIM_SEED)
    p = Paths()
    meta = read_json(p.meta)
    split = pd.Timestamp(meta["split"])
    t0, t1 = pd.Timestamp(meta["start"]).floor("min"), pd.Timestamp(meta["end"]).ceil("min")
    grid = pd.date_range(t0, t1, freq="min")
    data = baseline(rng, grid)

    eps = load_episodes(p, meta)                       # ground truth: placement and symptom linking only
    m2s = sm.midplane_to_service()
    linked = eps[(eps["start"] >= split) & eps["primary_midplane"].isin(list(m2s))]
    linked = linked.sort_values("n_lines", ascending=False).head(LINKED_EPISODES)

    blocked = np.zeros(len(grid), dtype=bool)
    for r in eps[eps["n_lines"] >= 100].itertuples():
        a, b = np.searchsorted(grid.values, [np.datetime64(r.start, "us"), np.datetime64(r.end, "us")])
        blocked[max(0, a - 30):b + 30] = True

    links = []
    for r in linked.itertuples():
        s = m2s[r.primary_midplane]
        lo = int(np.searchsorted(grid.values, np.datetime64(r.start.floor("min"), "us")))
        dur = max(5, int(np.ceil(r.duration_s / 60)))
        put(data, s, "error_rate", lo, np.full(dur, 0.12, np.float32), rng, 0.05, "max")
        put(data, s, "latency_p95_ms", lo, np.full(dur, 3.5, np.float32), rng, 0.04, "mul")
        blocked[lo - 360:lo + dur + 360] = True
        links.append({"episode_id": int(r.episode_id), "service": s, "midplane": r.primary_midplane,
                      "start": str(grid[lo]), "end": str(grid[min(lo + dur, len(grid) - 1)])})

    scenarios, events, count = [], [], {}
    plan, taken = place(rng, grid, split, blocked)
    for i, kind, period in plan:
        fail, end, ev = inject(data, kind, i, rng)
        events += [(i, e) for e in ev]
        count[kind] = count.get(kind, 0) + 1
        firsts = [breaches(data, s, i, i + end + 1) for s in AFFECTED[kind]]
        firsts = [x for x in firsts if x is not None]
        if kind == "benign_burst":
            assert all(breaches(data, s, i, i + end) is None for s in sm.SERVICES), "benign burst breached a threshold"
        else:
            assert firsts, f"{kind} never breached"
        scenarios.append({"id": f"{kind[:2].upper()}{count[kind]:02d}", "type": kind, "source": "sim",
                          "root_service": ROOT[kind], "affected_services": AFFECTED[kind],
                          "precursor_start": str(grid[i]),
                          "first_breach_time": str(grid[min(firsts)]) if firsts else None,
                          "failure_time": str(grid[i + fail]) if fail is not None else None,
                          "end": str(grid[i + end]), "benign": kind == "benign_burst", "period": period, "difficulty": "easy"})

    hard_scenarios(data, grid, split, taken, scenarios, events, count)
    rows = write_metrics(data, grid)
    n_events, n_templates = write_events(rng, grid, events)
    config.SCENARIOS_SIM.write_text(json.dumps(scenarios, indent=1), encoding="utf-8")

    summary = {}
    for s in sm.SERVICES:
        summary[s] = {m: {"median": round(float(np.nanmedian(data[s][m])), 4), "p99": round(float(np.nanpercentile(data[s][m], 99)), 4),
                          "max": round(float(np.nanmax(data[s][m])), 4)}
                      for m in METRICS if not np.isnan(data[s][m]).all()}
    out = config.OUT / "sim"
    out.mkdir(parents=True, exist_ok=True)
    (out / "sim_report.json").write_text(json.dumps({
        "source": "sim", "metric_rows": rows, "minutes": len(grid), "event_rows": n_events, "event_templates": n_templates,
        "split": str(split), "per_service": summary, "linked_bgl_episodes": links,
        "benign_bursts_breach_any_threshold": False, "scenarios": scenarios}, indent=1), encoding="utf-8")
    plots(data, grid, scenarios)
    per = pd.DataFrame(scenarios).groupby(["type", "period"]).size().unstack(fill_value=0)
    print(f"metrics {rows:,} rows | events {n_events:,} | linked episodes {len(links)}\n{per.to_string()}")


if __name__ == "__main__":
    main()

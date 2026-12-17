"""Phase A checklist: local LLM, telemetry simulator, ModelService and its evaluation.

    python scripts/run_phase_a.py [--rebench] [--resim] [--reeval] [--check-only]
Existing outputs are reused unless a flag asks for a rerun. --check-only reads saved outputs and rebuilds nothing.
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.agent import llm  # noqa: E402
from src.common import config  # noqa: E402
from src.detect.common import Paths, read_json  # noqa: E402

MIN = pd.Timedelta(minutes=1)


def run(script, *args):
    r = subprocess.run([sys.executable, "-I", str(ROOT / script), *args], cwd=ROOT)
    if r.returncode:
        print(f"FAILED: {script}")


def leakage_free():
    """Detection, simulation and serving code must not name ground-truth columns or files.

    Allowed to use ground truth: the trainer (supervised.py), the evaluators, early_signals.py, and the simulator,
    which takes the episode list through evaluate.load_episodes only to place scenarios and add symptoms."""
    pattern = re.compile(r"""is_anomalous\b|\balert_lines\b|window_label|['"]label['"]|\.label\b|SELECT.*\blabel\b|scenarios_sim|SCENARIOS_SIM|episodes_bgl""")
    files = [ROOT / "src/detect" / n for n in ("common.py", "features.py", "detectors.py", "anomalies.py")]
    files += [f for f in (ROOT / "src/serving").glob("*.py") if not f.name.startswith("eval_")]
    files += list((ROOT / "src/sim").glob("*.py"))
    for folder in ("src/incidents", "src/replay", "src/agent", "app"):         # evaluators and the benchmark may read ground truth
        files += [f for f in (ROOT / folder).glob("*.py") if not f.name.startswith("eval_") and f.name != "llm_benchmark.py"]
    bad = []
    for f in files:
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#")[0]
            # the simulator writes the scenario file and sets the columns to null; both are not reads
            if f.parent.name == "sim" and ("SCENARIOS_SIM.write_text" in code or 'for c in ("label", "is_anomalous"' in code):
                continue
            if f.name == "common.py" and "self.episodes = " in code:      # path definition only
                continue
            if pattern.search(code):
                bad.append(f"{f.relative_to(ROOT)}:{i}: {line.strip()}")
    return bad


def snapshot(m, t):
    """Every method at cut-off t, as one comparable JSON string."""
    day = pd.Timedelta(days=1)
    logs5 = m.detect_logs(t - day, t, "5min")
    out = {"d5": logs5, "d1h": m.detect_logs(t - day, t, "1h"), "risk": m.score_risk([r for r in logs5 if r["source"] == "bgl"][:4]),
           "metric": m.metric_anomalies(t - day, t), "fc": [m.forecast("order", "mem", t), m.forecast("db", "db_conn", t)],
           "q": m.query_metrics("cpu", ">", 20, 15, t), "logs": m.query_logs(t - 10 * MIN, t, limit=200), "health": m.health_snapshot(t)}
    return json.dumps(out, sort_keys=True, default=str)


def add_future_rows(m, t):
    """Append absurd rows at and after t to every source the service reads."""
    ts = t.to_pydatetime()
    m.con.execute("""CREATE TABLE fake_metrics AS SELECT * REPLACE (ts + INTERVAL 1 HOUR AS ts, 99.0 AS cpu_pct, 99.0 AS mem_pct,
                     0.9 AS error_rate, 9999.0 AS latency_p95_ms) FROM metrics WHERE ts >= ? - INTERVAL 1 HOUR AND ts < ?""", [ts, ts])
    m.con.execute("INSERT INTO metrics SELECT * FROM fake_metrics")
    for name, path in (("bgl_events", m.p.events), ("sim_events", config.EVENTS_SIM)):
        m.con.execute(f"""CREATE TABLE fake_{name} AS SELECT * REPLACE (ts + INTERVAL 1 DAY AS ts, 'FATAL' AS level, true AS is_error)
                          FROM '{Path(path).as_posix()}' WHERE ts >= ? - INTERVAL 1 DAY AND ts < ? LIMIT 20000""", [ts, ts])
        m.con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM '{Path(path).as_posix()}' UNION ALL SELECT * FROM fake_{name}")
    for key, df in m.tables.items():
        fake = df[(df["hour"] >= t.floor("h") - pd.Timedelta(hours=3)) & (df["hour"] < t.floor("h"))].copy()
        fake["hour"] = fake["hour"] + pd.Timedelta(hours=3)
        for c in [c for c in ("log_count", "error_count", "cnt", "err_cnt", "n_hosts_err") if c in fake]:
            fake[c] = 999999
        m.tables[key] = pd.concat([df, fake], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    for f in ("--rebench", "--resim", "--reeval", "--check-only"):
        ap.add_argument(f, action="store_true")
    a = ap.parse_args()
    out = config.OUT
    if not a.check_only:                         # --check-only never rebuilds anything: it reads the saved outputs
        if a.resim or not config.METRICS_SIM.exists():
            run("src/sim/telemetry.py")
        gb_files = [config.MODELS_DIR / f"gb_{k}.joblib" for k in ("all", "midplane")]
        if not all(f.exists() for f in gb_files):
            from src.detect.supervised import save_models
            save_models()
        if a.reeval or a.resim or not (out / "serving" / "eval_phase_a.json").exists():
            run("src/serving/eval_phase_a.py")
        if (a.rebench or not (out / "agent" / "llm_benchmark.json").exists()) and llm.installed_models():
            run("src/agent/llm_benchmark.py")

    checks = []
    bench = read_json(out / "agent" / "llm_benchmark.json")
    chosen = bench.get("chosen")
    row = next((r for r in bench.get("models", []) if r["model"] == chosen), {})
    h = llm.health(chosen) if chosen else {"up": llm.server_up(), "gpu_offload_pct": None}
    checks += [("Ollama server up", h["up"], ""),
               ("chosen model fully on GPU", bool(chosen) and (h["gpu_offload_pct"] or 0) >= 99, f"{h['gpu_offload_pct']}% offload"),
               ("decision rule met (>= 11/14, median <= 4 s)", bool(chosen), f"{chosen}: {row.get('tool_accuracy')}/14, {row.get('median_turn_s')} s"),
               ("no thinking leakage", bool(row) and row.get("thinking_leaks") == 0, str(row.get("thinking_leaks")))]

    scen = json.loads(config.SCENARIOS_SIM.read_text()) if config.SCENARIOS_SIM.exists() else []
    sim = read_json(out / "sim" / "sim_report.json")
    checks += [("simulator outputs exist", config.METRICS_SIM.exists() and config.EVENTS_SIM.exists() and bool(scen), f"{len(scen)} scenarios"),
               ("benign bursts never breach", sim.get("benign_bursts_breach_any_threshold") is False, "")]

    from src.serving.model_service import ModelService
    m = ModelService()
    checks.append(("ModelService loads every artifact", True, ""))
    t = pd.Timestamp("2005-11-15 19:30")
    day = pd.Timedelta(days=1)
    logs = m.detect_logs(t - day, t, "5min")
    bgl = [r for r in logs if r["source"] == "bgl"][:3]
    m.score_risk(bgl)                                                     # warm-up (builds the SHAP explainer)
    calls = {"detect_logs 5min": lambda: m.detect_logs(t - day, t, "5min"), "detect_logs 1h": lambda: m.detect_logs(t - day, t, "1h"),
             "score_risk": lambda: m.score_risk(bgl), "metric_anomalies": lambda: m.metric_anomalies(t - day, t),
             "forecast": lambda: m.forecast("order", "mem", t), "query_metrics": lambda: m.query_metrics("cpu", ">", 80, 15, t),
             "query_logs": lambda: m.query_logs(t - day, t), "health_snapshot": lambda: m.health_snapshot(t), "describe": m.describe}
    times = {}
    for name, f in calls.items():
        s = time.time()
        f()
        times[name] = round(time.time() - s, 2)
    checks.append(("every method < 5 s on a 1-day TEST window", max(times.values()) < 5, str(times)))
    scored = m.score_risk(bgl)
    checks.append(("GB model used live", all(r["risk"] is not None and r["risk_features"] for r in scored),
                   f"{[r['risk'] for r in scored]} via {scored[0]['risk_method']}"))

    ev = read_json(out / "serving" / "eval_phase_a.json")
    fc = ev["forecast"]
    lead = [r for r in fc if r["lead_before_breach_min"] is not None and r["lead_before_breach_min"] > 0]
    checks.append(("forecaster lead time > 0 on >= 75% of TEST precursor scenarios", len(lead) >= 0.75 * len(fc), f"{len(lead)}/{len(fc)}"))
    res = {r["method"]: r["median_alert_ready_min"] for r in ev["bgl_resolution"]}
    checks.append(("5-min D2 alert delay < hourly", res["D2 5-minute, all scopes"] < res["D2 hourly, all scopes"],
                   f"{res['D2 5-minute, all scopes']} vs {res['D2 hourly, all scopes']} min"))
    bad = leakage_free()
    checks.append(("leakage_free over detect, serving, sim", not bad, "; ".join(bad[:3])))
    before = snapshot(m, t)
    add_future_rows(m, t)
    checks.append(("no future data: identical outputs after appending later rows", snapshot(m, t) == before, f"cut-off {t}"))

    print("\nPHASE A CHECKLIST")
    for name, ok, note in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({note})" if note else ""))
    (out / "serving").mkdir(parents=True, exist_ok=True)
    (out / "serving" / "checklist_phase_a.json").write_text(
        json.dumps([{"check": n, "pass": bool(o), "note": s} for n, o, s in checks], indent=1), encoding="utf-8")
    print(f"{sum(bool(o) for _, o, _ in checks)}/{len(checks)} passed")


if __name__ == "__main__":
    main()

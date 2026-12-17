"""Phase B checklist: incident store, runbook, correlator, explanations, replay engine and demo replays.

    python scripts/run_phase_b.py [--reeval]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
from run_phase_a import add_future_rows, leakage_free  # noqa: E402
from src.common import config  # noqa: E402
from src.detect.common import read_json  # noqa: E402
from src.incidents.explain import FIELDS, WHY_FIELDS  # noqa: E402
from src.incidents.runbook import load_runbook  # noqa: E402
from src.incidents.store import DB, SCHEMA, IncidentStore  # noqa: E402

OUT = config.OUT / "incidents"
DEMOS = ["demo1", "demo2", "demo3", "demo3b", "demo4"]


def fingerprint(engine):
    return json.dumps([{k: i.get(k) for k in ("incident_id", "opened_at", "closed_at", "severity", "risk", "title", "root_cause",
                                              "anomaly_ids", "explanation")}
                       for i in engine.correlator.incidents.values()], sort_keys=True, default=str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reeval", action="store_true")
    ap.add_argument("--check-only", action="store_true", help="read saved outputs only; never rebuild")
    a = ap.parse_args()
    if not a.check_only and (a.reeval or not (OUT / "eval_phase_b.json").exists()):
        subprocess.run([sys.executable, "-I", str(ROOT / "src/incidents/eval_phase_b.py")], cwd=ROOT, check=True)
    ev = read_json(OUT / "eval_phase_b.json")
    if not ev:
        print("[FAIL] eval_phase_b.json not found (run without --check-only to build it)")
        return
    checks = []

    store = IncidentStore(read_only=True)
    tables = {r[0] for r in store.con.execute("SHOW TABLES").fetchall()}
    checks.append(("incident store schema created", set(SCHEMA) <= tables, DB.name))
    checks.append(("runbook loads with >= 14 entries", len(load_runbook()) >= 14, f"{len(load_runbook())} entries"))

    easy = [r for r in ev["scenarios"] if r["difficulty"] == "easy"]
    ok = sum(r["root_ok"] for r in easy)
    checks.append(("root cause top-1 >= 80% on easy sim TEST", ok >= 0.8 * len(easy), f"{ok}/{len(easy)}"))
    benign = sum(r["benign_incidents"] for r in ev["benign"])
    checks.append(("benign bursts open no incident", benign == 0, f"{benign} incidents"))
    checks.append(("the two simultaneous failures are separate incidents", ev["simultaneous_separate"], ""))
    x = ev["a01577"]
    checks.append(("A01577 is one incident with a shared-cause hint",
                   x["incidents_with_the_message"] == 1 and bool(x["shared_hint"][0]), "; ".join(x["titles"])))

    rows = store.con.execute("SELECT explanation_json FROM incidents WHERE explanation_json <> 'null'").fetchall()
    exps = [json.loads(r[0]) for r in rows]
    shape = all(tuple(e) == FIELDS and tuple(e["why"]) == WHY_FIELDS and set(e["what_to_do"]) == {"actions", "verify_after"}
                and set(e["what_next"]) == {"first_warning", "forecasts", "follow_on"} for e in exps)
    checks.append(("explanations have exactly the required fields", bool(exps) and shape, f"{len(exps)} explanations"))
    con = duckdb.connect()
    files = {"bgl": (config.PROCESSED / "events_bgl.parquet").as_posix(), "sim": config.EVENTS_SIM.as_posix()}
    lines = [(x["source"], x["line_id"], x["message"]) for e in exps for x in e["why"]["evidence_lines"]]
    missing = 0
    for source, path in files.items():
        want = {(i, m) for s, i, m in lines if s == source}
        if want:
            found = set(con.execute(f"SELECT line_id, message FROM '{path}' WHERE line_id IN ({','.join(str(i) for i, _ in want)})").fetchall())
            missing += len(want - found)
    checks.append(("every evidence line exists in the event data", bool(lines) and missing == 0, f"{len(lines)} lines, {missing} missing"))

    stored = {r[0]: r[1] for r in store.con.execute(
        "SELECT replay_id, (SELECT count(*) FROM anomalies a WHERE a.replay_id = r.replay_id) FROM replays r").fetchall()}
    store.close()
    checks.append(("demo replays precomputed", all(d in stored for d in DEMOS), f"anomalies per replay {stored}"))
    t = ev["tick_runtime"]
    checks.append(("median tick < 1.5 s", t["median_s"] < 1.5, f"median {t['median_s']} s, p95 {t['p95_s']} s over {t['ticks']} ticks"))
    bad = leakage_free()
    checks.append(("leakage_free over detect, serving, sim, incidents, replay", not bad, "; ".join(bad[:3])))

    from src.replay.engine import ReplayEngine
    from src.serving.model_service import ModelService
    ms = ModelService()
    window = ("2005-11-15 18:00", "2005-11-15 19:30")
    first = ReplayEngine(*window, ms=ms, persist=False)
    first.run()
    add_future_rows(ms, first.end)
    second = ReplayEngine(*window, ms=ms, persist=False)
    second.run()
    guarded = all(end <= now for _, end, now in first.calls)
    checks.append(("replay engine never reads at or after now", guarded and fingerprint(first) == fingerprint(second),
                   f"{len(first.calls)} guarded calls; identical after appending later rows"))

    print("\nPHASE B CHECKLIST")
    for name, passed, note in checks:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f"  ({note})" if note else ""))
    (OUT / "checklist_phase_b.json").write_text(
        json.dumps([{"check": n, "pass": bool(p), "note": s} for n, p, s in checks], indent=1), encoding="utf-8")
    print(f"{sum(bool(p) for _, p, _ in checks)}/{len(checks)} passed")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()

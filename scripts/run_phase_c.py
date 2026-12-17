"""Phase C checklist: Phase B fixes, model benchmark, agent golden tests.

    python scripts/run_phase_c.py [--rerun]      # --rerun repeats the golden tests
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.agent import llm  # noqa: E402
from src.common import config  # noqa: E402
from src.detect.common import read_json  # noqa: E402
from src.incidents.store import IncidentStore  # noqa: E402

AGENT = config.OUT / "agent"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--check-only", action="store_true", help="read saved outputs only; never rerun the golden tests")
    a = ap.parse_args()
    if not a.check_only and (a.rerun or not (AGENT / "eval_agent.json").exists()):
        subprocess.run([sys.executable, "-I", str(ROOT / "src/agent/eval_agent.py")], cwd=ROOT, check=True)
    ev = read_json(AGENT / "eval_agent.json")
    if not ev:
        print("[FAIL] eval_agent.json not found (run without --check-only to build it)")
        return
    phase_b = read_json(config.OUT / "incidents" / "eval_phase_b.json")
    checks = []

    store = IncidentStore(read_only=True)
    rows = store.list_incidents(replay_id="demo3")
    exps = [r["explanation"] for r in rows if r["explanation"]]
    checks.append(("demo3 is pure REAL", bool(exps) and all(e["what"].startswith("[REAL]") and set(e["data_sources"]) == {"bgl"} for e in exps),
                   "; ".join(e["what"] for e in exps)))
    from src.incidents.explain import render_text
    first = next((render_text(r["explanation"]).split("\n")[0] for r in store.list_incidents(replay_id="demo1") if r["explanation"]), "")
    checks.append(("first-warning line leads demo1", first.startswith("FIRST WARNING"), first))
    store.close()
    pre = [r for r in phase_b.get("scenarios", [])]
    n = sum(bool(r.get("predicted_before_anomaly")) for r in pre)
    checks.append(("predicted state opens before the anomaly on >= 75% of sim TEST precursor scenarios", bool(pre) and n >= 0.75 * len(pre),
                   f"{n}/{len(pre)}"))

    bench = read_json(AGENT / "llm_benchmark.json")
    row = next((r for r in bench.get("models", []) if r["model"] == bench.get("chosen")), None)
    detail = row or (bench.get("models") or [{}])[0]
    checks.append(("model benchmark passes the rule", bool(row),
                   f"{detail.get('model')}: tools {detail.get('tool_accuracy')}/14, median {detail.get('median_turn_s')} s" if bench else "not run"))

    s = ev.get("summary", {}).get("llm")
    checks.append(("LLM mode: >= 16/20 golden questions", bool(s) and s["passed"] >= 16, f"{s['passed']}/{s['of']}" if s else "not run"))
    briefs = ev.get("briefings", {})
    llm_unsupported = (s or {}).get("unsupported_claims_in_final", 0) + sum(
        len(b["unsupported_in_final"]) for k, b in briefs.items() if k.startswith("llm:"))
    checks.append(("LLM mode: zero unsupported claims in final answers", bool(s) and llm_unsupported == 0, f"{llm_unsupported}"))
    checks.append(("LLM mode: median chat answer <= 10 s", bool(s) and s["median_s"] <= 10, f"{s['median_s']} s" if s else "not run"))
    f = ev.get("summary", {}).get("fallback")
    checks.append(("fallback mode: >= 14/20", bool(f) and f["passed"] >= 14, f"{f['passed']}/{f['of']}" if f else "not run"))
    mode = "llm" if s else "fallback"
    done = [d for d in ("demo1", "demo2", "demo3") if f"{mode}:{d}" in briefs and not briefs[f"{mode}:{d}"]["unsupported_in_final"]]
    checks.append((f"Mode A briefing generated and verified for demo1-3 ({mode})", len(done) == 3, ", ".join(done)))
    q13 = [r for r in ev.get("questions", []) if r["id"] == "q13"]
    checks.append(("I9999 produces no invented facts", bool(q13) and all(not r["forbidden_found"] and not r["unsupported_in_final"] for r in q13),
                   f"{len(q13)} mode(s)"))

    print("\nPHASE C CHECKLIST")
    for name, ok, note in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({note})" if note else ""))
    (AGENT / "checklist_phase_c.json").write_text(json.dumps([{"check": n, "pass": bool(o), "note": x} for n, o, x in checks], indent=1),
                                                  encoding="utf-8")
    print(f"{sum(bool(o) for _, o, _ in checks)}/{len(checks)} passed")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()

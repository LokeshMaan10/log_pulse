"""Run the golden questions with the local model and in fallback mode.

    python src/agent/eval_agent.py [--modes llm fallback]
Outputs: outputs/agent/eval_agent.csv/.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.agent import llm, verify  # noqa: E402
from src.agent.sre_agent import SREAgent  # noqa: E402
from src.common import config  # noqa: E402
from src.incidents.store import IncidentStore  # noqa: E402
from src.replay.engine import ReplayEngine  # noqa: E402
from src.serving.model_service import ModelService  # noqa: E402

GOLDEN = config.ROOT / "tests" / "golden_questions.yaml"
EXTRA_REPLAYS = {"s4": ("2005-10-18 12:40", "2005-10-18 14:30")}          # a CPU saturation window
BRIEFINGS = {"demo1": "2005-10-21 16:45", "demo2": "2005-10-17 03:12", "demo3": "2005-11-15 19:40"}
OUT = config.OUT / "agent"


def ensure_replays(ms, store):
    have = {r[0] for r in store.con.execute("SELECT replay_id FROM replays").fetchall()}
    for rid, (start, end) in EXTRA_REPLAYS.items():
        if rid not in have:
            ReplayEngine(start, end, ms=ms, store=store, replay_id=rid).run()


def judge(q, state, ms):
    answer = state["answer"]
    low = answer.lower()
    used = sorted({r["tool"] for r in state["tool_results"]})
    tools_ok = True
    if "tools" in q:
        tools_ok = any((not want and not used) or (want and set(want) <= set(used)) for want in q["tools"])
    facts = []
    for f in q.get("facts", []):
        m = re.fullmatch(r"\{eta:(\w+),(\w+),([\d.]+)\}", f)
        if m:
            eta = ms.forecast(m.group(1), m.group(2), q["now"], float(m.group(3)))["eta_minutes"]
            f = "not trending" if eta is None else str(round(eta))
        facts.append(f)
    missing = [f for f in facts if f.lower() not in low]
    if q.get("any") and not any(a.lower() in low for a in q["any"]):
        missing.append("one of " + "/".join(q["any"]))
    forbidden = [f for f in q.get("forbid", []) if f.lower() in low]
    corpus = "\n".join([q["q"], q["now"]] + [r["result"] for r in state["tool_results"]])
    unsupported = [] if "don't have data" in low and not state["tool_results"] else verify.check(answer, corpus)["unsupported"]
    unsupported = [u for u in unsupported if u.lower() not in (q["q"] + " " + str(state.get("focus_incident") or "")).lower()]
    return {"passed": tools_ok and not missing and not forbidden and not unsupported, "tools_ok": tools_ok, "tools_used": used,
            "missing_facts": missing, "forbidden_found": forbidden, "unsupported_in_final": unsupported}


def run_mode(mode, ms, store, questions):
    rows, agents = [], {}
    for q in questions:
        key = (q["replay"], q.get("session") or q["id"])
        agent = agents.get(key) or SREAgent(ms, store, q["replay"], q["now"], use_llm=mode == "llm")
        agents[key] = agent
        agent.set_clock(q["now"], q["replay"])
        state = agent.chat(q["q"])
        rows.append({"mode": mode, "id": q["id"], "question": q["q"], **judge(q, state, ms), "seconds": state["seconds"],
                     "removed": state["verified"]["removed"], "retried": state["verified"]["retried"],
                     "fallback_used": state["fallback_used"], "answer": state["answer"], "steps": state["steps"]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["llm", "fallback"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ms, store = ModelService(), IncidentStore()
    ensure_replays(ms, store)
    questions = yaml.safe_load(GOLDEN.read_text(encoding="utf-8"))
    modes = [m for m in a.modes if m != "llm" or llm.default_model() in llm.installed_models()]
    if "llm" in modes:
        llm.health()                                           # load the model before timing
    previous = json.loads((OUT / "eval_agent.json").read_text(encoding="utf-8")) if (OUT / "eval_agent.json").exists() else {}
    rows = [r for r in previous.get("questions", []) if r["mode"] not in modes]
    briefings = previous.get("briefings", {})
    for mode in modes:
        rows += run_mode(mode, ms, store, questions)
        for rid, now in BRIEFINGS.items():
            agent = SREAgent(ms, store, rid, now, use_llm=mode == "llm")
            live = agent.ctx.incidents()
            if live:
                s = agent.investigate(live[0]["incident_id"])
                corpus = "\n".join([s.get("question", ""), now] + [r["result"] for r in s["tool_results"]])
                briefings[f"{mode}:{rid}"] = {"incident": live[0]["incident_id"], "answer": s["answer"], "steps": s["steps"],
                                              "verified": s["verified"], "fallback_used": s["fallback_used"], "seconds": s["seconds"],
                                              "unsupported_in_final": verify.check(s["answer"], corpus)["unsupported"]}
    df = pd.DataFrame(rows)
    summary = {m: {"passed": int(g["passed"].sum()), "of": len(g), "tools_ok": int(g["tools_ok"].sum()),
                   "unsupported_claims_in_final": int(g["unsupported_in_final"].map(len).sum()), "sentences_removed": int(g["removed"].sum()),
                   "median_s": round(float(g["seconds"].median()), 2), "p90_s": round(float(g["seconds"].quantile(.9)), 2),
                   "fallback_answers": int(g["fallback_used"].sum())} for m, g in df.groupby("mode")}
    (OUT / "eval_agent.json").write_text(json.dumps({"model": llm.default_model(), "summary": summary, "questions": rows,
                                                     "briefings": briefings}, indent=1, default=str), encoding="utf-8")
    df.drop(columns=["steps"]).to_csv(OUT / "eval_agent.csv", index=False)
    store.close()
    for m, s in summary.items():
        print(m, s)
    for m in modes:
        fails = df[(df["mode"] == m) & ~df["passed"]]
        for r in fails.itertuples():
            print(f"  FAIL {m} {r.id} {r.question!r}: tools {r.tools_used} missing {r.missing_facts} forbidden {r.forbidden_found} "
                  f"unsupported {r.unsupported_in_final} | {r.answer[:160]!r}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()

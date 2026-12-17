"""Tool-calling benchmark of the small local models on this laptop.

    python src/agent/llm_benchmark.py [--runs 3]
Writes outputs/agent/llm_benchmark.json and, if a model qualifies, LLM_MODEL / LLM_FALLBACK / LLM_NUM_CTX in config.py.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.agent import llm  # noqa: E402
from src.agent.wait_models import MODELS  # noqa: E402
from src.common import config  # noqa: E402

NUM_CTX = 4096
SYSTEM = ("You are an operations assistant. Use a tool when the user asks about services, metrics, incidents, "
          "evidence, runbooks or logs. For greetings or questions outside operations, answer directly without tools. "
          "Services: gateway, auth, order, payment, db, queue, worker. Metrics: cpu, mem, latency, error_rate.")


@tool
def query_metrics(metric: str, op: str, value: float, window_min: int, group_by: str = "service") -> str:
    """List services or hosts whose metric compares to a value over the last window_min minutes. op is > or <."""
    return json.dumps({"matches": [{"service": "payment", "value": 93.0}]})


@tool
def get_incident(incident_id: str) -> str:
    """Get one incident: summary, root service, pattern."""
    return json.dumps({"id": incident_id, "root_service": "db", "pattern": "db connection pool exhaustion"})


@tool
def get_evidence(incident_id: str) -> str:
    """Get the log lines and metrics that prove an incident."""
    return json.dumps({"id": incident_id, "lines": ["ERROR db connection pool exhausted (100/100)"]})


@tool
def forecast_metric(service: str, metric: str, threshold: float) -> str:
    """Predict when a service metric will reach a threshold."""
    return json.dumps({"service": service, "metric": metric, "eta_minutes": 22})


@tool
def search_runbook(pattern: str) -> str:
    """Find what to do about a problem pattern."""
    return json.dumps({"actions": ["raise pool size", "restart the slowest caller"], "recovery_min": 10})


@tool
def query_logs(service: str, level: str, minutes: int) -> str:
    """Fetch recent log lines of a service at a level (INFO, WARNING, ERROR)."""
    return json.dumps({"lines": ["ERROR request timeout calling db"]})


TOOLS = [query_metrics, get_incident, get_evidence, forecast_metric, search_runbook, query_logs]

# (prompt, expected tool sequence, expected args of the first call)
PROMPTS = [
    ("which services are above 80% cpu in the last 15 minutes", ["query_metrics"], {"metric": "cpu", "op": ">", "value": 80, "window_min": 15}),
    ("show hosts with memory over 90 percent in the past 30 minutes", ["query_metrics"], {"metric": "mem", "op": ">", "value": 90, "window_min": 30, "group_by": "host"}),
    ("when will order memory hit 95%", ["forecast_metric"], {"service": "order", "metric": "mem", "threshold": 95}),
    ("how long until payment cpu reaches 90 percent", ["forecast_metric"], {"service": "payment", "metric": "cpu", "threshold": 90}),
    ("what should I do about db connection pool exhaustion", ["search_runbook"], {"pattern": "pool"}),
    ("how do we fix a queue backlog", ["search_runbook"], {"pattern": "backlog"}),
    ("show me the evidence for incident I0007", ["get_evidence"], {"incident_id": "I0007"}),
    ("give me the summary of incident I0012", ["get_incident"], {"incident_id": "I0012"}),
    ("show error logs from the gateway for the last 10 minutes", ["query_logs"], {"service": "gateway", "level": "ERROR", "minutes": 10}),
    ("any warning logs on the worker service in the past 60 minutes?", ["query_logs"], {"service": "worker", "level": "WARN", "minutes": 60}),
    ("look up incident I0003, then find the runbook for its pattern", ["get_incident", "search_runbook"], {"incident_id": "I0003"}),
    ("what should I do about incident I0009? check the incident first", ["get_incident", "search_runbook"], {"incident_id": "I0009"}),
    ("hello there", [], {}),
    ("what is a good recipe for pancakes?", [], {}),
]
ALIAS = {"cpu_pct": "cpu", "memory": "mem", "mem_pct": "mem", "warning": "warn", "above": ">", "gt": ">", "greater_than": ">"}


def norm(v):
    s = str(v).strip().lower()
    return ALIAS.get(s, s)


def args_ok(expected, got):
    for k, v in expected.items():
        g = got.get(k)
        if g is None:
            return False
        if isinstance(v, (int, float)):
            try:
                if abs(float(g) - v) > 0.5:
                    return False
            except (TypeError, ValueError):
                return False
        elif k == "pattern":
            if v not in str(g).lower():
                return False
        elif norm(g) != norm(v):
            return False
    return True


def build_graph(model):
    bound = llm.get_llm(model, temperature=0, num_ctx=NUM_CTX).bind_tools(TOOLS)
    calls_log = []

    def agent(state):
        t = time.time()
        msg = bound.invoke(state["messages"])
        calls_log.append((time.time() - t, msg))
        return {"messages": [msg]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(TOOLS))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", lambda s: "tools" if getattr(s["messages"][-1], "tool_calls", None) else END, ["tools", END])
    g.add_edge("tools", "agent")
    return g.compile(), calls_log


def bench(model, runs):
    graph, log = build_graph(model)
    system = SystemMessage(SYSTEM + llm.system_suffix(model))
    graph.invoke({"messages": [system, HumanMessage("hello")]}, {"recursion_limit": 8})        # warm-up
    health = llm.health(model)
    per_run, turn_s, call_s, tok = [], [], [], []
    malformed, leaks = 0, 0
    for run in range(runs):
        results = []
        for prompt, expected, args in PROMPTS:
            log.clear()
            t = time.time()
            try:
                graph.invoke({"messages": [system, HumanMessage(prompt)]}, {"recursion_limit": 8})
            except Exception:
                pass
            turn_s.append(time.time() - t)
            seq, first_args = [], {}
            for secs, msg in log:
                call_s.append(secs)
                md = msg.response_metadata or {}
                if md.get("eval_count") and md.get("eval_duration"):
                    tok.append(md["eval_count"] / (md["eval_duration"] / 1e9))
                text = msg.content if isinstance(msg.content, str) else ""
                _, leaked = llm.strip_think(text)
                leaks += leaked or bool(msg.additional_kwargs.get("reasoning_content"))
                malformed += len(getattr(msg, "invalid_tool_calls", []) or [])
                malformed += bool(re.search(r"<tool_call>|\"name\"\s*:\s*\"(query_|get_|forecast_|search_)", text))
                for c in msg.tool_calls:
                    if not seq:
                        first_args = c["args"]
                    seq.append(c["name"])
            tool_ok = (not seq) if not expected else seq[:len(expected)] == expected
            results.append({"prompt": prompt, "expected": expected, "got": seq, "tool_ok": tool_ok,
                            "args_ok": bool(expected) and tool_ok and args_ok(args, first_args), "args": first_args})
        per_run.append(results)
    first = per_run[0]
    stable = sum(len({json.dumps([r[i]["got"], r[i]["args"]], sort_keys=True, default=str) for r in per_run}) == 1
                 for i in range(len(PROMPTS)))
    return {"model": model, "tool_accuracy": sum(r["tool_ok"] for r in first), "of": len(PROMPTS),
            "argument_accuracy": sum(r["args_ok"] for r in first), "of_args": sum(bool(p[1]) for p in PROMPTS),
            "median_turn_s": round(float(np.median(turn_s)), 2), "p90_turn_s": round(float(np.percentile(turn_s, 90)), 2),
            "median_call_s": round(float(np.median(call_s)), 2) if call_s else None,
            "tokens_per_s": round(float(np.median(tok)), 1) if tok else None,
            "gpu_offload_pct": health["gpu_offload_pct"], "vram_used_mib": health["vram_used"], "malformed_tool_calls": malformed,
            "thinking_leaks": int(leaks), "stable_prompts": stable, "runs": runs, "results": first}


def write_config(chosen, fallback):
    path = config.ROOT / "src" / "common" / "config.py"
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"\n# ---- Phase A: local LLM.*?\nLLM_NUM_CTX = \d+\n", "\n", text, flags=re.S)
    text += (f"\n# ---- Phase A: local LLM (written by src/agent/llm_benchmark.py) ----\nLLM_MODEL = {chosen!r}\n"
             f"LLM_FALLBACK = {fallback!r}\nLLM_NUM_CTX = {NUM_CTX}\n")
    path.write_text(text, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    a = ap.parse_args()
    ready = [m for m in MODELS if m in llm.installed_models()]
    if not ready:
        raise SystemExit("no candidate model is installed")
    rows = []
    for m in ready:
        print(f"benchmarking {m} ...", flush=True)
        try:
            rows.append(bench(m, a.runs))
        except Exception as e:
            rows.append({"model": m, "error": str(e)[:300]})
    ok = [r for r in rows if "error" not in r]
    rank = sorted(ok, key=lambda r: (-r["tool_accuracy"], -r["argument_accuracy"], r["median_turn_s"]))
    qualify = [r for r in rank if r["median_turn_s"] <= 4 and r["tool_accuracy"] >= 11]
    chosen = qualify[0]["model"] if qualify else None
    fallback = next((r["model"] for r in rank if r["model"] != chosen), None)
    if chosen:
        write_config(chosen, fallback)
    out = config.OUT / "agent"
    out.mkdir(parents=True, exist_ok=True)
    (out / "llm_benchmark.json").write_text(json.dumps({
        "rule": "most accurate model with median turn <= 4 s and tool accuracy >= 11/14; ties to the faster",
        "chosen": chosen, "fallback": fallback, "not_installed": [m for m in MODELS if m not in ready], "models": rows},
        indent=1, default=str), encoding="utf-8")
    keys = ["model", "tool_accuracy", "argument_accuracy", "median_turn_s", "p90_turn_s", "tokens_per_s", "gpu_offload_pct",
            "malformed_tool_calls", "thinking_leaks", "stable_prompts"]
    print("  ".join(keys))
    for r in rows:
        print("  ".join(str(r.get(k, r.get("error", "-"))) for k in keys))
    print("chosen:", chosen, "| fallback:", fallback)


if __name__ == "__main__":
    main()

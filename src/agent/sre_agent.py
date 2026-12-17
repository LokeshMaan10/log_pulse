"""SRE agent: a LangGraph supervisor over two compiled subgraphs, for a 3B local model.

    supervisor: intake -> mode_a (investigation subgraph) | mode_b (chat subgraph)          MemorySaver, thread per session
    mode_a:     gather -> hypothesize -> check -> narrate -> verify -> (retry_narrate once) -> store
                with template_fallback when the model is unavailable or writes nothing
    mode_b:     start -> route (model with bound tools) -> ToolNode via tools_condition -> loop (max 4 tool calls)
                -> draft -> verify -> (retry once) -> answer
Without a model both modes answer from templates: keyword routing picks the same tools and the same ToolNode runs them.
The graph does the scaffolding; the model decides and narrates; verify strips every number, time, id or name the tools did not return.
"""
import json
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Annotated, TypedDict

import pandas as pd
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES, add_messages
from langgraph.prebuilt import ToolNode, tools_condition

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.agent import llm, verify  # noqa: E402
from src.agent.tools import Context, build_tools, compact_incident  # noqa: E402

MAX_TOOL_CALLS = 4
REFUSAL = "I can only help with this system's incidents, metrics, logs and runbooks."
NO_DATA = "I don't have data for that."
SECTIONS = ("What happened", "Why we think so", "What happens next", "What to do", "Data sources")
SCOPE_WORDS = re.compile(r"incident|cpu|memory|\bmem\b|latency|error|log|queue|database|\bdb\b|gateway|auth|order|payment|worker|"
                         r"service|host|hardware|card|rack|fail|happen|wrong|spike|traffic|runbook|should i do|fix|evidence|"
                         r"confident|sure|health|status|alert|problem|i\d{4}|root|cause|why|baseline|breach|doing", re.I)
METRIC_WORDS = {"cpu": "cpu_pct", "memory": "mem_pct", "mem": "mem_pct", "latency": "latency_p95_ms", "error": "error_rate",
                "queue": "queue_depth", "connection": "db_conn_used_pct", "traffic": "req_rate", "request": "req_rate"}
RANGE = re.compile(r"(?:between|from)\s+(\d{1,2}:\d{2})\s+(?:and|to|until)\s+(\d{1,2}:\d{2})", re.I)
MODE_A_RX = re.compile(r"^\s*(?:investigate|investigation of|briefing (?:on|for)|brief me on)\s+(I\d{4})\b", re.I)
NODES_A = ("gather", "hypothesize", "check", "narrate", "template_fallback", "verify", "retry_narrate", "store")
NODES_B = ("start", "route", "tools", "bump", "draft", "verify", "retry", "answer")

CHAT_SYSTEM = """You are the operations assistant of LogPulse. The current time is {now}.
Rules:
- Get every fact from a tool. Never guess a number, time or name.
- If tools return nothing useful, say "I don't have data for that."
- Say whether data is REAL (BGL logs) or SIMULATED (service metrics).
- For questions not about this system, answer without tools: "{refusal}"
- Answer in at most 6 short lines.
Examples:
User: which services are above 80% cpu -> call query_metrics(metric="cpu_pct", op=">", value=80)
User: is anything over 3x its latency baseline -> call query_metrics(metric="latency_p95_ms", op="x_baseline>", value=3)
User: which services had memory above 90% between 15:00 and 17:00 -> call query_metrics(metric="mem_pct", op=">", value=90, start="15:00", end="17:00")
User: why did I0001 happen -> call get_incident(incident_id="I0001")
User: what should I do -> call list_incidents(), then get_incident for that incident
User: when will order memory hit 95% -> call forecast_metric(service="order", metric="mem_pct", threshold=95){suffix}"""


class State(TypedDict, total=False):
    question: str
    raw_question: str
    now: str
    replay_id: str
    mode: str                 # "A" or "B", chosen by the supervisor
    auto_incident: str        # set when an incident opens and the console asks for a briefing
    focus_incident: str       # memory across turns of a thread
    messages: Annotated[list, add_messages]
    n_calls: int              # tool calls made this turn (max 4)
    tool_results: list
    steps: list
    draft: str
    answer: str
    verified: dict
    fallback_used: bool
    llm_ok: bool
    retried: bool
    needs_retry: bool
    unsupported: list
    narrate_prompt: str
    hypothesis: dict
    facts: dict
    seconds: float
    t0: float


def _copy(s):
    return list(s.get("tool_results") or []), list(s.get("steps") or [])


class SREAgent:
    def __init__(self, ms, store, replay_id: str, now, use_llm: bool = True, model: str | None = None, thread_id: str | None = None):
        self.ctx = Context(ms, store, replay_id, now)
        self.tool_list = build_tools(self.ctx)
        self.tools = {t.name: t for t in self.tool_list}
        self.model = model or llm.default_model()
        self.use_llm = use_llm and self.model in llm.installed_models()
        self.thread_id = thread_id or uuid.uuid4().hex[:8]
        self.memory = MemorySaver()
        self.graph_a = self._graph_a()
        self.graph_b = self._graph_b()
        self.graph = self._supervisor()

    # ------------------------------------------------------------------ control
    def set_clock(self, now, replay_id: str | None = None):
        self.ctx.now = pd.Timestamp(now)
        if replay_id and replay_id != self.ctx.replay_id:
            self.ctx.replay_id = replay_id
            self.thread_id = uuid.uuid4().hex[:8]          # a different replay is a different conversation

    @property
    def focus_incident(self):
        return (self.graph.get_state(self._config()).values or {}).get("focus_incident")

    def _config(self):
        return {"configurable": {"thread_id": self.thread_id}, "recursion_limit": 40}

    # ------------------------------------------------------------------ shared helpers
    def _corpus(self, s, extra=""):
        return "\n".join([s.get("question", ""), str(self.ctx.now), extra] + [r["result"] for r in s.get("tool_results") or []])

    def _ask(self, messages, tools=None, json_mode=False):
        try:
            model = llm.get_llm(self.model, num_ctx=None)
            if json_mode:
                model.format = "json"
            if tools:
                model = model.bind_tools(tools)
            msg = model.invoke(messages)
        except llm.LLMUnavailable:
            raise
        except Exception as e:
            raise llm.LLMUnavailable(str(e)) from e
        if isinstance(msg.content, str):
            msg.content = llm.strip_think(msg.content)[0]
        return msg

    def _run_tool(self, tool_results, steps, name, args):
        t = time.time()
        out = self.tools[name].invoke(args)
        tool_results.append({"tool": name, "args": args, "result": out})
        steps.append(f"{name}({', '.join(f'{k}={v}' for k, v in args.items())}) {time.time() - t:.1f}s")
        return json.loads(out)

    def _verify_text(self, s, draft, template, retry_possible):
        """verify.check; returns (needs_retry, unsupported) when a retry is allowed, else the final text and stats."""
        corpus = self._corpus(s)
        first = verify.check(draft, corpus)
        if first["unsupported"] and retry_possible:
            return True, first, draft
        after = verify.check(draft, corpus)
        removed = 0
        if after["unsupported"]:
            draft, removed = verify.drop_unsupported(draft, corpus)
        fallback = False
        if len(re.sub(r"\W", "", draft)) < 15:
            draft, fallback = template(), True
        return False, {"claims": first["claims"], "supported": first["supported"], "unsupported": first["unsupported"],
                       "removed": removed, "fallback": fallback}, draft

    # ================================================================== MODE A: investigation
    def _a_gather(self, st: State):
        iid = st["focus_incident"]
        results, steps = _copy(st)
        inc = self.ctx.incident(iid)
        self._run_tool(results, steps, "get_incident", {"incident_id": iid})
        if inc:
            self._run_tool(results, steps, "incident_timeline", {"incident_id": iid})
            target = inc.get("root_service") or (((inc.get("explanation") or {}).get("why") or {}).get("evidence_lines") or [{}])[0].get("host")
            if target:
                self._run_tool(results, steps, "search_logs", {"service_or_host": target, "level": "any" if inc.get("root_service") else "FATAL", "minutes": 60})
            for service, metric in (inc.get("metrics") or [])[:3]:
                if metric != "error_rate":
                    self._run_tool(results, steps, "forecast_metric", {"service": service, "metric": metric})
            self._run_tool(results, steps, "search_runbook", {"query": f"{inc['title']} {inc['root_cause']}"})
        return {"tool_results": results, "steps": steps}

    def _candidates(self, inc):
        ranked = sorted((inc.get("root_components") or {}).items(), key=lambda kv: -kv[1]["total"])[:3]
        if ranked:
            return [inc["root_cause"]] + [f"{name}: symptom or contributing cause" for name, _ in ranked if name != inc["root_service"]][:2]
        return [inc["root_cause"], "a single faulty node", "one user job failing"]

    def _facts(self, inc):
        c = compact_incident(inc)
        facts = [f"{x}" for x in c.get("abnormal", [])] + [f"log: {x}" for x in c.get("evidence", [])]
        facts += [c.get("reason", "")]
        if c.get("hosts"):
            facts.append(f"{c['hosts']} hosts affected, card type {c.get('card_type')}")
        return {f"F{i}": f for i, f in enumerate([f for f in facts if f][:9], 1)}

    def _a_hypothesize(self, st: State):
        inc = self.ctx.incident(st["focus_incident"])
        if not inc:
            return {}
        _, steps = _copy(st)
        cands, facts = self._candidates(inc), self._facts(inc)
        hyp = {"candidate": cands[0], "support": list(facts)[:2], "contradict": "none", "confidence": "med", "by": "correlator"}
        llm_ok = st.get("llm_ok", True) and self.use_llm
        if llm_ok:
            prompt = ("Pick the cause best supported by the facts. Reply with JSON only: "
                      '{"candidate": "<one candidate, copied exactly>", "support": ["F?", "F?"], "contradict": "F? or none", '
                      '"confidence": "low|med|high"}\nCandidates:\n' + "\n".join(f"- {c}" for c in cands)
                      + "\nFacts:\n" + "\n".join(f"{k}: {v}" for k, v in facts.items()) + llm.system_suffix(self.model))
            for attempt in (1, 2):
                try:
                    h = json.loads(self._ask([HumanMessage(prompt)], json_mode=True).content)
                    if h["candidate"] in cands and len(h["support"]) >= 1 and h["confidence"] in ("low", "med", "high"):
                        hyp = {**h, "support": h["support"][:2], "by": "llm"}
                        break
                    steps.append(f"hypothesis attempt {attempt}: not a valid answer")
                except llm.LLMUnavailable:
                    llm_ok = False
                    break
                except (ValueError, KeyError, TypeError):
                    steps.append(f"hypothesis attempt {attempt}: invalid JSON")
        return {"hypothesis": hyp, "facts": facts, "steps": steps, "llm_ok": llm_ok}

    def _a_check(self, st: State):
        hyp, facts = dict(st.get("hypothesis") or {}), st.get("facts", {})
        if not hyp:
            return {}
        _, steps = _copy(st)
        hyp["support_found"] = [facts[f] for f in hyp["support"] if f in facts]
        if not hyp["support_found"]:
            hyp.update(candidate=self._candidates(self.ctx.incident(st["focus_incident"]))[0], confidence="low", note="cited facts do not exist")
            hyp["support_found"] = list(facts.values())[:2]
        if hyp.get("contradict") in facts and hyp["contradict"] not in hyp["support"]:
            hyp["confidence"] = {"high": "med", "med": "low", "low": "low"}[hyp["confidence"]]
            hyp["note"] = f"contradicting fact present: {facts[hyp['contradict']][:80]}"
        steps.append(f"hypothesis ({hyp['by']}): {hyp['candidate']} [{hyp['confidence']}]")
        return {"hypothesis": hyp, "steps": steps}

    def _template_briefing(self, st):
        inc = self.ctx.incident(st["focus_incident"])
        if not inc:
            return NO_DATA
        c = compact_incident(inc)
        what = f"{c['id']} [{c.get('data')}] {c['title']}, opened {c['opened']}, severity {c['severity']}, {c['status']}."
        why = f"{c['root_cause']} (confidence {c['confidence']}). {c.get('reason', '')} " + "; ".join(c.get("evidence", [])[:2])
        nxt = " ".join(filter(None, [c.get("first_warning"), "; ".join(c.get("next", []))])) or "No forecast."
        todo = "; ".join(c.get("do", [])) or "No action."
        if c.get("recovery_min"):
            todo += f" (heuristic estimate: recovery {c['recovery_min']} min, confidence {c.get('action_confidence')})"
        data = {"REAL": "REAL BGL logs.", "SIMULATED": "SIMULATED service metrics and logs.",
                "MIXED": "MIXED: REAL BGL logs and SIMULATED service metrics."}.get(c.get("data"), "")
        return "\n".join(f"{h}: {v}" for h, v in zip(SECTIONS, (what, why, nxt, todo, data)))

    def _a_narrate(self, st: State):
        inc = self.ctx.incident(st["focus_incident"])
        if not inc or not (self.use_llm and st.get("llm_ok", True)):
            return {"draft": ""}                              # empty draft sends the graph to template_fallback
        h = st["hypothesis"]
        prompt = ("Write an operator briefing of 6 to 10 short lines with exactly these headings: " + ", ".join(SECTIONS) +
                  ". Copy numbers, times and names exactly from the data. Add nothing that is not in the data. "
                  "Say REAL or SIMULATED.\nData:\n" + json.dumps(compact_incident(inc), default=str) +
                  f"\nChosen cause: {h['candidate']} (confidence {h['confidence']})" + llm.system_suffix(self.model))
        try:
            return {"draft": self._ask([HumanMessage(prompt)]).content, "narrate_prompt": prompt}
        except llm.LLMUnavailable:
            return {"draft": "", "llm_ok": False}

    def _a_template_fallback(self, st: State):
        _, steps = _copy(st)
        steps.append("template briefing (no model answer)")
        return {"draft": self._template_briefing(st), "fallback_used": True, "narrate_prompt": "", "steps": steps}

    def _a_verify(self, st: State):
        results, steps = _copy(st)
        s = {**st, "question": st.get("question", "") + "\n" + (st.get("narrate_prompt") or "").split("Data:")[-1]}
        retry_ok = bool(st.get("narrate_prompt")) and not st.get("retried")
        needs, info, text = self._verify_text(s, st["draft"], lambda: self._template_briefing(st), retry_ok)
        if needs:
            return {"needs_retry": True, "unsupported": info["unsupported"]}
        missing = [h for h in SECTIONS if h.lower() not in text.lower()]
        fallback = st.get("fallback_used", False) or info["fallback"]
        if missing:
            text, fallback = self._template_briefing(st), True
            steps.append(f"briefing lacked {', '.join(missing)}: template used")
        steps.append(f"verify: {info['claims']} claims, {len(info['unsupported'])} unsupported at first, {info['removed']} sentences removed"
                     + (", retried" if st.get("retried") else ""))
        return {"needs_retry": False, "answer": text, "fallback_used": fallback, "steps": steps,
                "verified": {"claims": info["claims"], "supported": info["supported"], "removed": info["removed"], "retried": bool(st.get("retried"))}}

    def _a_retry(self, st: State):
        try:
            bad = ", ".join((st.get("unsupported") or [])[:8])
            msg = self._ask([HumanMessage(st["narrate_prompt"]), AIMessage(st["draft"]),
                             HumanMessage(f"These are not in the data: {bad}. Rewrite the briefing without them.")])
            return {"draft": msg.content, "retried": True, "needs_retry": False}
        except llm.LLMUnavailable:
            return {"retried": True, "needs_retry": False}

    def _a_store(self, st: State):
        _, steps = _copy(st)
        if self.ctx.incident(st["focus_incident"]):
            try:
                self.ctx.store.save_briefing(self.ctx.replay_id, st["focus_incident"], st["answer"], st.get("steps") or [])
                steps.append("briefing stored with the incident")
            except Exception as e:                           # a read-only store (the console, the checks) cannot keep it: say so, still answer
                steps.append(f"briefing not stored ({type(e).__name__}: read-only store)")
        return {"steps": steps}

    def _graph_a(self):
        g = StateGraph(State)
        for name, fn in (("gather", self._a_gather), ("hypothesize", self._a_hypothesize), ("check", self._a_check),
                         ("narrate", self._a_narrate), ("template_fallback", self._a_template_fallback), ("verify", self._a_verify),
                         ("retry_narrate", self._a_retry), ("store", self._a_store)):
            g.add_node(name, fn)
        g.add_edge(START, "gather")
        g.add_edge("gather", "hypothesize")
        g.add_edge("hypothesize", "check")
        g.add_edge("check", "narrate")
        g.add_conditional_edges("narrate", lambda s: "verify" if s.get("draft") else "template_fallback",
                                {"verify": "verify", "template_fallback": "template_fallback"})
        g.add_edge("template_fallback", "verify")
        g.add_conditional_edges("verify", lambda s: "retry_narrate" if s.get("needs_retry") else "store",
                                {"retry_narrate": "retry_narrate", "store": "store"})
        g.add_edge("retry_narrate", "verify")
        g.add_edge("store", END)
        return g.compile()

    # ================================================================== MODE B: chat
    def _resolve(self, question, focus):
        ids = re.findall(r"\bI\d{4}\b", question.upper())
        if ids:
            return question, ids[0]
        if re.search(r"\b(it|this|that|the incident|evidence|confident|hardware)\b", question, re.I):
            if not focus:
                rows = [i for i in self.ctx.incidents() if i["status"] != "closed"] or self.ctx.incidents()
                focus = rows[-1]["incident_id"] if rows else None
            if focus:
                return f"{question} (the incident is {focus})", focus
        return question, focus

    def _time(self, text):
        h, m = text.split(":")
        return f"{int(h):02d}:{m}"

    def _plan(self, st: State, question: str):
        """Keyword routing: the tool calls that answer this question, given the tool results of this turn so far."""
        q = question.lower()
        done = [json.loads(m.content) if isinstance(m.content, str) and m.content.startswith("{") else {} for m in st["messages"]
                if isinstance(m, ToolMessage)]
        names = [m.name for m in st["messages"] if isinstance(m, ToolMessage)]
        focus = st.get("focus_incident")
        if names:                                              # second step: only an incident lookup after a list
            if names == ["list_incidents"] and done[0].get("ok") and done[0].get("incidents") and \
                    re.search(r"happen|wrong|fail|right now|status|incident|alert|problem|why|evidence|confident|sure|hardware|affected|root|cause|should i do|do about|fix", q) \
                    and not re.search(r"spike|burst|traffic", q):
                return [("get_incident", {"incident_id": done[0]["incidents"][-1]["id"]})]
            return []
        if not SCOPE_WORDS.search(q):
            return []
        service = next((x for x in self.ctx.ms.services if re.search(rf"\b{x}\b", q)), None)
        metric = next((m for w, m in METRIC_WORDS.items() if w in q), None)
        value = re.search(r"(\d+(?:\.\d+)?)\s*%", q) or re.search(r"(?:above|over|below|under|hit|reach(?:es)?)\s+(\d+(?:\.\d+)?)", q)
        iid = re.search(r"\bI\d{4}\b", question.upper())
        rng = RANGE.search(q)
        if re.search(r"baseline|\bnormal\b|usual|standard dev|sigma|z-?score", q) and metric:
            mult = re.search(r"(\d+(?:\.\d+)?)\s*(?:x|times|sigma|standard dev)", q)
            z = metric == "error_rate" or re.search(r"standard dev|sigma|z-?score", q)
            return [("query_metrics", {"metric": metric, "op": "z>" if z else "x_baseline>", "value": float(mult.group(1)) if mult else 3.0})]
        if rng and metric and value:
            op = "<" if re.search(r"below|under|less than", q) else ">"
            return [("query_metrics", {"metric": metric, "op": op, "value": float(value.group(1)), "start": self._time(rng.group(1)),
                                       "end": self._time(rng.group(2))})]
        if re.search(r"\bwhen\b|how long|until", q) and service and metric:
            return [("forecast_metric", {"service": service, "metric": metric, **({"threshold": float(value.group(1))} if value else {})})]
        if metric and value and re.search(r"above|over|below|under|more than|less than", q):
            op = "<" if re.search(r"below|under|less than", q) else ">"
            return [("query_metrics", {"metric": metric, "op": op, "value": float(value.group(1))})]
        if re.search(r"spike|burst|traffic", q):
            return [("list_incidents", {}), ("service_health", {})]
        if re.search(r"timeline|sequence|in order|history of", q) and (iid or focus):
            return [("incident_timeline", {"incident_id": iid.group(0) if iid else focus})]
        if iid or re.search(r"\b(why|evidence|confident|sure|hardware|affected|root|cause|should i do|do about|fix)\b", q):
            target = iid.group(0) if iid else focus
            if target:
                return [("get_incident", {"incident_id": target})]
            return [("list_incidents", {})]
        if re.search(r"happen|wrong|fail|right now|status of the incident|incident|alert|problem", q):
            return [("list_incidents", {})]
        if re.search(r"log", q):
            return [("search_logs", {"service_or_host": service})]
        return [("service_health", {})]

    def _tool_results(self, messages):
        """(tool, args, result) of this turn from the AI tool calls and their ToolMessages."""
        calls = {}
        for m in messages:
            for c in getattr(m, "tool_calls", None) or []:
                calls[c["id"]] = (c["name"], c["args"])
        return [{"tool": calls.get(m.tool_call_id, (m.name, {}))[0], "args": calls.get(m.tool_call_id, (m.name, {}))[1], "result": m.content}
                for m in messages if isinstance(m, ToolMessage)]

    def _template_answer(self, s, question):
        """A plain answer built from the tool results."""
        if not s.get("tool_results"):
            return REFUSAL
        q, lines = question.lower(), []
        for r in s["tool_results"]:
            d = json.loads(r["result"])
            name = r["tool"]
            if not d.get("ok"):
                lines.append(f"{NO_DATA} ({d.get('error')})")
            elif name == "query_metrics":
                what = d.get("what") or f"{d['metric']} {d['op']} {d['value']:g}"
                if d.get("mode") == "range":
                    hits = "; ".join(f"{m['entity']} (peak {m['peak']:g}, {m['minutes']} min, first {m['first']}, last {m['last']})" for m in d["matches"])
                    lines.append(f"Services with {what} between {d['start']} and {d['end']}: {hits or 'none'} (SIMULATED).")
                else:
                    hits = ", ".join(f"{list(m.values())[0]} {m['value']:g}" for m in d["matches"]) or "none"
                    lines.append(f"Services with {what} in the last {d['window_min']} min: {hits} (SIMULATED).")
            elif name == "forecast_metric":
                lines.append(f"{d['service']} {d['metric']} is {d['current']:g}; " + (
                    f"it reaches {d['threshold']:g} in about {d['eta_minutes']} min, at {d['reaches_at']} (SIMULATED)."
                    if d["eta_minutes"] is not None else f"it is not trending toward {d['threshold']:g} (SIMULATED)."))
            elif name == "list_incidents":
                live = [i for i in d["incidents"] if i["status"] != "closed"] or d["incidents"]
                if not d["incidents"]:
                    lines.append("No incidents so far." + (" The traffic rise opened none, so it is treated as benign (SIMULATED)."
                                                           if re.search(r"spike|burst|traffic", q) else ""))
                else:
                    lines += [f"{i['id']} [{i['data']}] {i['severity']} {i['status']}: {i['title']} (opened {i['opened']})" for i in live[-3:]]
            elif name == "service_health":
                svc = next((x for x in d["services"] if re.search(rf"\b{x}\b", q)), None)
                if svc:
                    v = d["services"][svc]
                    lines.append(f"{svc} is {v['status']}: cpu {v['cpu']}, mem {v['mem']}, errors {v['err_pct']}%, latency {v['latency_ms']} ms (SIMULATED)."
                                 + (" Forecast: " + "; ".join(v["forecast"]) + "." if v.get("forecast") else ""))
                else:
                    bad = {k: v for k, v in d["services"].items() if v["status"] != "ok"}
                    lines.append("All services are ok (SIMULATED)." if not bad else
                                 "; ".join(f"{k} {v['status']}: cpu {v['cpu']}, mem {v['mem']}, errors {v['err_pct']}%" for k, v in bad.items()) + " (SIMULATED).")
            elif name == "get_incident":
                c = d["incident"]
                head = f"{c['id']} [{c.get('data')}]: {c['title']}."
                if re.search(r"should|do about|fix|\bdo\b", q):
                    lines += [head, "Do: " + "; ".join(c.get("do", [])) + f" (heuristic estimate, recovery {c.get('recovery_min', 0)} min)."]
                elif re.search(r"evidence|log", q):
                    lines += [head] + c.get("evidence", []) + c.get("abnormal", [])[:2]
                elif re.search(r"hardware|affected|which", q):
                    lines += [head, f"Hosts: {c.get('hosts', 0)}, card type {c.get('card_type', '-')}, midplanes "
                                    f"{', '.join(c.get('midplanes', [])) or '-'}, services {', '.join(c.get('services', [])) or '-'}."]
                elif re.search(r"confident|sure", q):
                    lines += [head, f"Root cause {c['root_cause']}, confidence {c['confidence']} (heuristic). {c.get('reason', '')}"]
                else:
                    lines += [head, f"Cause: {c['root_cause']} (confidence {c['confidence']}). {c.get('reason', '')}"] + c.get("evidence", [])[:2]
            elif name == "incident_timeline":
                lines += [f"{d['id']} timeline:"] + d["events"]
            elif name == "search_logs":
                lines += d["lines"] or [NO_DATA]
            elif name == "search_runbook":
                e = d["entries"][0]
                lines.append(f"{e['diagnosis']} Do: {'; '.join(e['actions'])} (heuristic estimate).")
        return "\n".join(lines)

    # --- nodes
    def _b_start(self, st: State):
        system = SystemMessage(CHAT_SYSTEM.format(now=self.ctx.now, refusal=REFUSAL, suffix=llm.system_suffix(self.model)))
        return {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), system, HumanMessage(st["question"])], "n_calls": 0}

    def _b_route(self, st: State):
        _, steps = _copy(st)
        budget = MAX_TOOL_CALLS - st.get("n_calls", 0)
        llm_ok, msg = st.get("llm_ok", True) and self.use_llm, None
        if llm_ok:
            try:
                msg = self._ask(st["messages"], tools=list(self.tools.values()) if budget > 0 else None)
            except llm.LLMUnavailable as e:
                llm_ok = False
                steps.append(f"LLM unavailable: {str(e)[:80]}")
        chose_none = msg is not None and not getattr(msg, "tool_calls", None) and st.get("n_calls", 0) == 0 and bool(SCOPE_WORDS.search(st["question"]))
        if msg is None or chose_none:
            # no model, or the model chose no tool for an operations question: route by keywords
            plan = self._plan(st, st["question"]) if budget > 0 else []
            if chose_none and plan:
                steps.append("no tool chosen by the model: routed by keywords")
            if msg is None or plan:
                msg = AIMessage(content="", tool_calls=[{"name": n, "args": a, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}
                                                         for n, a in plan])
        calls = (getattr(msg, "tool_calls", None) or [])[:max(budget, 0)]
        if len(getattr(msg, "tool_calls", None) or []) != len(calls):
            msg = AIMessage(content=msg.content, tool_calls=calls)
        return {"messages": [msg], "steps": steps, "llm_ok": llm_ok}

    def _b_after_route(self, st: State):
        return "tools" if tools_condition(st) == "tools" and st.get("n_calls", 0) < MAX_TOOL_CALLS else "draft"

    def _b_bump(self, st: State):
        _, steps = _copy(st)
        last_ai = next(m for m in reversed(st["messages"]) if isinstance(m, AIMessage))
        by_id = {m.tool_call_id: m for m in st["messages"] if isinstance(m, ToolMessage)}
        for c in last_ai.tool_calls:
            steps.append(f"{c['name']}({', '.join(f'{k}={v}' for k, v in c['args'].items())}) -> {len(by_id[c['id']].content) if c['id'] in by_id else 0} chars")
        return {"n_calls": st.get("n_calls", 0) + len(last_ai.tool_calls), "steps": steps}

    def _b_draft(self, st: State):
        _, steps = _copy(st)
        results = self._tool_results(st["messages"])
        s = {**st, "tool_results": results}
        last = st["messages"][-1]
        draft, fallback = None, False
        if st.get("llm_ok", True) and self.use_llm and isinstance(last, AIMessage) and last.content and not last.tool_calls and (
                results or not SCOPE_WORDS.search(st["question"])):
            draft = last.content
        if draft is None:
            fallback, draft = True, self._template_answer(s, st["question"])
        missing = [x for x in re.findall(r"\bI\d{4}\b", st["raw_question"].upper()) if not self.ctx.incident(x)]
        if missing:                                            # never describe an incident that is not there
            draft, fallback = f"{NO_DATA} There is no incident {', '.join(missing)} at this time.", st.get("fallback_used", False) or fallback
        return {"tool_results": results, "draft": draft, "fallback_used": fallback, "steps": steps, "retried": False,
                "unsupported": [], "needs_retry": False}

    def _b_verify(self, st: State):
        results, steps = _copy(st)
        retry_ok = not st.get("retried") and not st.get("fallback_used") and self.use_llm and st.get("llm_ok", True) \
            and not re.search(r"There is no incident", st["draft"])
        needs, info, text = self._verify_text(st, st["draft"], lambda: self._template_answer(st, st["question"]), retry_ok)
        if needs:
            return {"needs_retry": True, "unsupported": info["unsupported"]}
        steps.append(f"verify: {info['claims']} claims, {len(info['unsupported'])} unsupported at first, {info['removed']} sentences removed"
                     + (", retried" if st.get("retried") else ""))
        return {"needs_retry": False, "answer": text, "fallback_used": st.get("fallback_used", False) or info["fallback"], "steps": steps,
                "verified": {"claims": info["claims"], "supported": info["supported"], "removed": info["removed"], "retried": bool(st.get("retried"))}}

    def _b_retry(self, st: State):
        try:
            bad = ", ".join((st.get("unsupported") or [])[:8])
            msg = self._ask(list(st["messages"]) + [HumanMessage(
                f"These are not in the tool results: {bad}. Answer again using only tool results.")])
            return {"draft": msg.content, "retried": True, "needs_retry": False}
        except llm.LLMUnavailable:
            return {"retried": True, "needs_retry": False}

    def _b_answer(self, st: State):
        focus = [r["args"].get("incident_id") for r in st.get("tool_results") or []
                 if r["tool"] == "get_incident" and json.loads(r["result"]).get("ok")]
        return {"focus_incident": (focus[-1].upper() if focus else st.get("focus_incident"))}

    def _graph_b(self):
        g = StateGraph(State)
        g.add_node("start", self._b_start)
        g.add_node("route", self._b_route)
        g.add_node("tools", ToolNode(self.tool_list, handle_tool_errors=True))
        g.add_node("bump", self._b_bump)
        g.add_node("draft", self._b_draft)
        g.add_node("verify", self._b_verify)
        g.add_node("retry", self._b_retry)
        g.add_node("answer", self._b_answer)
        g.add_edge(START, "start")
        g.add_edge("start", "route")
        g.add_conditional_edges("route", self._b_after_route, {"tools": "tools", "draft": "draft"})
        g.add_edge("tools", "bump")
        g.add_edge("bump", "route")
        g.add_edge("draft", "verify")
        g.add_conditional_edges("verify", lambda s: "retry" if s.get("needs_retry") else "answer", {"retry": "retry", "answer": "answer"})
        g.add_edge("retry", "verify")
        g.add_edge("answer", END)
        return g.compile()

    # ================================================================== supervisor
    def _intake(self, st: State):
        raw = st["question"]
        m = MODE_A_RX.match(raw)
        incident = (m.group(1) if m else None) or st.get("auto_incident")
        question, focus = (raw, incident.upper()) if incident else self._resolve(raw, st.get("focus_incident"))
        mode = "A" if incident and self.ctx.incident(incident) else "B"
        return {"raw_question": raw, "question": question, "mode": mode, "focus_incident": focus, "now": str(self.ctx.now),
                "replay_id": self.ctx.replay_id, "tool_results": [], "steps": [f"supervisor: mode {mode}" + (f" for {focus}" if mode == "A" else "")],
                "answer": "", "draft": "", "verified": {}, "fallback_used": False, "llm_ok": True, "retried": False, "needs_retry": False,
                "unsupported": [], "narrate_prompt": "", "hypothesis": {}, "facts": {}, "n_calls": 0, "t0": time.time()}

    def _finish(self, st: State):
        return {"seconds": round(time.time() - st.get("t0", time.time()), 2)}

    def _supervisor(self):
        g = StateGraph(State)
        g.add_node("intake", self._intake)
        g.add_node("mode_a", self.graph_a)
        g.add_node("mode_b", self.graph_b)
        g.add_node("finish", self._finish)
        g.add_edge(START, "intake")
        g.add_conditional_edges("intake", lambda s: "mode_a" if s.get("mode") == "A" else "mode_b", {"mode_a": "mode_a", "mode_b": "mode_b"})
        g.add_edge("mode_a", "finish")
        g.add_edge("mode_b", "finish")
        g.add_edge("finish", END)
        return g.compile(checkpointer=self.memory)

    # ------------------------------------------------------------------ public API
    def _inputs(self, question, incident=None):
        return {"question": question, "now": str(self.ctx.now), "replay_id": self.ctx.replay_id,
                **({"auto_incident": incident} if incident else {"auto_incident": ""})}

    def stream(self, question: str, incident: str | None = None):
        """Yield one event per node as it finishes: {"path", "node", "steps", "update"}; the last event has node "__final__"."""
        seen = {}
        for ns, chunk in self.graph.stream(self._inputs(question, incident), self._config(), stream_mode="updates", subgraphs=True):
            for node, upd in chunk.items():
                if node.startswith("__") or upd is None:
                    continue
                path = "/".join(p.split(":")[0] for p in ns) if ns else ""
                done = seen.setdefault(path, set())
                new_steps = [x for x in (upd.get("steps") or []) if x not in done]
                done.update(new_steps)
                yield {"path": path, "node": node, "steps": new_steps, "update": {k: v for k, v in upd.items() if k not in ("messages", "steps")}}
        yield {"path": "", "node": "__final__", "steps": [], "update": {}, "state": self.state()}

    def state(self):
        return dict(self.graph.get_state(self._config()).values)

    def chat(self, question: str) -> State:
        for _ in self.stream(question):
            pass
        return self.state()

    def investigate(self, incident_id: str) -> State:
        for _ in self.stream(f"investigate {incident_id.upper()}", incident_id.upper()):
            pass
        return self.state()

    def save_diagram(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.graph.get_graph(xray=True).draw_mermaid(), encoding="utf-8")
        return path


def main():
    """One question from the command line:  python src/agent/sre_agent.py "why did I0001 happen?" --replay demo1 --now "2005-10-21 16:45" """
    import argparse
    from src.incidents.store import IncidentStore
    from src.serving.model_service import ModelService
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default="what is happening right now?")
    ap.add_argument("--replay", default="demo1")
    ap.add_argument("--now", default="2005-10-21 16:45")
    ap.add_argument("--no-llm", action="store_true", help="answer from templates only")
    ap.add_argument("--steps", action="store_true", help="also print the graph steps")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    store = IncidentStore(read_only=True)
    agent = SREAgent(ModelService(), store, a.replay, a.now, use_llm=not a.no_llm)
    s = agent.chat(a.question)
    print(s["answer"])
    print(f"\n[{'template' if s['fallback_used'] else agent.model} answer, mode {s['mode']}, {s['seconds']} s, "
          f"{s['verified'].get('claims', 0)} claims checked, {len(s['tool_results'])} tool calls]")
    if a.steps:
        print("\n".join(s["steps"]))
    store.close()


if __name__ == "__main__":
    main()

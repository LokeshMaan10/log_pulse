"""LangGraph agent: Router -> Detect or Retrieve -> Evidence -> Verify -> Report.

"analyse <date>" takes the Detect branch, which runs D1-D3 and benign suppression live on that period.

    python src/agent/graph.py "why was 2005-09-08 flagged" [--dev]

Runs fully without an API key (keyword router, template report). With ANTHROPIC_API_KEY set, Claude is used only to
pick the intent when keywords fail and to reword the verified answer; it cannot add anomaly ids. Verify blocks any
anomaly claim that has no anomaly id with real log lines behind it.
"""
import argparse
import json
import os
import re
import sys
import urllib.request
from pathlib import Path
from typing import TypedDict

import duckdb
import pandas as pd
from langgraph.graph import END, START, StateGraph

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.agent.detect_tool import compare_with_records, detect  # noqa: E402
from src.agent.log_analysis_agent import LogAnalysisAgent  # noqa: E402
from src.detect.common import read_json  # noqa: E402

MODEL = "claude-sonnet-5-5"
NO_EVIDENCE = "No evidence found: I have no anomaly with real log lines that supports an answer to that."
HELP = ("I can answer: 'analyse 2005-11-15', 'what are the top anomalies', 'why was 2005-09-08 flagged', 'what happened before episode 287', "
        "'show evidence for A00963', 'what are the early signals', 'how good is the ML model'.")
ANOMALY_INTENTS = ("top", "why_flagged", "before_episode", "evidence")
MAX_DAYS = 31
INTENTS = ANOMALY_INTENTS + ("analyse", "model", "early_signals", "evaluation", "unknown")


class State(TypedDict, total=False):
    question: str
    intent: str
    params: dict
    anomaly_ids: list
    evidence: list
    facts: list         # statements that are not anomaly claims: episode facts or aggregate metrics with their source
    steps: list
    blocked: int
    answer: str


def keyword_route(question):
    q = question.lower()
    params = {}
    ids = re.findall(r"\ba(\d{3,5})\b", q)
    if ids:
        return "evidence", {"ids": ["A" + i.zfill(5) for i in ids]}
    m = re.search(r"episode\s*#?\s*(\d+)", q)
    if m:
        return "before_episode", {"episode": int(m.group(1))}
    if re.search(r"\b(analy[sz]e|analysis|detect|scan|run detection)\b", q):
        dates = re.findall(r"\d{4}-\d{2}-\d{2}(?:[ t]\d{2}(?::\d{2})?)?", q)
        node = re.search(r"\br\d{2}-m\d\b", q)
        if dates:
            return "analyse", {"dates": dates[:2], "scope": node.group(0).upper() if node else None}
    date = re.search(r"\d{4}-\d{2}-\d{2}(?:[ t]\d{2}(?::\d{2})?)?", q)
    mid = re.search(r"\br\d{2}-m\d\b", q)
    if date or mid:
        if date:
            params["when"] = date.group(0)
        if mid:
            params["scope"] = mid.group(0).upper()
        return "why_flagged", params
    if re.search(r"\b(ml|model|supervised|classifier|imbalance|precision|recall|f1)\b", q):
        return ("evaluation", {}) if re.search(r"baseline|naive|b1|rule", q) else ("model", {})
    if re.search(r"early|warning|precursor|predict|signal", q):
        return "early_signals", {}
    if re.search(r"evaluat|quality|baseline|how good|accura", q):
        return "evaluation", {}
    if re.search(r"top|worst|biggest|anomal|incident", q):
        return "top", {}
    return "unknown", {}


def claude(system, user, max_tokens=1500):
    """Returns text or None. The key is read from the environment and never printed or stored."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    try:
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps({"model": MODEL, "max_tokens": max_tokens, "system": system,
                             "messages": [{"role": "user", "content": user}]}).encode(),
            headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            body = json.load(r)
        return "".join(b.get("text", "") for b in body["content"]).strip() or None
    except Exception:
        return None


class LogPulseGraph:
    def __init__(self, dev=False, use_llm=True, agent=None):
        self.agent = agent or LogAnalysisAgent(dev)
        self.use_llm = use_llm and bool(os.environ.get("ANTHROPIC_API_KEY"))
        g = StateGraph(State)
        for name, fn in (("router", self.router), ("retrieve", self.retrieve), ("gather_evidence", self.gather),
                         ("verify", self.verify), ("report", self.report), ("detect", self.detect_node)):
            g.add_node(name, fn)
        g.add_edge(START, "router")
        g.add_conditional_edges("router", lambda s: "detect" if s["intent"] == "analyse" else "retrieve",
                                ["detect", "retrieve"])
        g.add_edge("detect", "gather_evidence")
        g.add_edge("retrieve", "gather_evidence")
        g.add_edge("gather_evidence", "verify")
        g.add_edge("verify", "report")
        g.add_edge("report", END)
        self.graph = g.compile()

    # ---- detection branch ----------------------------------------------------------
    def detect_node(self, s: State):
        a, prm = self.agent, s["params"]

        def stop(message, step):
            return {"anomaly_ids": [], "facts": [message], "steps": s["steps"] + [f"Detect: {step}"]}

        try:
            dates = prm["dates"]
            start = pd.Timestamp(dates[0])
            last = pd.Timestamp(dates[-1])
            end = last + (pd.Timedelta(hours=1) if len(dates[-1]) > 10 else pd.Timedelta(days=1))
        except ValueError:
            return stop("That is not a valid date.", "not run")
        if end <= start or end - start > pd.Timedelta(days=MAX_DAYS):
            return stop(f"Give a period of up to {MAX_DAYS} days, earliest date first.", "not run")
        mid = prm.get("scope")
        det, _ = detect(a.p, start, end, mid)
        label = f"{start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M}" + (f" on {mid}" if mid else "")
        if det.empty:
            return stop(f"No log data in {label}, so there is nothing to analyse.", f"no windows in {label}")
        cmp = compare_with_records(det, a.list_anomalies(include_benign=True), start, end, mid)
        real = sorted((r for r in cmp["records"] if r["type"] != "benign_burst"), key=a._rank)
        benign = [g for g in cmp["groups"] if g["benign"]]
        flagged = [g for g in cmp["groups"] if not g["benign"]]
        system = sum(g["scope"] == "ALL" for g in flagged)
        split = pd.Timestamp(a.meta["split"])
        period = "TEST (held out)" if start >= split else "TRAIN (thresholds were learned on it)"
        agree = ("matches the saved anomaly records hour for hour" if not cmp["only_live"] and not cmp["only_saved"]
                 else f"DIFFERS from the saved records: {cmp['only_live']} hours only live, {cmp['only_saved']} only saved")
        facts = [f"Analysed {label}, {period}. Hourly windows, so detection, not prediction."]
        if flagged:
            facts.append(f"{len(flagged)} anomalies found: {system} system-wide, {len(flagged) - system} on midplanes. "
                         f"Strongest {min(len(real), 5)} below.")
        else:
            facts.append("Nothing unusual found.")
        if benign:
            facts.append(f"{len(benign)} benign (routine) bursts were detected and ignored.")
        step = (f"Detect: ran D1, D2, D3 and benign suppression on {len(det):,} hourly windows ({label}) with TRAIN "
                f"thresholds: {len(flagged)} anomalies, {len(benign)} benign bursts ignored; {agree}")
        return {"anomaly_ids": [r["id"] for r in real[:5]], "facts": facts, "steps": s["steps"] + [step]}

    # ---- nodes -----------------------------------------------------------------
    def router(self, s: State):
        intent, params = keyword_route(s["question"])
        how = "keywords"
        if intent == "unknown" and self.use_llm:
            pick = claude("Reply with exactly one word from: " + ", ".join(INTENTS), s["question"], 600)
            if pick and pick.lower() in ("top", "model", "early_signals", "evaluation"):
                intent, how = pick.lower(), "claude"
        return {"intent": intent, "params": params, "steps": [f"Router: intent '{intent}' ({how})"]}

    def retrieve(self, s: State):
        a, intent, prm = self.agent, s["intent"], s["params"]
        ids, facts = [], []
        if intent == "top":
            ids = [x["id"] for x in a.showcase(5)]
        elif intent == "evidence":
            ids = prm["ids"]
        elif intent == "why_flagged":
            start = end = None
            if "when" in prm:
                try:
                    start = pd.Timestamp(prm["when"])
                    end = start + (pd.Timedelta(hours=1) if len(prm["when"]) > 10 else pd.Timedelta(days=1))
                except ValueError:
                    return {"facts": ["That is not a valid date."], "anomaly_ids": [],
                            "steps": s["steps"] + ["Retrieve: invalid date"]}
            hits = a.list_anomalies(scope=prm.get("scope"), start=start, end=end, include_benign=True)
            real = [x for x in hits if x["type"] != "benign_burst"]
            ids = [x["id"] for x in (real or hits)[:5]]
            if hits:
                facts.append(f"{len(real)} anomalies and {len(hits) - len(real)} benign bursts match that filter.")
        elif intent == "before_episode":
            ids, facts = self._episode(prm["episode"])
        elif intent == "model":
            facts = self._model_facts()
        elif intent == "early_signals":
            es = a.early_signals()
            if es["signals"]:
                facts.append(f"{es['meta'].get('episodes_tested')} TEST episodes tested, {len(es['signals'])} signal/scope "
                             f"pairs, {len(es['useful'])} passed both checks."
                             + ("" if es["useful"] else " We do not claim failure prediction."))
                for x in (es["useful"] or es["weak"])[:3]:
                    facts.append(f"{x['verdict']}: {x['signal']} ({x['scope']}) lift {x['lift']} (95% CI {x['ci_low']}-"
                                 f"{x['ci_high']}); with 6 quiet hours before: {x['strict_lift']} (CI low {x['strict_ci_low']}).")
                facts.append("Source: early_signals_bgl.csv")
        elif intent == "evaluation":
            for r in a.evaluation():
                if r["method"].startswith(("LogPulse (", "LogPulse, ALL", "B1", "B2")):
                    facts.append(f"{r['method']}: episode recall {r['episode_recall']}, precision {r['precision']}, "
                                 f"false alarms/day {r['false_alarms_per_active_day']}.")
            facts += self._model_facts()[1:3] + ["Source: eval_bgl.csv, supervised_eval.csv"]
        return {"anomaly_ids": ids, "facts": facts,
                "steps": s["steps"] + [f"Retrieve: {len(ids)} candidate anomalies, {len(facts)} facts from outputs"]}

    def _episode(self, n):
        a = self.agent
        eps = pd.read_csv(a.p.episodes, parse_dates=["start", "end"])
        e = eps[eps["episode_id"] == n]
        if e.empty:
            return [], [f"There is no episode {n} (1 to {len(eps)})."]
        e = e.iloc[0]
        s = e["start"]
        period = "TEST" if s >= pd.Timestamp(a.meta["split"]) else "TRAIN"
        before = [x for x in a.list_anomalies(start=s - pd.Timedelta(hours=6), end=s)
                  if pd.Timestamp(x["window_end"]) <= s - pd.Timedelta(minutes=30)]
        during = a.list_anomalies(start=s.floor("h"), end=e["end"] + pd.Timedelta(seconds=1))
        facts = [f"Episode {n} ({period}) started {s:%Y-%m-%d %H:%M:%S}: {int(e['n_lines']):,} alert lines on "
                 f"{int(e['n_hosts']):,} hosts, categories {e['categories']} (ground-truth episode list).",
                 f"Flagged windows that ended at least 30 min before it, within 6 h: {len(before)}"
                 + ("" if before else " (no evidence of a precursor)") + ".",
                 f"Anomalies overlapping the episode: {len(during)}."]
        return [x["id"] for x in before[:3]] + [x["id"] for x in during[:3] if x not in before[:3]], facts

    def _model_facts(self):
        r = read_json(self.agent.p.out / "supervised_report.json")
        if not r:
            return []
        out = ["Supervised model (detects alert windows, does not predict them):"]
        for kind, label in (("all", "system-wide"), ("midplane", "midplane")):
            m = r["models"][kind]
            t, n = m["test_windows"], m["test_windows_no_template_counts"]
            out.append(f"{label}: {m['chosen_model']} with imbalance={m['chosen_imbalance']}; TEST precision "
                       f"{t['window_precision']}, recall {t['window_recall']}, F1 {t['window_f1']}, PR-AUC {t['pr_auc']} "
                       f"(base rate {m['test_base_rate']}). Without template counts PR-AUC {n['pr_auc']}.")
        u = r["unseen_template_recall"]
        out.append(f"TEST episodes with alert templates never seen in TRAIN alerts: {u['episodes']} of "
                   f"{u['of_test_episodes']}; recall on them: ML system-wide {u['ML supervised (system-wide)']}, "
                   f"rules system-wide {u['LogPulse, ALL scope only']}.")
        out.append("Top features: " + ", ".join(f["feature"] for f in r["models"]["all"]["top_features"][:5])
                   + ". Source: supervised_report.json")
        return out

    def gather(self, s: State):
        ev = [e for e in (self.agent.get_evidence(i) for i in s["anomaly_ids"]) if e]
        return {"evidence": ev, "steps": s["steps"] + [f"Evidence: loaded {len(ev)} records with their log lines"]}

    def verify(self, s: State):
        """Keep only claims whose anomaly id exists and whose log lines are really in the events file."""
        parsed = {}
        for e in s["evidence"]:
            for line in e["sample_lines"][:2]:
                d, t, _, _, _, msg = line.split(" ", 5)
                parsed.setdefault(e["id"], []).append((f"{d} {t}", msg, line))
        found = set()
        if parsed:
            stamps = sorted({p[0] for v in parsed.values() for p in v})
            rows = duckdb.connect().execute(
                f"SELECT strftime(ts, '%Y-%m-%d %H:%M:%S.%f'), message FROM '{self.agent.p.events.as_posix()}' "
                f"WHERE ts IN ({','.join('?' * len(stamps))})", [pd.Timestamp(x).to_pydatetime() for x in stamps]).fetchall()
            found = set(rows)
        ok = []
        for e in s["evidence"]:
            lines = [raw for ts, msg, raw in parsed.get(e["id"], []) if (ts, msg) in found]
            if lines:
                ok.append({**e, "verified_lines": lines})
        blocked = len(s["anomaly_ids"]) - len(ok)
        return {"evidence": ok, "anomaly_ids": [e["id"] for e in ok], "blocked": blocked,
                "steps": s["steps"] + [f"Verify: {len(ok)} claims backed by real lines, {blocked} blocked"]}

    def report(self, s: State):
        intent, facts, ev = s["intent"], s.get("facts", []), s["evidence"]
        out = list(facts)
        for e in ev:
            out.append(f"[{e['id']}] at {self.agent.get_anomaly(e['id'])['scope']}: {e['explanation']} (detectors: {', '.join(e['detectors'])})")
            for line in e["verified_lines"][:2 if intent == "evidence" else 1]:
                out.append(f"    {line}")
            if intent == "evidence":
                aff = e["affected"]
                out.append(f"    hardware: {aff['n_hosts']:,} hosts; top {', '.join(aff['top_hosts']) or '-'}")
        if intent == "unknown":
            out = [HELP]
        elif intent in ANOMALY_INTENTS and not ev:
            out.append(NO_EVIDENCE)
        elif not out or (intent == "analyse" and s.get("blocked") and not ev):
            out.append(NO_EVIDENCE)
        answer, by = "\n".join(out), "template"
        if self.use_llm and intent != "unknown" and (ev or facts):
            text = claude("Reword for an operator using ONLY these verified facts. Keep every [Axxxxx] citation and "
                          "every number. Add no causes, predictions or advice. Be brief.", answer)
            cited = set(re.findall(r"\[(A\d{5})\]", text or ""))
            if text and cited == set(s["anomaly_ids"]):
                answer, by = text, "claude"
        return {"answer": answer, "steps": s["steps"] + [f"Report: written by {by}"]}

    def run(self, question: str) -> State:
        return self.graph.invoke({"question": question})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    r = LogPulseGraph(a.dev).run(a.question)
    print("\n".join("  > " + x for x in r["steps"]))
    print(r["answer"])

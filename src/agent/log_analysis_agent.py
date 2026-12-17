"""Log Analysis Agent. Its tools only READ processed outputs; it computes no new detections.

    python src/agent/log_analysis_agent.py [--dev] [--ask "why was 2005-09-08 flagged"]

An LLM is optional and only rephrases the tool outputs (ANTHROPIC_API_KEY or OPENAI_API_KEY). Without a key the
deterministic summarizer produces the same content.
"""
import argparse
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config  # noqa: E402
from src.detect.common import Paths, read_json, write_json  # noqa: E402

SEV = {"High": 0, "Medium": 1, "Low": 2}
LLM_RULES = ("You phrase an operations summary. Use ONLY facts present in the JSON. Do not add causes, predictions, "
             "numbers or advice that are not in it. Cite every anomaly claim as [anomaly_id]. If early signals are "
             "none or weak, say so plainly. Keep the same sections, under 350 words.")


class LogAnalysisAgent:
    def __init__(self, dev=False):
        self.p = Paths(dev)
        self.meta = read_json(self.p.meta)
        self._anoms = read_json(self.p.anomalies, [])
        self._by_id = {a["id"]: a for a in self._anoms}

    # ---- tools ---------------------------------------------------------------
    def profile(self):
        prof = read_json(config.PROFILES / "profile_bgl.json")
        keys = ("lines", "services", "hosts", "templates", "anomalous_lines", "time_span")
        return {**{k: prof[k] for k in keys if k in prof}, "split": self.meta.get("split")}

    def list_anomalies(self, severity=None, scope=None, start=None, end=None, include_benign=False):
        out = []
        for a in self._anoms:
            if not include_benign and a["type"] == "benign_burst":
                continue
            if severity and a["severity"] != severity:
                continue
            if scope and a["scope"] != scope:
                continue
            if start and pd.Timestamp(a["window_end"]) <= pd.Timestamp(start):
                continue
            if end and pd.Timestamp(a["window_start"]) >= pd.Timestamp(end):
                continue
            out.append(a)
        return sorted(out, key=self._rank)

    @staticmethod
    def _rank(a):
        return (SEV[a["severity"]], a["scope"] != "ALL", a["type"] != "multi_host_failure", -len(a["detectors"]),
                -a["affected"]["n_hosts"], a["window_start"])

    def get_anomaly(self, anomaly_id):
        return self._by_id.get(anomaly_id)

    def get_evidence(self, anomaly_id):
        a = self._by_id.get(anomaly_id)
        if not a:
            return None
        return {k: a[k] for k in ("id", "explanation", "detectors", "scores", "baseline", "observed",
                                  "top_templates", "sample_lines", "affected")}

    def compare_to_baseline(self, scope, feature, window):
        path = self.p.feat_all if scope == "ALL" else self.p.feat_mid
        hour = pd.Timestamp(window).floor("h")
        df = pd.read_parquet(path, filters=[("scope", "==", scope)])
        row = df[df["hour"] == hour]
        if row.empty or feature not in df.columns:
            return None
        r = row.iloc[0]
        return {"scope": scope, "feature": feature, "window": str(hour), "observed": float(r[feature]),
                "baseline_median": float(r[f"{feature}_med"]) if f"{feature}_med" in df.columns else None,
                "robust_z": float(r[f"z_{feature}"]) if f"z_{feature}" in df.columns else None}

    def early_signals(self):
        f = self.p.out / "early_signals_bgl.csv"
        table = json.loads(pd.read_csv(f).to_json(orient="records")) if f.exists() else []
        return {"meta": read_json(self.p.out / "early_signals_meta.json"), "signals": table,
                "useful": [s for s in table if s["verdict"] == "USEFUL"],
                "weak": [s for s in table if s["verdict"].startswith("weak")],
                "examples": read_json(self.p.out / "early_signal_examples.json", [])}

    def evaluation(self):
        f = self.p.out / "eval_bgl.csv"
        return json.loads(pd.read_csv(f).to_json(orient="records")) if f.exists() else []

    # ---- summary -------------------------------------------------------------
    def showcase(self, n=5):
        """Top anomalies, held-out TEST period first, one per lead template so it is not five copies of one event."""
        seen, out = set(), []
        for a in sorted(self.list_anomalies(), key=lambda a: ((a["label_match"] or {}).get("period") != "test",
                                                             self._rank(a))):
            t = a["top_templates"][0]["template"][:25]        # variants of one message count once
            if t not in seen:
                seen.add(t)
                out.append(a)
            if len(out) == n:
                break
        return out

    def findings(self):
        top = self.showcase()
        benign = [a for a in self._anoms if a["type"] == "benign_burst"]
        clean = [a for a in benign if a["label_match"] and not a["label_match"]["overlaps_episode"]]
        es, ev = self.early_signals(), self.evaluation()
        return {
            "top_anomalies": [{**{k: a[k] for k in ("id", "scope", "window_start", "window_end", "severity", "type",
                                                     "explanation", "detectors")},
                               "period": (a["label_match"] or {}).get("period"),
                               "sample_lines": a["sample_lines"][:3],
                               "affected": a["affected"]} for a in top],
            "early_signals": {"useful": es["useful"][:3], "weak": es["weak"][:3],
                              "episodes_tested": es["meta"].get("episodes_tested")},
            "detection_quality": [r for r in ev if r["method"] in
                                  ("LogPulse (D1+D2+D3)", "LogPulse High+Medium only", "LogPulse, ALL scope only",
                                   "B1: any FATAL/FAILURE in hour", "B2: volume z > 3")],
            "benign_bursts": {"tagged": len(benign), "overlapping_no_episode": len(clean),
                              "examples": [{k: a[k] for k in ("id", "scope", "window_start", "explanation")}
                                           for a in sorted(clean, key=lambda a: -a["top_templates"][0]["count"])[:3]]},
        }

    def render(self, f):
        L = ["TOP ANOMALIES"]
        for a in f["top_anomalies"]:
            aff = a["affected"]
            L.append(f"- [{a['id']}] {a['severity']} {a['type']} at {a['scope']}, {a['window_start']} "
                     f"({(a['period'] or '?').upper()}): {a['explanation']}")
            L.append(f"    hardware: {aff['n_hosts']:,} hosts, card types {aff['card_types'] or '-'}, "
                     f"{len(aff['racks'])} racks, {len(aff['midplanes'])} midplanes")
            if a["sample_lines"]:
                L.append(f"    evidence: {a['sample_lines'][0][:170]}")
        es = f["early_signals"]
        L.append(f"\nEARLY-WARNING SIGNALS ({es['episodes_tested']} TEST episodes with >= 1 h quiet)")
        if not es["useful"]:
            L.append("- No signal passed both checks. We do not claim failure prediction on this data.")
        for s in es["useful"]:
            L.append(f"- USEFUL {s['signal']} ({s['scope']}): coverage {s['coverage']:.0%} vs control "
                     f"{s['control_rate']:.0%}, lift {s['lift']} (95% CI {s['ci_low']}-{s['ci_high']})")
        for s in es["weak"]:
            L.append(f"- weak: {s['signal']} ({s['scope']}) lift {s['lift']} (CI {s['ci_low']}-{s['ci_high']}) but only "
                     f"{s['strict_lift']} (CI low {s['strict_ci_low']}) when the 6 h before has no earlier episode")
        L.append("\nDETECTION QUALITY (TEST, hourly windows)")
        for r in f["detection_quality"]:
            L.append(f"- {r['method']}: episode recall {r['episode_recall']}, >=100-line recall {r['recall_ge100']}, "
                     f"precision {r['precision']}, false alarms/day {r['false_alarms_per_active_day']}, "
                     f"alerts {r['alerts']}, hours flagged {r['flagged_hour_share']}")
        b = f["benign_bursts"]
        L.append(f"\nBENIGN BURSTS IGNORED: {b['tagged']} tagged, {b['overlapping_no_episode']} overlap no alert episode")
        for a in b["examples"]:
            L.append(f"- [{a['id']}] {a['scope']} {a['window_start']}: {a['explanation']}")
        return "\n".join(L)

    @staticmethod
    def _llm(prompt):
        """Optional rephrasing. Keys are read from the environment and never printed or stored."""
        try:
            if os.environ.get("ANTHROPIC_API_KEY"):
                req = urllib.request.Request(
                    "https://api.anthropic.com/v1/messages",
                    data=json.dumps({"model": "claude-sonnet-5-5", "max_tokens": 1200, "system": LLM_RULES,
                                     "messages": [{"role": "user", "content": prompt}]}).encode(),
                    headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
                             "content-type": "application/json"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    body = json.load(r)
                return "".join(b.get("text", "") for b in body["content"]) or None
            if os.environ.get("OPENAI_API_KEY"):
                req = urllib.request.Request(
                    "https://api.openai.com/v1/chat/completions",
                    data=json.dumps({"model": "gpt-4o-mini", "messages": [
                        {"role": "system", "content": LLM_RULES}, {"role": "user", "content": prompt}]}).encode(),
                    headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
                             "content-type": "application/json"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    return json.load(r)["choices"][0]["message"]["content"]
        except Exception as e:  # any API problem falls back to the template summary
            print(f"LLM unavailable ({type(e).__name__}); using the deterministic summary")
        return None

    def summarize(self, use_llm=True):
        f = self.findings()
        text, by = self.render(f), "template"
        if use_llm and (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY")):
            phrased = self._llm(json.dumps(f, default=str))
            cited = set(re.findall(r"\[(A\d{5})\]", phrased or ""))
            if cited and cited <= set(self._by_id):         # reject invented ids
                text, by = phrased, "llm"
        f["summary_text"], f["summarized_by"] = text, by
        write_json(self.p.out / "findings_m2.json", f)
        print(text)
        return f

    # ---- questions -----------------------------------------------------------
    def ask(self, question: str) -> str:
        q = question.strip().lower()
        ids = re.findall(r"a\d{3,5}", q)
        if ids:
            ev = self.get_evidence("A" + ids[0][1:].zfill(5))
            if not ev:
                return f"No anomaly {ids[0].upper()} in the outputs."
            aff = ev["affected"]
            return "\n".join([f"[{ev['id']}] {ev['explanation']}",
                              f"Detectors: {', '.join(ev['detectors'])}",
                              f"Observed {ev['observed']} vs baseline {ev['baseline']}",
                              f"Hardware: {aff['n_hosts']} hosts, top {', '.join(aff['top_hosts']) or '-'}",
                              "Lines:"] + ev["sample_lines"])
        m = re.search(r"episode\s*#?\s*(\d+)", q)
        if m:
            return self._before_episode(int(m.group(1)))
        date = re.search(r"\d{4}-\d{2}-\d{2}(?:[ t]\d{2}(?::\d{2})?)?", q)
        mid = re.search(r"r\d{2}-m\d", q)
        if date or mid or "why" in q or "flagged" in q:
            if not (date or mid):
                return "Tell me a time (YYYY-MM-DD, optionally HH:MM) or a midplane such as R30-M0."
            start = end = None
            if date:
                start = pd.Timestamp(date.group(0))
                end = start + (pd.Timedelta(hours=1) if len(date.group(0)) > 10 else pd.Timedelta(days=1))
            scope = mid.group(0).upper() if mid else None
            hits = self.list_anomalies(scope=scope, start=start, end=end, include_benign=True)
            if not hits:
                return "Nothing was flagged for that time or scope."
            real = [a for a in hits if a["type"] != "benign_burst"]
            head = f"{len(real)} anomalies and {len(hits) - len(real)} benign bursts match. Strongest:"
            return "\n".join([head] + [f"[{a['id']}] {a['severity']} {a['type']} {a['scope']} {a['window_start']}: "
                                       f"{a['explanation']} ({', '.join(a['detectors'])})" for a in (real or hits)[:5]])
        if "early" in q or "warning" in q or "precursor" in q:
            return self.render(self.findings()).split("\nDETECTION")[0].split("\nEARLY-WARNING SIGNALS")[1].join(
                ["Early-warning signals", ""])
        if "top" in q or "anomal" in q:
            return "\n".join(f"[{a['id']}] {a['severity']} {a['type']} {a['scope']} {a['window_start']}: "
                             f"{a['explanation']}" for a in self.showcase())
        return ("I can answer: 'what are the top anomalies', 'why was 2005-09-08 flagged', "
                "'what happened before episode 287', 'show evidence for A00001'.")

    def _before_episode(self, n):
        eps = pd.read_csv(self.p.episodes, parse_dates=["start", "end"])
        e = eps[eps["episode_id"] == n]
        if e.empty:
            return f"There is no episode {n} (1 to {len(eps)})."
        s = e.iloc[0]["start"]
        period = "TEST" if s >= pd.Timestamp(self.meta["split"]) else "TRAIN"
        before = [a for a in self.list_anomalies(start=s - pd.Timedelta(hours=6), end=s, include_benign=True)
                  if pd.Timestamp(a["window_end"]) <= s - pd.Timedelta(minutes=30)]
        during = self.list_anomalies(start=s.floor("h"), end=e.iloc[0]["end"] + pd.Timedelta(seconds=1))
        L = [f"Episode {n} ({period}) started {s:%Y-%m-%d %H:%M:%S}: {int(e.iloc[0]['n_lines']):,} alert lines on "
             f"{int(e.iloc[0]['n_hosts']):,} hosts, categories {e.iloc[0]['categories']}."]
        L.append(f"Flagged windows ending at least 30 min before it (previous 6 h): {len(before)}")
        L += [f"  [{a['id']}] {a['type']} {a['scope']} {a['window_start']}: {a['explanation']}" for a in before[:5]]
        L.append(f"Anomalies overlapping the episode: {len(during)}")
        L += [f"  [{a['id']}] {a['severity']} {a['type']} {a['scope']}: {a['explanation']}" for a in during[:5]]
        return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--ask")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    agent = LogAnalysisAgent(a.dev)
    if a.ask:
        print(agent.ask(a.ask))
    else:
        agent.summarize()

"""Run Milestone 2 end to end and print a pass/fail checklist.

    python scripts/run_milestone2.py --dev     # 45-day slice, outputs in outputs/anomalies/dev
    python scripts/run_milestone2.py --full    # whole log
"""
import argparse
import re
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agent.log_analysis_agent import LogAnalysisAgent  # noqa: E402
from src.agent.graph import NO_EVIDENCE, LogPulseGraph  # noqa: E402
from src.detect import anomalies, detectors, early_signals, evaluate, features, supervised  # noqa: E402
from src.detect.common import Paths, read_json  # noqa: E402

FIELDS = ["id", "scope", "window_start", "window_end", "detectors", "scores", "severity", "type", "baseline",
          "observed", "top_templates", "sample_lines", "affected", "explanation", "label_match"]


def leakage_free():
    """Feature, detector and anomaly code must not mention ground-truth columns."""
    root = Path(__file__).resolve().parents[1] / "src" / "detect"
    # ground-truth column names, a quoted "label", or label used as a SQL column
    pattern = re.compile(r"""is_anomalous|alert_lines|window_label|anomalous_|['"]label['"]|\.label\b|SELECT.*\blabel\b""")
    bad = []
    for name in ("common.py", "features.py", "detectors.py", "anomalies.py"):
        for i, line in enumerate((root / name).read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line):
                bad.append(f"{name}:{i}: {line.strip()}")
    return bad


def checklist(dev):
    p = Paths(dev)
    ag = LogAnalysisAgent(dev)
    recs = read_json(p.anomalies, [])
    ev = pd.read_csv(p.out / "eval_bgl.csv").set_index("method")
    es = ag.early_signals()
    bad = leakage_free()
    types = pd.Series([a["type"] for a in recs]).value_counts()
    items = [
        ("M2.1", "agent writes findings_m2.json", (p.out / "findings_m2.json").exists()),
        ("M2.1", "agent answers the 4 question types",
         all(len(ag.ask(q)) > 40 for q in ("what are the top anomalies", "why was " + recs[-1]["window_start"][:10] + " flagged",
                                           "what happened before episode 287", "show evidence for " + recs[0]["id"]))),
        ("M2.2", "anomaly records have exactly the required fields", bool(recs) and all(list(a) == FIELDS for a in recs)),
        ("M2.2", "every anomaly has real sample lines", all(a["sample_lines"] for a in recs)),
        ("M2.2", "no ground truth in feature/detector/anomaly code", not bad),
        ("M2.2", "multi-host failure detected", types.get("multi_host_failure", 0) > 0),
        ("M2.2", "benign bursts tagged and suppressed", types.get("benign_burst", 0) > 0),
        ("M2.2", "evaluation with B1/B2 and ablation", len(ev) >= 8),
        ("M2.3", "early signals tested with lift and CI", len(es["signals"]) >= 10),
        ("M2.3", "verdict stated (useful signals, or none)", all(s["verdict"] for s in es["signals"])),
    ]
    sup = read_json(p.out / "supervised_report.json")
    graph = LogPulseGraph(dev, use_llm=False)
    demo = [graph.run(q) for q in ("what are the top anomalies", "why was " + recs[-1]["window_start"][:10] + " flagged",
                                   "what happened before episode 287", "show evidence for " + recs[0]["id"])]
    blocked = graph.run("show evidence for A99999")
    live = graph.run("analyse " + recs[-1]["window_start"][:10])
    banned = {"label", "is_anomalous", "alert_lines", "window_label"}
    items += [
        ("ML", "class balance reported per scope", len(sup.get("class_balance", [])) == 6),
        ("ML", "no ground-truth column among model features", not banned & set(supervised.NUMERIC)
         and not banned & set(pd.read_parquet(p.feat_all).columns)),
        ("ML", "3 models x 3 imbalance options compared per scope",
         len(pd.read_csv(p.out / "supervised_selection.csv")) == 18),
        ("ML", "ablation and unseen-template recall reported", "unseen_template_recall" in sup),
        ("Agent", "LangGraph answers the 4 demo questions with 5 steps",
         all(len(r["steps"]) == 5 and r["answer"] != NO_EVIDENCE for r in demo)),
        ("Agent", "Verify blocks a claim with no evidence", blocked["answer"] == NO_EVIDENCE),
        ("Agent", "Detect node runs detection and matches the saved records",
         any(x.startswith("Detect: ran") and "matches the saved" in x for x in live["steps"])),
        ("Agent", "LangGraph reports the ML results", "PR-AUC" in graph.run("how good is the ML model")["answer"]),
    ]
    print("\n=== MILESTONE 2 CHECKLIST ===")
    for m, text, ok in items:
        print(f"[{'PASS' if ok else 'FAIL'}] {m}  {text}")
    for b in bad:
        print("    leak?", b)
    o = ev.loc["LogPulse (D1+D2+D3)"]
    print(f"\nKey metrics (TEST): recall {o['episode_recall']}, >=100-line recall {o['recall_ge100']}, precision "
          f"{o['precision']}, false alarms/day {o['false_alarms_per_active_day']}, hours flagged {o['flagged_hour_share']}")
    for b in ("B1: any FATAL/FAILURE in hour", "B2: volume z > 3"):
        o = ev.loc[b]
        print(f"  {b}: recall {o['episode_recall']}, precision {o['precision']}, false alarms/day "
              f"{o['false_alarms_per_active_day']}, hours flagged {o['flagged_hour_share']}")
    s = pd.read_csv(p.out / "supervised_eval.csv").set_index("method").loc["ML supervised (system-wide)"]
    print(f"  ML supervised (system-wide): recall {s['episode_recall']}, precision {s['precision']}, false alarms/day "
          f"{s['false_alarms_per_active_day']}, window F1 {s['window_f1']}, PR-AUC {s['pr_auc']}")
    print(f"Early signals: {len(es['useful'])} useful, {len(es['weak'])} weak, of {len(es['signals'])} tested")
    return all(ok for _, _, ok in items)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dev", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    warnings.filterwarnings("ignore")
    dev = a.dev
    if not a.check_only:
        steps = [("features", features.build), ("detectors", detectors.run), ("anomalies", anomalies.build),
                 ("evaluate", evaluate.run), ("early signals", early_signals.run), ("supervised model", supervised.run),
                 ("agent summary", lambda d: LogAnalysisAgent(d).summarize())]
        for name, fn in steps:
            t = time.time()
            print(f"\n--- {name} ---", flush=True)
            fn(dev)
            print(f"({time.time() - t:.0f}s)", flush=True)
    sys.exit(0 if checklist(dev) else 1)


if __name__ == "__main__":
    main()

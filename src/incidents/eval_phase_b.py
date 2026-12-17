"""Phase B evaluation. Ground truth (simulator scenarios, BGL episodes) is read ONLY here.

    python src/incidents/eval_phase_b.py   -> outputs/incidents/eval_phase_b.csv/.json, demo_windows.json,
                                              and the four demo replays in the incident store
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config  # noqa: E402
from src.detect.evaluate import load_episodes  # noqa: E402
from src.incidents import follow_on  # noqa: E402
from src.incidents.store import IncidentStore  # noqa: E402
from src.replay.engine import ReplayEngine  # noqa: E402
from src.serving.model_service import ModelService  # noqa: E402

OUT = config.OUT / "incidents"
MIN = pd.Timedelta(minutes=1)
RUNBOOK_FOR = {"memory_leak": "sim_memory_leak", "db_pool_exhaustion": "sim_db_pool", "queue_backlog": "sim_queue_backlog",
               "cpu_saturation": "sim_cpu_saturation"}


def replay(ms, start, end, replay_id=None, store=None, sources=("bgl", "sim")):
    e = ReplayEngine(start, end, ms=ms, sources=sources, replay_id=replay_id, store=store, persist=store is not None)
    e.run()
    return e


def sim_incidents(e, services, lo, hi):
    """Incidents holding a non-benign simulated anomaly of one of the services that starts inside [lo, hi]."""
    return [i for i in e.correlator.incidents.values()
            if any(a["source"] == "sim" and not a["benign"] and a["service"] in services and lo <= pd.Timestamp(a["start"]) <= hi
                   for a in i["anomalies"].values())]


def scenarios_eval(ms, scenarios, ticks):
    rows, cache = [], {}
    for s in scenarios:
        start, end = pd.Timestamp(s["precursor_start"]), pd.Timestamp(s["end"])
        key = s.get("group") or s["id"]
        if key not in cache:
            same = [x for x in scenarios if (x.get("group") or x["id"]) == key]
            cache[key] = replay(ms, min(pd.Timestamp(x["precursor_start"]) for x in same) - 60 * MIN,
                                max(pd.Timestamp(x["end"]) for x in same) + 40 * MIN)
            ticks += cache[key].tick_seconds
        e = cache[key]
        lo, hi = start - 10 * MIN, end + 15 * MIN
        if s["benign"]:
            opened = sim_incidents(e, ms.services, lo, hi)
            opened += [i for i in e.correlator.incidents.values() if "predicted_at" in i and lo <= i["opened_at"] <= hi
                       and "gateway" in i["services"] and i not in opened]
            rows.append({"id": s["id"], "difficulty": s["difficulty"], "type": s["type"], "benign_incidents": len(opened)})
            continue
        incs = sim_incidents(e, s["affected_services"], lo, hi)
        main = sim_incidents(e, [s["root_service"]], lo, hi)
        main = sorted(main, key=lambda i: (i["opened_at"], i["incident_id"]))[0] if main else None
        fail = pd.Timestamp(s["failure_time"])
        todo = (((main or {}).get("explanation") or {}).get("what_to_do") or {}).get("actions")
        related = [i for i in e.correlator.incidents.values() if lo <= i["opened_at"] <= hi + 15 * MIN and
                   set(i["services"]) & set(s["affected_services"])]
        first_alert = min((i["opened_at"] for i in related), default=None)
        mine = main or (sorted(related, key=lambda i: i["opened_at"])[0] if related else {})
        predicted_first = bool(mine) and "predicted_at" in mine and (
            "first_anomaly_at" not in mine or mine["predicted_at"] < mine["first_anomaly_at"])
        rows.append({"first_sign_to_first_alert_min": None if first_alert is None else round((first_alert - start) / MIN, 1),
                     "predicted_before_anomaly": predicted_first,
                     "id": s["id"], "difficulty": s["difficulty"], "type": s["type"], "incidents": len(incs),
                     "root_ok": bool(main) and main["root_service"] == s["root_service"],
                     "root_found": main["root_service"] if main else None,
                     "open_after_precursor_min": None if main is None else round((main["opened_at"] - start) / MIN, 1),
                     "lead_before_failure_min": None if main is None else round((fail - main["opened_at"]) / MIN, 1),
                     "runbook_ok": bool(todo) and todo[0]["runbook_id"] == RUNBOOK_FOR[s["type"]],
                     "incident_key": None if main is None else f"{key}:{main['incident_id']}", "group": s.get("group")})
    return pd.DataFrame([r for r in rows if "incidents" in r]), pd.DataFrame([r for r in rows if "benign_incidents" in r])


def bgl_eval(ms):
    anomalies = follow_on.bgl_anomalies(ms, ms.split, pd.Timestamp(ms.meta["end"]).ceil("5min"))
    c = follow_on.group(anomalies)
    eps = load_episodes(ms.p, ms.meta)
    eps = eps[eps["start"] >= ms.split]
    spans = [(min(pd.Timestamp(a["start"]) for a in i["anomalies"].values()), i["last_activity"]) for i in c.incidents.values()]
    s = np.array([x[0] for x in spans], dtype="datetime64[us]")
    e = np.array([x[1] for x in spans], dtype="datetime64[us]")
    es, ee = eps["start"].to_numpy("datetime64[us]"), eps["end"].to_numpy("datetime64[us]")
    m = (s[:, None] <= ee[None, :]) & (e[:, None] >= es[None, :])
    per = m.sum(axis=1)
    return {"anomaly_windows": len(anomalies), "incidents": len(c.incidents),
            "compression_ratio": round(len(anomalies) / max(len(c.incidents), 1), 2),
            "test_episodes": int(len(eps)), "episodes_covered_share": round(float(m.any(axis=0).mean()), 3),
            "incidents_overlapping_an_episode": int((per > 0).sum()), "incidents_spanning_more_than_one_episode": int((per > 1).sum()),
            "incidents_per_day": round(len(c.incidents) / ((pd.Timestamp(ms.meta['end']) - ms.split) / pd.Timedelta(days=1)), 1)}


def showcase(ms, start, end, template_key, ticks):
    e = replay(ms, start, end)
    ticks += e.tick_seconds
    incs = [i for i in e.correlator.incidents.values() if any(template_key in t for t in i["templates"])]
    return {"window": [start, end], "incidents_with_the_message": len(incs), "all_incidents": len(e.correlator.incidents),
            "titles": [i["title"] for i in incs], "root_causes": [i["root_cause"] for i in incs],
            "shared_hint": [i["hardware"]["shared_hint"] for i in incs]}


def demo_windows(ms, scenarios, ticks):
    def window(s):
        return str(pd.Timestamp(s["precursor_start"]) - 30 * MIN), str(pd.Timestamp(s["end"]) + 40 * MIN)

    by = {s["id"]: s for s in scenarios}
    picks = [("demo1", "Memory leak with forecast lead time (SIMULATED)", window(by["ME04"]),
              "Memory climbs, the forecast gives minutes to the limit, one incident rooted at order."),
             ("demo2", "Database pool cascade, root cause db (SIMULATED)", window(by["DB04"]),
              "db connections fill, callers time out, one incident rooted at db."),
             ("demo3", "Real BGL multi-host failure, 2005-11-15", ("2005-11-15 18:30:00", "2005-11-15 20:30:00"),
              "2,048 compute cards: one incident with a shared-dependency hint. Real log lines."),
             ("demo4", "Benign traffic burst ignored (SIMULATED)", window(by["BE04"]),
              "Gateway traffic triples; no simulated incident is opened.")]
    store, out = IncidentStore(), []
    picks.insert(3, ("demo3b", "The same failure with simulated service symptoms (MIXED)", picks[2][2],
                     "Real BGL logs correlated with SIMULATED queue metrics."))
    for rid, title, (start, end), watch in picks:
        e = replay(ms, start, end, rid, store, ("bgl",) if rid == "demo3" else ("bgl", "sim"))
        ticks += e.tick_seconds
        out.append({"replay_id": rid, "title": title, "start": start, "end": end, "what_to_watch": watch,
                    "sources": list(e.sources), "expected_incidents": [
                        {"id": i["incident_id"], "severity": i["severity"], "title": i["title"], "data_label": i.get("data_label"),
                         "opened_at": str(i["opened_at"])} for i in e.correlator.incidents.values()]})
    store.close()
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ms = ModelService()
    scenarios = [s for s in json.loads(config.SCENARIOS_SIM.read_text()) if s["period"] == "TEST"]
    ticks = []
    sc, benign = scenarios_eval(ms, scenarios, ticks)
    summary = sc.groupby("difficulty").agg(scenarios=("id", "size"), one_incident=("incidents", lambda x: int((x == 1).sum())),
                                           root_top1=("root_ok", "sum"), runbook_top1=("runbook_ok", "sum"),
                                           median_open_after_precursor_min=("open_after_precursor_min", "median"),
                                           median_lead_before_failure_min=("lead_before_failure_min", "median"))
    summary["benign_incidents"] = benign.groupby("difficulty")["benign_incidents"].sum()
    sim = sc[sc["group"] == "simultaneous"]
    separate = bool(len(sim) == 2 and sim["incident_key"].notna().all() and sim["incident_key"].nunique() == 2)
    bgl = bgl_eval(ms)
    a01577 = showcase(ms, "2005-11-15 18:30:00", "2005-11-15 20:30:00", "kernel terminated", ticks)
    lustre = {**showcase(ms, "2005-09-08 07:00:00", "2005-09-08 09:30:00", "Lustre mount FAILED", ticks), "period": "TRAIN"}
    demos = demo_windows(ms, scenarios, ticks)
    runtime = {"ticks": len(ticks), "median_s": round(float(np.median(ticks)), 3), "p95_s": round(float(np.percentile(ticks, 95)), 3),
               "max_s": round(float(np.max(ticks)), 2)}
    with pd.option_context("display.width", 250):
        print("\nSIM TEST SCENARIOS\n" + sc.drop(columns=["incident_key", "group"]).to_string(index=False))
        print("\nBENIGN\n" + benign.to_string(index=False))
        print("\nEASY vs HARD\n" + summary.T.to_string())
    print("\nsimultaneous failures separate:", separate)
    print("BGL TEST:", bgl, "\nA01577 window:", a01577, "\nLustre window (TRAIN):", lustre, "\nTick runtime:", runtime)
    (OUT / "demo_windows.json").write_text(json.dumps(demos, indent=1), encoding="utf-8")
    result = {"scenarios": sc.to_dict("records"), "benign": benign.to_dict("records"),
              "summary": summary.reset_index().to_dict("records"), "simultaneous_separate": separate, "bgl_test": bgl,
              "a01577": a01577, "lustre_train": lustre, "tick_runtime": runtime}
    (OUT / "eval_phase_b.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    pd.concat([sc.assign(table="scenario"), benign.assign(table="benign"), pd.DataFrame([bgl]).assign(table="bgl_test"),
               pd.DataFrame([runtime]).assign(table="tick_runtime")], ignore_index=True).to_csv(OUT / "eval_phase_b.csv", index=False)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()

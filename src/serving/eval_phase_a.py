"""Phase A evaluation on TEST only. Ground truth (simulator scenarios, BGL episodes, labels) is read ONLY here.

    python src/serving/eval_phase_a.py   -> outputs/serving/eval_phase_a.csv + .json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config  # noqa: E402
from src.detect.anomalies import intervals, merge_windows  # noqa: E402
from src.detect.common import HOUR, read_json  # noqa: E402
from src.detect.evaluate import load_episodes, score  # noqa: E402
from src.serving.model_service import FIVE, MIN_MINUTES, ModelService  # noqa: E402

ROOT_METRIC = {"memory_leak": ("order", "mem_pct"), "db_pool_exhaustion": ("db", "db_conn_used_pct"),
               "queue_backlog": ("queue", "queue_depth"), "cpu_saturation": ("payment", "cpu_pct")}
MIN = pd.Timedelta(minutes=1)


def minutes(a, b):
    return round((a - b) / MIN, 1)


def scenario_tables(m, scenarios):
    rows, fc = [], []
    for s in scenarios:
        start, end = pd.Timestamp(s["precursor_start"]), pd.Timestamp(s["end"])
        recs = m.metric_anomalies(start - 30 * MIN, end + 10 * MIN)
        raised = [r for r in recs if not r["benign_load"] and pd.Timestamp(r["end"]) > start
                  and pd.Timestamp(r["start"]) < end]
        if s["benign"]:
            rows.append({"id": s["id"], "difficulty": s["difficulty"], "type": s["type"], "raised": len(raised),
                         "benign_load_tags": sum(r["benign_load"] for r in recs)})
            continue
        mine = [r for r in raised if r["service"] in s["affected_services"]]
        breach, fail = pd.Timestamp(s["first_breach_time"]), pd.Timestamp(s["failure_time"])
        first = min((pd.Timestamp(r["start"]) + MIN_MINUTES * MIN for r in mine), default=None)   # when it could alert
        rows.append({"id": s["id"], "difficulty": s["difficulty"], "type": s["type"], "detected": bool(mine),
                     "alert_before_breach_min": None if first is None else minutes(breach, first),
                     "alert_before_failure_min": None if first is None else minutes(fail, first),
                     "root_flagged": any(r["service"] == s["root_service"] for r in mine),
                     "log_records": len([r for r in m.detect_logs(start, end, "5min", s["root_service"])])})
        service, metric = ROOT_METRIC[s["type"]]
        series = m._series(service, metric, start, end)
        over = series[series["v"] > config.threshold_for(service, metric)]
        actual = over["ts"].iloc[0] if len(over) else None
        valid, errors = None, []
        for now in pd.date_range(start, fail, freq="5min"):
            f = m.forecast(service, metric, now)
            if f["eta_minutes"] is None or f["eta_minutes"] <= 0 or actual is None or now >= actual:
                continue
            valid = valid if valid is not None else now
            errors.append(abs(minutes(now + f["eta_minutes"] * MIN, actual)))
        fc.append({"id": s["id"], "difficulty": s["difficulty"], "type": s["type"], "metric": f"{service}.{metric}",
                   "first_valid_eta_after_min": None if valid is None else minutes(valid, start),
                   "lead_before_breach_min": None if valid is None else minutes(actual, valid),
                   "lead_before_failure_min": None if valid is None else minutes(fail, valid),
                   "median_eta_error_min": None if not errors else round(float(np.median(errors)), 1), "eta_calls": len(errors)})
    return pd.DataFrame([r for r in rows if "detected" in r]), pd.DataFrame(fc), \
        pd.DataFrame([r for r in rows if "raised" in r])


def false_alarms(m, scenarios, links):
    lo, hi = m.split, pd.Timestamp(m.meta["end"]).ceil("min")
    recs = m.metric_anomalies(lo, hi)
    windows = [(pd.Timestamp(s["precursor_start"]) - 30 * MIN, pd.Timestamp(s["end"]) + 60 * MIN) for s in scenarios]
    windows += [(pd.Timestamp(x["start"]) - 5 * MIN, pd.Timestamp(x["end"]) + 30 * MIN) for x in links]
    false = [r for r in recs if not r["benign_load"] and
             not any(pd.Timestamp(r["start"]) < b and pd.Timestamp(r["end"]) > a for a, b in windows)]
    days = (hi - lo) / pd.Timedelta(days=1)
    rng = np.random.default_rng(1)
    nows, badges = [], 0
    while len(nows) < 200:                       # forecaster badges at random quiet moments
        t = lo + (hi - lo) * float(rng.random())
        t = t.floor("min")
        if not any(a <= t <= b for a, b in windows):
            nows.append(t)
    for t in nows:
        badges += any(v["forecast"] for v in m.health_snapshot(t).values())
    return {"metric_false_alarms_per_day": round(len(false) / days, 3), "false_alarm_records": len(false),
            "test_days": round(days, 1), "quiet_snapshots_with_forecast_badge": badges, "quiet_snapshots": len(nows)}


def bgl_resolution(m):
    meta = m.meta
    eps = load_episodes(m.p, meta)
    split, end = m.split, pd.Timestamp(meta["end"]).ceil("5min")
    det = pd.read_parquet(m.p.det)
    det = det[det["hour"] >= split]
    five = []
    for kind in ("all", "midplane"):
        w, long = m._five_frames(split, end, kind)
        d, _ = m.detect_d2_5min(w, long, kind)
        five.append(d)
    five = pd.concat(five, ignore_index=True)
    rows = []
    for name, d, step in (("D2 hourly", det, HOUR), ("D2 5-minute", five, FIVE)):
        iv = intervals(merge_windows(d, use=("d2",), step=step), step=step)
        active = d.loc[d["scope"] == "ALL", "hour"].tolist()
        for scope, sel in (("all scopes", iv), ("system-wide", iv[iv["scope"] == "ALL"])):
            r = score(f"{name}, {scope}", sel, eps, split, active, step=step)
            rows.append({k: r[k] for k in ("method", "alerts", "episode_recall", "recall_ge100", "precision",
                                           "false_alarms_per_active_day", "median_alert_ready_min")})
    return pd.DataFrame(rows)


def gb_risk(m):
    recs = read_json(m.p.anomalies, [])
    test = [r for r in recs if r["label_match"]["period"] == "test" and r["type"] != "benign_burst"]
    t = time.time()
    scored = m.score_risk([{**r, "source": "bgl"} for r in test])
    per = (time.time() - t) / max(len(test), 1)
    y = np.array([r["label_match"]["matched_pm1h"] for r in scored])
    p = np.array([r["risk"] if r["risk"] is not None else 0.0 for r in scored])
    high = np.array([r["severity"] == "High" for r in scored])
    return {"records": len(scored), "share_matching_an_episode": round(float(y.mean()), 3),
            "auc_risk_vs_label_match": round(float(roc_auc_score(y, p)), 3) if 0 < y.sum() < len(y) else None,
            "high_precision": round(float(y[high].mean()), 3) if high.any() else None,
            "high_recall": round(float(high[y].mean()), 3), "high_records": int(high.sum()),
            "seconds_per_record": round(per, 4), "contribution_method": scored[0]["risk_method"]}


def main():
    m = ModelService()
    scenarios = [s for s in json.loads(config.SCENARIOS_SIM.read_text()) if s["period"] == "TEST"]
    links = json.loads((config.OUT / "sim" / "sim_report.json").read_text())["linked_bgl_episodes"]
    det, fc, benign = scenario_tables(m, scenarios)
    fa = false_alarms(m, scenarios, links)
    res = bgl_resolution(m)
    gb = gb_risk(m)
    out = config.OUT / "serving"
    out.mkdir(parents=True, exist_ok=True)
    with pd.option_context("display.width", 250):
        for title, t in (("SCENARIO DETECTION (simulated, TEST)", det), ("FORECASTER (root metric)", fc),
                         ("BENIGN BURSTS", benign), ("BGL: 5-minute vs hourly D2 (TEST)", res)):
            print(f"\n{title}\n{t.to_string(index=False)}")
    summary = det.groupby("difficulty").agg(scenarios=("id", "size"), detected=("detected", "sum"), root_flagged=("root_flagged", "sum"),
                                            median_min_before_failure=("alert_before_failure_min", "median"))
    summary["forecast_with_lead"] = fc.assign(ok=fc["lead_before_breach_min"] > 0).groupby("difficulty")["ok"].sum()
    print("\nEASY vs HARD\n" + summary.to_string())
    print("\nFALSE ALARMS", fa, "\nGB RISK", gb)
    pd.concat([det.assign(table="scenario"), fc.assign(table="forecast"), benign.assign(table="benign"),
               res.assign(table="bgl_resolution"), pd.DataFrame([fa]).assign(table="false_alarms"),
               pd.DataFrame([gb]).assign(table="gb_risk")], ignore_index=True).to_csv(out / "eval_phase_a.csv", index=False)
    (out / "eval_phase_a.json").write_text(json.dumps({
        "scenario_detection": det.to_dict("records"), "forecast": fc.to_dict("records"), "benign": benign.to_dict("records"),
        "false_alarms": fa, "bgl_resolution": res.to_dict("records"), "gb_risk": gb,
        "tool_specs": m.describe()}, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()

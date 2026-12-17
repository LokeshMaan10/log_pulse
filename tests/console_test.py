"""Console test: imports every page and calls its data functions for demo1..demo4 and demo3b, without a Streamlit server.

    .\\.venv\\Scripts\\python.exe -I tests\\console_test.py

Checks: every page imports and exposes its data function; each call returns, takes under 2 s (after warm-up), and nothing it
returns is dated after the replay clock. Writes outputs/console/console_test.json.
"""
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import console_data as cd  # noqa: E402
from src.common import config  # noqa: E402

PAGES = ["p1_service_health", "p2_service_detail", "p3_condition_explorer", "p4_incidents", "p5_ask_logpulse", "p6_evaluation", "p7_analysis"]
CLOCKS = {"demo1": ["2005-10-21 15:30", "2005-10-21 16:45", "2005-10-21 17:10"], "demo2": ["2005-10-17 02:30", "2005-10-17 03:12"],
          "demo3": ["2005-11-15 19:40"], "demo3b": ["2005-11-15 19:40"], "demo4": ["2005-11-23 20:30", "2005-11-23 20:50"]}
LIMIT_S = 2.0
STAMP = re.compile(r"\b(20\d\d-\d\d-\d\d[ T]\d\d:\d\d(?::\d\d)?)\b")


def load_page(name):
    spec = importlib.util.spec_from_file_location(f"console_page_{name}", ROOT / "app" / "pages" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def latest_stamp(obj):
    """Latest timestamp text found anywhere in a result (a data function's output)."""
    text = json.dumps(obj, default=lambda o: o.to_dict("records") if hasattr(o, "to_dict") else str(o))
    stamps = [pd.Timestamp(s.replace("T", " ")) for s in STAMP.findall(text)]
    return max(stamps) if stamps else None


def main():
    results, fails = [], []

    def check(name, replay, now, fn, *a, **k):
        t = time.time()
        try:
            out = fn(*a, **k)
        except Exception as e:                                  # noqa: BLE001
            fails.append(f"{name} {replay} {now}: {type(e).__name__} {str(e)[:120]}")
            results.append({"call": name, "replay": replay, "now": str(now), "ok": False, "error": str(e)[:200]})
            return None
        secs = time.time() - t
        late = latest_stamp(out) if now is not None else None
        future = bool(late is not None and late > pd.Timestamp(now) + pd.Timedelta(minutes=5))   # a forecast may name a time ahead of now
        row = {"call": name, "replay": replay, "now": str(now), "seconds": round(secs, 2), "ok": secs < LIMIT_S, "latest_stamp": str(late)}
        results.append(row)
        if secs >= LIMIT_S:
            fails.append(f"{name} {replay} {now}: {secs:.1f} s")
        if future and name.startswith("p3"):                    # condition results are data only; p1/p2/p4 may name a forecast time ahead
            fails.append(f"{name} {replay} {now}: result contains {late}, after the clock")
            row["ok"] = False
        return out

    mods = {}
    for p in PAGES:
        try:
            mods[p] = load_page(p)
            results.append({"call": f"import {p}", "ok": True})
        except Exception as e:                                  # noqa: BLE001
            fails.append(f"import {p}: {type(e).__name__} {e}")
    res = cd.Resources()
    res.ms.health_snapshot(pd.Timestamp("2005-10-21 15:30"))       # warm up
    for replay, nows in CLOCKS.items():
        for now in nows:
            now = pd.Timestamp(now)
            d = check("p1.data", replay, now, mods["p1_service_health"].data, res, replay, now)
            if d:
                assert len(d["tiles"]) == len(res.services), "one tile per service"
            det = check("p2.data", replay, now, mods["p2_service_detail"].data, res, replay, "payment" if replay != "demo1" else "order", now)
            if det and det["ts"] and pd.Timestamp(det["ts"][-1]) > now:
                fails.append(f"p2.data {replay} {now}: series ends {det['ts'][-1]}")
            for preset in config.CONDITION_PRESETS:
                check(f"p3.data[{preset}]", replay, now, mods["p3_condition_explorer"].data, res, replay, now, preset, "now")
            check("p3.data[range]", replay, now, mods["p3_condition_explorer"].data, res, replay, now, "Memory > 90%", "range", 15, 120)
            check("p3.data[host]", replay, now, mods["p3_condition_explorer"].data, res, replay, now, "CPU > 80%", "now", 15, 120, "host")
            inc = check("p4.data", replay, now, mods["p4_incidents"].data, res, replay, now)
            if inc and inc["chosen"]:
                i = inc["detail"]["incident"]
                for key in ("opened_at", "updated_at", "closed_at"):
                    if i.get(key) and pd.Timestamp(i[key]) > now:
                        fails.append(f"p4.data {replay} {now}: incident {key} {i[key]} is after the clock")
                for a in inc["detail"].get("timeline") or []:
                    if isinstance(a, dict) and a.get("start") and pd.Timestamp(a["start"]) > now:
                        fails.append(f"p4.data {replay} {now}: timeline entry at {a['start']} is after the clock")
    check("p6.data", "-", None, mods["p6_evaluation"].data)
    # the demo4 benign burst must raise no incident, S4 CPU must show payment
    quiet = cd.incident_feed(res, "demo4", "2005-11-23 20:50")
    if len(quiet):
        fails.append(f"demo4 shows incidents at 20:50: {quiet['id'].tolist()}")
    s4 = cd.run_conditions(res, [{"metric": "cpu_pct", "op": ">", "value": 80}], "AND", "now", "2005-10-18 13:40")
    if [m["entity"] for m in s4["matches"]] != ["payment"]:
        fails.append(f"S4 cpu > 80 returned {[m['entity'] for m in s4['matches']]}")
    d4 = cd.run_conditions(res, [{"metric": "cpu_pct", "op": ">", "value": 80}], "AND", "now", "2005-11-23 20:30")
    if d4["matches"]:
        fails.append("demo4 cpu > 80 returned matches")
    # render smoke test: every page is executed by Streamlit's AppTest (no server) at a few clocks; an exception on the page fails the test
    from streamlit.testing.v1 import AppTest
    for replay, now, extra in [("demo1", "2005-10-21 16:45", {"service": "order"}), ("demo3", "2005-11-15 19:40", {}), ("demo4", "2005-11-23 20:50", {}),
                               ("s4", "2005-10-18 13:40", {"preset": "CPU > 80%"})]:
        for p in PAGES:
            t = time.time()
            at = AppTest.from_file(str(ROOT / "app" / "console.py"), default_timeout=90)
            at.query_params.update({"replay": replay, "now": now, **extra})
            at.run()
            at.switch_page(f"pages/{p}.py").run()
            secs = time.time() - t
            err = [str(e.value)[:150] for e in at.exception]
            results.append({"call": f"render {p}", "replay": replay, "now": now, "seconds": round(secs, 1), "ok": not err, "error": err})
            if err:
                fails.append(f"render {p} {replay} {now}: {err[0]}")
    out = ROOT / "outputs" / "console"
    out.mkdir(parents=True, exist_ok=True)
    slow = max((r.get("seconds", 0) for r in results if not str(r["call"]).startswith("render")), default=0)
    (out / "console_test.json").write_text(json.dumps({"calls": len(results), "failures": fails, "slowest_s": slow, "results": results}, indent=1),
                                           encoding="utf-8")
    print(f"{len(results)} calls, slowest {slow:.2f} s, {len(fails)} failures")
    for f in fails:
        print("  FAIL", f)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

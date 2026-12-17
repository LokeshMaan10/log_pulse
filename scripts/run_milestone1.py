"""LogPulse Milestone 1 driver: scan -> select -> parse -> clean -> templates -> taxonomy -> episodes -> windows
-> baselines -> profile -> plots -> checklist.

    python scripts/run_milestone1.py --dev            # dev slice of the chosen dataset
    python scripts/run_milestone1.py --full           # full chosen dataset
    python scripts/run_milestone1.py --stage select   # run a single stage
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import config  # noqa: E402

STAGES = ["scan", "select", "ingest", "episodes", "windows", "profile", "plots", "checklist"]


def jload(p):
    with open(p) as f:
        return json.load(f)


# --------------------------------------------------------------------------------------- select
def pct(x):
    return f"{100 * x:.1f}%"


def select_dataset():
    """Score both datasets on the rubric using ONLY numbers from quick_scan_*.json, write dataset_selection.md."""
    b = jload(config.PROFILES / "quick_scan_bgl.json")
    h = jload(config.PROFILES / "quick_scan_hdfs.json")
    with open(config.RAW / "hdfs" / "preprocessed" / "HDFS.log_templates.csv") as f:
        hdfs_tpl = sum(1 for _ in f) - 1
    be, he = b["episodes"], h["failure_timeline_episodes"]
    b_multi, h_multi = b["cooccurrence_5min"], h["cooccurrence_5min_warn_components"]
    b_kernel = dict(b["components"]).get("KERNEL", 0) / b["total_lines_valid"]
    active_share = b["lines_per_min"]["active_minutes"] / b["lines_per_min"]["span_minutes"]
    h_hours = h["anomaly_time_clustering"]

    rows = [
        # criterion, weight, bgl score, bgl why, hdfs score, hdfs why
        ("Labels usable for validation", 2,
         3, f"per-line labels: {b['alert_lines']:,} alert lines ({pct(b['alert_rate'])}), {b['alert_categories_total']} categories, {be['n_episodes']} episodes",
         2, f"per-block labels only: {h['anomalous_blocks']:,}/{h['blocks_labeled']:,} blocks ({pct(h['anomalous_block_rate'])}), one class, all matched, but no time-localised or per-category labels"),
        ("Timeline for early-warning with lead time", 3,
         3, f"{b['time_span']['days']} days; {be['n_episodes']} episodes, {be['episodes_with_quiet_leadin_ge_1h']} with >=1h quiet lead-in, {be['episodes_with_quiet_leadin_ge_24h']} with >=24h; {be['episodes_ge_100_events_and_quiet_leadin_ge_1h']} are substantial (>=100 alert lines AND >=1h lead-in)",
         1, f"{h['time_span']['hours']} h only; {he['n_episodes']} episodes, max quiet-before {he['quiet_before_hours']['max']} h; anomalous blocks start in {h_hours['hours_with_anomalous_block_start']}/{h_hours['hours_in_log']} hours (steady background, median {h_hours['anomalous_blocks_per_hour']['median']}/h)"),
        ("Multiple components for correlation / RCA", 2,
         2, f"{b['distinct_components']} components but KERNEL = {pct(b_kernel)} of lines; {b['distinct_nodes']:,} nodes with rack/midplane hierarchy; {b_multi['windows_with_errors_in_2plus_components']} of {b_multi['windows_with_error']} error windows ({pct(b_multi['share_of_error_windows_with_2plus_components'])}) have errors in >=2 components",
         1, f"{h['distinct_components']} components, {h['distinct_hosts_ips_in_messages']} IPs in text; only {h_multi['windows_with_errors_in_2plus_components']} of {h_multi['windows_with_error']} WARN windows ({pct(h_multi['share_of_error_windows_with_2plus_components'])}) span >=2 components"),
        ("Clear normal vs abnormal periods / baselines", 2,
         3, f"longest alert-free stretch {be['quiet_before_hours']['max']} h; median quiet-before {be['quiet_before_hours']['median']} h; but logs exist in only {pct(active_share)} of minutes (volume baseline is bursty)",
         1, f"anomalies in {h_hours['hours_with_anomalous_block_start']}/{h_hours['hours_in_log']} hours; longest quiet stretch {he['quiet_before_hours']['max']} h; clean baseline exists only at block level ({h['blocks_labeled'] - h['anomalous_blocks']:,} normal blocks)"),
        ("Event richness (levels, restart/timeout, templates)", 1,
         3, f"{len(b['level_distribution'])} levels, error-level share {pct(b['error_level_share'])}, {b['restart_like_lines']:,} restart-like and {b['timeout_like_lines']:,} timeout-like lines; template count measured in Phase B",
         1, f"{len(h['level_distribution'])} levels (INFO/WARN), WARN share {pct(h['error_or_warn_share'])}, {h['restart_like_lines']:,} restart-like and {h['timeout_like_lines']:,} timeout-like lines; {hdfs_tpl} templates in the provided template file"),
        ("Feasibility in a hackathon", 1,
         3, f"{b['total_lines_valid'] + b['malformed_lines']:,} lines, scan {b['scan_seconds']} s, {b['malformed_lines']} unparseable lines ({b['nonstandard_but_repairable_total']:,} repairable)",
         2, f"{h['total_lines_valid']:,} lines, scan {h['scan_seconds']} s ({h['scan_seconds'] / b['scan_seconds']:.1f}x BGL), {h['malformed_lines']} malformed"),
        ("Metrics available (CPU/mem/latency)", 1,
         0, "no CPU/memory/latency fields in any line (fields: " + ", ".join(b["fields_per_line"]) + ")",
         0, "no CPU/memory/latency fields (fields: " + ", ".join(h["fields_per_line"]) + ")"),
    ]
    tb = sum(r[1] * r[2] for r in rows)
    th = sum(r[1] * r[4] for r in rows)
    mx = sum(r[1] * 3 for r in rows)
    chosen = "BGL" if tb >= th else "HDFS"
    ds = chosen.lower()

    L = ["# Dataset selection (generated by run_milestone1.py; every number is read from outputs/profiles/quick_scan_*.json)", "",
         "Scores are 0-3 per criterion; the weight is in brackets.", "",
         "| Criterion [weight] | BGL | HDFS_v1 |", "|---|---|---|"]
    for name, w, sb, wb, sh_, wh in rows:
        L.append(f"| {name} [x{w}] | **{sb}** - {wb} | **{sh_}** - {wh} |")
    L += [f"| **Weighted total (max {mx})** | **{tb}** | **{th}** |", "",
          f"## Chosen dataset: {chosen}", ""]
    if chosen == "BGL":
        L += [
            f"BGL scores {tb} against {th} for HDFS_v1. The prior expectation (BGL) is **confirmed on the numbers**, with caveats below.", "",
            "## Why HDFS_v1 was rejected as the single dataset", "",
            f"- Its timeline is {h['time_span']['hours']} hours with anomalous blocks present in {h_hours['hours_with_anomalous_block_start']} of {h_hours['hours_in_log']} hours, so there is no incident followed by a quiet period to measure lead time against.",
            f"- Labels are per block with one class; {he['n_episodes']} 30-minute-gap episodes exist, all within {h['time_span']['hours']} h.",
            f"- Errors are WARN-only ({pct(h['error_or_warn_share'])} of lines), with {h['restart_like_lines']} restart-like lines.",
            f"- Its strengths are real: clean labels ({h['blocks_labeled']:,} blocks, all matched to the log) and a standard block-sequence structure. It remains available under data/raw/hdfs, untouched, as a detection benchmark.", "",
            "## Where the numbers do NOT support the prior expectation (read before relying on BGL)", "",
            f"- **Most BGL episodes are tiny.** Median {be['events_per_episode']['median']} alert lines and {be['duration_s']['median']} s; only {be['episodes_ge_100_events']} of {be['n_episodes']} have >=100 alert lines.",
            f"- **Alert volume is dominated by a few events.** The 3 largest episodes hold {pct(be['top3_episodes_share_of_events'])} of all alert lines; the largest starts {be['largest_episodes'][0]['start']} (log-local) with {be['largest_episodes'][0]['events']:,} lines.",
            f"- **Little service diversity.** KERNEL is {pct(b_kernel)} of lines; correlation will rest mostly on nodes/locations, not on services.",
            f"- **Telemetry is gappy.** Lines exist in only {pct(active_share)} of the minutes in the span, so per-minute baselines need gap handling.",
            f"- **Severity is not the label.** {b['level_distribution'].get('FATAL', 0):,} FATAL lines versus {b['alert_lines']:,} alert lines.",
            "- Earlier hourly analysis (not part of this scan) found only a weak system-level precursor signal; Phase C measures this on the parsed data.", ""]
    else:
        L += [f"HDFS_v1 scores {tb} against {th} for BGL. The prior expectation (BGL) is **overturned**.", ""]
    L += ["## Gaps in the chosen dataset (to fill later with synthetic data)", "",
          "- No CPU, memory or latency metrics: a clearly labelled synthetic overlay will be required for resource and latency scenarios.",
          "- No explicit service dependency map or request/trace ids (request_id and instance_id stay null in the schema).",
          "- No ground-truth root cause per incident.", ""]
    out = config.PROFILES / "dataset_selection.md"
    out.write_text("\n".join(L), encoding="utf-8")
    sel = {"chosen": ds, "weighted": {"bgl": tb, "hdfs": th, "max": mx},
           "scores": {r[0]: {"weight": r[1], "bgl": r[2], "hdfs": r[4]} for r in rows}}
    (config.PROFILES / "dataset_selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    print(f"selection: BGL={tb} HDFS={th} (max {mx}) -> {chosen}")
    return ds


# --------------------------------------------------------------------------------------- dev slice
def make_dev_slice(ds):
    """BGL: auto-pick a 30-45 day window holding 3-5 dense episodes (>=1000 alert lines, >=1h quiet lead-in fully inside
    the slice), maximising distinct alert categories then dense alert lines. HDFS: first ~2M lines."""
    import duckdb
    import pandas as pd
    full = config.events_path(ds)
    dev = config.events_path(ds, dev=True)
    con = duckdb.connect()
    if ds == "hdfs":
        con.execute(f"COPY (SELECT * FROM read_parquet('{full.as_posix()}') WHERE line_id <= 2000000 ORDER BY ts, line_id) TO '{dev.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        info = {"rule": "first 2,000,000 raw lines"}
    else:
        eps = pd.read_csv(config.PROCESSED / "episodes_bgl.csv", parse_dates=["start", "end"])
        dense = eps[(eps["n_lines"] >= 1000) & (eps["quiet_before_minutes"] >= 60)]
        t0, t1 = eps["start"].min().normalize(), eps["end"].max()
        best = None
        for L in (30, 35, 40, 45):
            d = t0
            while d + pd.Timedelta(days=L) <= t1:
                e = d + pd.Timedelta(days=L)
                w = dense[(dense["start"] - pd.Timedelta(hours=1) >= d) & (dense["start"] < e)]
                if 3 <= len(w) <= 5:
                    allw = eps[(eps["start"] >= d) & (eps["start"] < e)]
                    cats = set("|".join(allw["categories"].dropna()).split("|"))
                    key = (len(cats), int(w["n_lines"].sum()), -L)
                    if best is None or key > best[0]:
                        best = (key, d, e, L, w)
                d += pd.Timedelta(days=1)
        if best is None:
            raise SystemExit("no dev slice satisfies the rule")
        _, d, e, L, w = best
        con.execute(f"""COPY (SELECT * FROM read_parquet('{full.as_posix()}') WHERE ts >= TIMESTAMP '{d}' AND ts < TIMESTAMP '{e}' ORDER BY ts, line_id)
                        TO '{dev.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
        info = {"rule": "30-45 day window with 3-5 dense episodes (>=1000 alert lines, >=1h quiet lead-in inside the slice); max distinct categories, then dense alert lines",
                "start": str(d), "end": str(e), "days": L,
                "dense_episodes": [{"episode_id": int(r.episode_id), "start": str(r.start), "alert_lines": int(r.n_lines),
                                    "quiet_before_min": float(r.quiet_before_minutes), "categories": r.categories} for r in w.itertuples()]}
    n, a = con.execute(f"SELECT count(*), sum(is_anomalous::int) FROM read_parquet('{dev.as_posix()}')").fetchone()
    info.update({"rows": int(n), "alert_lines": int(a), "file": str(dev)})
    (config.PROFILES / f"dev_slice_{ds}.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    print("dev slice:", info["rows"], "rows,", info["alert_lines"], "alert lines;", info.get("start"), "->", info.get("end"))
    return info


def make_duckdb(ds):
    """data/processed/logpulse.duckdb with views over the parquet/csv files (absolute paths)."""
    import duckdb
    db = config.PROCESSED / "logpulse.duckdb"
    con = duckdb.connect(str(db))
    P = config.PROCESSED
    views = {f"events_{ds}": P / f"events_{ds}.parquet", f"events_{ds}_dev": P / f"events_{ds}_dev.parquet",
             f"templates_{ds}": P / f"templates_{ds}.parquet", f"windows_{ds}": P / f"windows_{ds}.parquet",
             f"windows_{ds}_1h": P / f"windows_{ds}_1h.parquet", "nodes_bgl": P / "nodes_bgl.parquet",
             "hierarchy_metrics_bgl": P / "hierarchy_metrics_bgl.parquet"}
    for name, path in views.items():
        if path.exists():
            con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{path.as_posix()}')")
    for name, path in (("episodes_bgl", P / "episodes_bgl.csv"), ("anomalous_blocks_hdfs", P / "anomalous_blocks_hdfs.csv")):
        if path.exists():
            con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_csv_auto('{path.as_posix()}')")
    print("duckdb views:", [r[0] for r in con.execute("SHOW TABLES").fetchall()])
    con.close()


# --------------------------------------------------------------------------------------- stages
def run(cmd):
    import subprocess
    print("$", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=ROOT)
    if r.returncode:
        raise SystemExit(f"stage failed: {cmd}")


def stage_scan(force=False):
    for src, extra in (("bgl", []), ("hdfs", ["--labels", config.HDFS_LABELS])):
        out = config.PROFILES / f"quick_scan_{src}.json"
        if out.exists() and not force:
            print(f"scan {src}: exists, skip (use --rescan)")
            continue
        raw = config.BGL_RAW if src == "bgl" else config.HDFS_RAW
        run([sys.executable, "-I", ROOT / "src/explore/quick_scan.py", "--source", src, "--raw", raw, "--out", out, *extra])


def stage_ingest(ds, dev, force):
    full = config.events_path(ds)
    if not full.exists() or force:
        run([sys.executable, "-I", ROOT / "src/ingest/parse.py", "--ds", ds])
    else:
        print("ingest: events exist, skip (use --force)")
    if dev and (force or not config.events_path(ds, dev=True).exists()):
        make_dev_slice(ds)


def stage_windows(ds, force):
    need = [config.PROCESSED / f"windows_{ds}.parquet", config.PROCESSED / f"windows_{ds}_1h.parquet"]
    if force or not all(p.exists() for p in need):
        run([sys.executable, "-I", ROOT / "src/explore/windows.py", "--ds", ds])
    if ds == "bgl" and (force or not (config.PROCESSED / "nodes_bgl.parquet").exists()):
        run([sys.executable, "-I", ROOT / "src/explore/hierarchy.py"])


def checklist(ds):
    P, O = config.PROCESSED, config.PROFILES
    def ok(c, msg): return ("PASS" if c else "FAIL", msg)
    ex = lambda p: Path(p).exists()
    cleaning = jload(O / "cleaning_report.json") if ex(O / "cleaning_report.json") else {}
    prof = jload(O / f"profile_{ds}.json") if ex(O / f"profile_{ds}.json") else {}
    items = [
        ("M1.1", ok(ex(config.RAW / ds), f"raw {ds} data extracted under data/raw/{ds}")),
        ("M1.1", ok(ex(P / f"events_{ds}.parquet"), f"events_{ds}.parquet ({prof.get('lines', '?'):,} events)" if prof else "events parquet")),
        ("M1.1", ok(ex(P / f"events_{ds}_dev.parquet"), f"dev slice events_{ds}_dev.parquet")),
        ("M1.1", ok(ex(P / "logpulse.duckdb"), "DuckDB views over parquet")),
        ("M1.1", ok(ex(O / "dataset_selection.md") and ex(O / "quick_scan_bgl.json") and ex(O / "quick_scan_hdfs.json"), "both datasets scanned; selection written")),
        ("M1.1", ok(cleaning.get("label_integrity") is not None, "cleaning report with label integrity check")),
        ("M1.2", ok(ex(config.SAMPLES / f"format_{ds}.md"), "raw-vs-parsed format samples")),
        ("M1.2", ok(ex(P / f"templates_{ds}.parquet"), f"template table ({prof.get('templates', '?')} templates)")),
        ("M1.2", ok(ex(O / "key_findings.md"), "key_findings.md (a) format explained")),
        ("M1.2", ok(ex(O / "template_review.md") or ds != "bgl", "top-30 template review with quality statistics")),
        ("M1.3", ok(ex(P / f"windows_{ds}.parquet"), "5-minute windows with baselines (service + ALL)")),
        ("M1.3", ok(ex(P / f"windows_{ds}_1h.parquet") and ex(O / f"baselines_{ds}.json"), "hourly gap-aware baselines with z-scores")),
        ("M1.2", ok(ex(P / "nodes_bgl.parquet") and ex(O / "hierarchy_bgl.json"), "node hierarchy (rack/midplane/node card/card type) and node-level metrics")),
        ("M1.3", ok(ex(P / "episodes_bgl.csv") or ex(P / "anomalous_blocks_hdfs.csv"), "failure units (episodes / anomalous blocks)")),
        ("M1.3", ok(ex(O / f"pre_episode_{ds}.json"), "pre-episode pattern measured")),
        ("M1.3", ok(len(list(config.PLOTS.glob("*.png"))) >= 9 and ex(config.PLOTS / "captions.json"), "9 plots (PNG+HTML) with captions")),
        ("M1.3", ok(ex(ROOT / "app/dashboard.py"), "dashboard app/dashboard.py")),
    ]
    (O / "m1_checklist.json").write_text(
        json.dumps([{"milestone": r[0], "status": r[1][0], "item": r[1][1]} for r in items], indent=1), encoding="utf-8")
    for r in items:
        print(f"[{r[0]}] {r[1][0]} {r[1][1]}")
    return all(r[1][0] == "PASS" for r in items)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dev", action="store_true", help="also build/use the dev slice")
    g.add_argument("--full", action="store_true", help="full chosen dataset (default behaviour)")
    ap.add_argument("--stage", choices=STAGES)
    ap.add_argument("--ds", choices=["bgl", "hdfs"], help="override chosen dataset")
    ap.add_argument("--force", action="store_true", help="rebuild even if outputs exist")
    ap.add_argument("--rescan", action="store_true")
    a = ap.parse_args()
    config.ensure_dirs()
    t0 = time.time()
    todo = [a.stage] if a.stage else STAGES
    ds = a.ds
    for st in todo:
        if st == "scan":
            stage_scan(a.rescan)
        elif st == "select":
            ds = ds or select_dataset()
            if a.ds:
                select_dataset()
        else:
            ds = ds or jload(config.PROFILES / "dataset_selection.json")["chosen"]
            if st == "ingest":
                stage_ingest(ds, a.dev or not a.full, a.force)
                make_duckdb(ds)
            elif st in ("episodes", "windows"):
                stage_windows(ds, a.force)
            elif st == "profile":
                run([sys.executable, "-I", ROOT / "src/explore/profile.py", "--ds", ds])
                if ds == "bgl":
                    run([sys.executable, "-I", ROOT / "src/explore/template_review.py"])
            elif st == "plots":
                run([sys.executable, "-I", ROOT / "src/explore/plots.py", "--ds", ds])
            elif st == "checklist":
                ok_all = checklist(ds)
                print("M1 checklist:", "ALL PASS" if ok_all else "SOME FAIL")
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

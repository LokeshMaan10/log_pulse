"""Parse + clean + template one dataset into events parquet, in chunks (never loads a full raw file).

    python src/ingest/parse.py --ds bgl --max-lines 200000 --out data/processed/events_bgl_test.parquet
    python src/ingest/parse.py --ds bgl                      # full -> data/processed/events_bgl.parquet

Pipeline per chunk: parse -> clean -> Drain3 template ids -> parquet part. Final DuckDB pass: global chronological
sort, true-duplicate removal (same ts + host + message), template text join, label-integrity check.
Outputs: events parquet, templates_<ds>.parquet, outputs/profiles/cleaning_report.json,
outputs/samples/malformed_<ds>.txt.
"""
import argparse
import csv
import itertools
import json
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config  # noqa: E402
from src.common.schema import EVENT_SCHEMA  # noqa: E402
from src.ingest import clean as cleanmod  # noqa: E402
from src.ingest.templates import TemplateService, build_templates_table  # noqa: E402

BGL_LEVELS = {"INFO", "WARNING", "ERROR", "SEVERE", "FATAL", "FAILURE"}
HDFS_LEVELS = {"INFO", "WARN", "ERROR", "FATAL", "DEBUG"}
SAMPLE_CAP = 200


def bgl_split(line):
    """Return (10 fields, repair_tag) or (None, None). Layout:
    label unix_ts date node datetime node_repeat type component level message"""
    s = line.rstrip("\n")
    p = s.split(None, 9)
    n = len(p)
    if n == 10 and p[8] in BGL_LEVELS:
        return p, None
    if n == 9 and p[8] in BGL_LEVELS:                    # valid event with an empty message
        return p + [""], "empty_message"
    if n >= 8 and p[5] == "RAS":                         # node_repeat field missing (node is '-')
        q = s.split(None, 8)
        if len(q) >= 8 and q[7] in BGL_LEVELS:
            q = q[:5] + [q[3]] + q[5:]
            if len(q) == 9:
                q.append("")
            return q, "missing_node_field"
    return None, None


def hdfs_split(line):
    """date time pid level component: message  (component carries a trailing colon)"""
    s = line.rstrip("\n")
    p = s.split(None, 5)
    if len(p) == 6 and p[3] in HDFS_LEVELS:
        return p, None
    if len(p) == 5 and p[3] in HDFS_LEVELS:
        return p + [""], "empty_message"
    return None, None


def iter_chunks(ds, path, chunk_lines, max_lines, mal):
    """Yield raw parsed DataFrames. `mal` collects malformed/repair counts and samples."""
    split = bgl_split if ds == "bgl" else hdfs_split
    cols = (["label_raw", "unix_ts", "date", "node", "dt_str", "node2", "type", "component", "level_raw", "message"]
            if ds == "bgl" else ["date", "time", "pid", "level_raw", "component", "message"])
    lineno = 0
    with open(path, "r", errors="replace") as f:
        while True:
            lines = list(itertools.islice(f, chunk_lines))
            if not lines:
                break
            rows, ids = [], []
            for line in lines:
                lineno += 1
                if max_lines and lineno > max_lines:
                    break
                p, repair = split(line)
                if p is None:
                    mal["unparseable"] += 1
                    if len(mal["samples"]) < SAMPLE_CAP:
                        mal["samples"].append((lineno, line.rstrip("\n")[:300]))
                    continue
                if repair:
                    mal["repaired"][repair] += 1
                    if len(mal["repair_samples"]) < SAMPLE_CAP and mal["repaired"][repair] <= 20:
                        mal["repair_samples"].append((lineno, repair, line.rstrip("\n")[:300]))
                rows.append(p); ids.append(lineno)
            if rows:
                df = pd.DataFrame(rows, columns=cols)
                df["line_id"] = ids
                if ds == "bgl":
                    df["unix_ts"] = pd.to_numeric(df["unix_ts"], errors="coerce")
                    bad = df["unix_ts"].isna()
                    if bad.any():
                        mal["unparseable"] += int(bad.sum()); df = df[~bad]
                yield df
            if max_lines and lineno >= max_lines:
                break


def load_hdfs_labels(path):
    lab = {}
    with open(path) as f:
        r = csv.reader(f); next(r)
        for b, l in r:
            lab[b] = (l == "Anomaly")
    return lab


def build(ds, out_path, max_lines=0, chunk_lines=200_000, tag=""):
    t0 = time.time()
    config.ensure_dirs()
    raw = config.BGL_RAW if ds == "bgl" else config.HDFS_RAW
    parts = config.PROCESSED / f"_parts_{ds}{tag}"
    shutil.rmtree(parts, ignore_errors=True); parts.mkdir(parents=True)
    state = config.PROCESSED / f"drain_state_{ds}{tag}.bin"
    if state.exists():
        state.unlink()
    svc = TemplateService(ds, state)
    stats = cleanmod.new_stats()
    mal = {"unparseable": 0, "repaired": Counter(), "samples": [], "repair_samples": []}
    blab = load_hdfs_labels(config.HDFS_LABELS) if ds == "hdfs" else None
    n_chunks = 0
    for df in iter_chunks(ds, raw, chunk_lines, max_lines, mal):
        ev = cleanmod.clean_bgl(df, stats) if ds == "bgl" else cleanmod.clean_hdfs(df, stats, blab)
        ev["template_id"] = svc.ids_for(ev["message"])
        tbl = pa.Table.from_pandas(ev, schema=EVENT_SCHEMA.append(pa.field("line_id", pa.int64())), preserve_index=False)
        pq.write_table(tbl, parts / f"part_{n_chunks:05d}.parquet", compression="zstd")
        n_chunks += 1
        print(f"  chunk {n_chunks}: {stats['rows_out']:,} rows, templates={len(svc.miner.drain.clusters)}, "
              f"drain_calls={svc.drain_calls} ({time.time() - t0:.0f}s)", flush=True)
    svc.save()
    tpl = svc.template_text()
    pd.DataFrame({"template_id": list(tpl), "template": list(tpl.values())}).to_parquet(parts / "_tpl.parquet")

    import duckdb
    con = duckdb.connect()
    con.execute("SET preserve_insertion_order=false")
    P = (parts / "part_*.parquet").as_posix()
    T = (parts / "_tpl.parquet").as_posix()
    before = dict(con.execute(f"SELECT coalesce(label,'<null>'), count(*) FROM read_parquet('{P}') GROUP BY 1").fetchall())
    n_before = con.execute(f"SELECT count(*) FROM read_parquet('{P}')").fetchone()[0]
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = "ts, source, service, host, level, template_id, template, message, is_error, event_type, label, is_anomalous, block_ids, request_id, instance_id, line_id"
    con.execute(f"""
        COPY (
          SELECT p.ts, p.source, p.service, p.host, p.level, p.template_id, t.template, p.message, p.is_error,
                 p.event_type, p.label, p.is_anomalous, p.block_ids, p.request_id, p.instance_id, p.line_id
          FROM (SELECT *, row_number() OVER (PARTITION BY ts, host, message ORDER BY line_id) AS rn
                FROM read_parquet('{P}')) p
          JOIN read_parquet('{T}') t USING (template_id)
          WHERE p.rn = 1 ORDER BY p.ts, p.line_id
        ) TO '{out_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
    q = f"read_parquet('{out_path.as_posix()}')"
    n_after = con.execute(f"SELECT count(*) FROM {q}").fetchone()[0]
    after = dict(con.execute(f"SELECT coalesce(label,'<null>'), count(*) FROM {q} GROUP BY 1").fetchall())
    bursts = con.execute(f"SELECT count(*), coalesce(sum(c),0) FROM (SELECT ts, count(*) c FROM {q} GROUP BY ts HAVING count(*) >= 100)").fetchone()
    dup_by_label = {k: before.get(k, 0) - after.get(k, 0) for k in before if before.get(k, 0) != after.get(k, 0)}
    shutil.rmtree(parts, ignore_errors=True)

    build_templates_table(out_path, tpl, config.PROCESSED / f"templates_{ds}{tag}.parquet")
    (config.SAMPLES / f"malformed_{ds}.txt").write_text(
        f"# {ds}: {mal['unparseable']} unparseable lines (first {SAMPLE_CAP} shown), line_number<TAB>raw\n" +
        "\n".join(f"{n}\t{s}" for n, s in mal["samples"]) +
        f"\n\n# repaired (kept, not dropped): {dict(mal['repaired'])}; first examples: line_number<TAB>repair<TAB>raw\n" +
        "\n".join(f"{n}\t{r}\t{s}" for n, r, s in mal["repair_samples"]), encoding="utf-8")
    stats.pop("_max_ts", None)
    report = {
        "dataset": ds, "raw_file": str(raw), "max_lines": max_lines or None, "chunks": n_chunks,
        "lines_read_valid_or_repaired": stats["rows_in"], "unparseable_lines_dropped": mal["unparseable"],
        "nonstandard_lines_repaired_and_kept": dict(mal["repaired"]),
        "timestamp": {"fallback_to_unix_seconds": stats["ts_fallback_to_unix"], "unparseable_dropped": stats["ts_unparseable"],
                      "out_of_order_rows_before_sort": stats["out_of_order_rows"],
                      "sorted_chronologically": True,
                      "duplicate_timestamp_bursts_ge_100_rows": {"distinct_timestamps": int(bursts[0]), "rows": int(bursts[1])},
                      "note": config.BGL_TZ_NOTE if ds == "bgl" else "naive local time, second resolution"},
        "message_cleaning": {"control_char_messages_fixed": stats["control_char_messages_fixed"],
                             "whitespace_trimmed_messages": stats["whitespace_trimmed_messages"]},
        "levels": {"standardised": dict(stats["level_standardised"]), "mapped_to_UNKNOWN": stats["level_unknown"]},
        "host_unknown_set_null": stats["host_unknown_set_null"],
        "host_literal_NULL_set_null": stats.get("host_literal_NULL_set_null", 0),
        "component_name_mapping_raw_to_clean": stats["component_map"],
        "true_duplicates_removed": {"rule": "same ts + host + message; first line kept", "rows_before": n_before,
                                    "rows_after": n_after, "removed": n_before - n_after, "removed_by_label": dup_by_label},
        "label_integrity": {"before": before, "after": after,
                            "identical": before == after,
                            "explanation": ("label counts identical before and after cleaning" if before == after else
                                            "differences equal the labelled rows removed as true duplicates (see removed_by_label)")},
        "templates": svc.stats(),
        "seconds": round(time.time() - t0, 1),
    }
    rp = config.PROFILES / f"cleaning_report{tag}.json"
    rp.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(f"{ds}: {n_after:,} events -> {out_path} ({report['seconds']}s); report: {rp}")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=["bgl", "hdfs"])
    ap.add_argument("--max-lines", type=int, default=0)
    ap.add_argument("--chunk-lines", type=int, default=200_000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="", help="suffix for temp/report files (e.g. _test)")
    a = ap.parse_args()
    out = a.out or str(config.events_path(a.ds))
    build(a.ds, out, a.max_lines, a.chunk_lines, a.tag)


if __name__ == "__main__":
    main()

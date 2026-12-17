"""Merge adjacent fired windows into anomaly records with severity, evidence and a deterministic explanation."""
import argparse
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.detect.common import HOUR, Paths, read_json, write_json  # noqa: E402
from src.detect.features import BASE_COLS  # noqa: E402

DETECTORS = ("d1", "d2", "d3")
NAMES = {"d1": "D1_spike", "d2": "D2_template", "d3": "D3_iforest"}


def merge_windows(det: pd.DataFrame, use=DETECTORS, suppress=True, step=HOUR) -> pd.DataFrame:
    """Consecutive fired hours of one scope (same benign status) become one interval."""
    fired = det[[f"{d}_fired" for d in use]].any(axis=1)
    f = det[fired].copy()
    f["is_benign"] = f["benign"] if suppress else False
    f = f.sort_values(["scope", "is_benign", "hour"])
    new = (f["scope"] != f["scope"].shift()) | (f["is_benign"] != f["is_benign"].shift()) \
        | (f["hour"] - f["hour"].shift() != step)
    f["group"] = new.cumsum()
    return f


def intervals(f: pd.DataFrame, step=HOUR) -> pd.DataFrame:
    g = f.groupby("group").agg(scope=("scope", "first"), start=("hour", "min"), end=("hour", "max"),
                               benign=("is_benign", "first")).reset_index(drop=True)
    g["end"] = g["end"] + step
    return g


def severity_of(rows, fired_by, very):
    multi = bool(rows["d2_multihost"].any())
    if len(fired_by) >= 2 or multi:
        return "High"
    d = fired_by[0]
    if rows[f"{d}_score"].max() > very[d]:
        return "Medium"
    return "Low"


def type_of(rows, fired_by, benign):
    if benign:
        return "benign_burst"
    if rows["d2_multihost"].any():
        return "multi_host_failure"
    if rows["d2_rare"].any():
        return "rare_template"
    if rows["d2_surprise"].any():
        return "template_surge"
    return "error_spike" if "d1" in fired_by else "ml_outlier"


def span(items):
    items = sorted(items)
    return "" if not items else (items[0] if len(items) == 1 else f"{items[0]}–{items[-1]}")


def short(text, n=60):
    return text if len(text) <= n else text[:n].rstrip() + "…"


def explain(a, lead, total_lines):
    aff = a["affected"]
    where = ""
    if aff["n_hosts"]:
        ct = aff["card_types"]
        cards = f" (all card type {ct[0]})" if len(ct) == 1 else (f" (card types {'+'.join(ct)})" if ct else "")
        where = f" on {aff['n_hosts']:,} host{'s' if aff['n_hosts'] != 1 else ''}{cards}"
        if aff["racks"]:
            where += f" in {span(aff['racks'])}" if len(aff["racks"]) > 1 else f" in {span(aff['midplanes'])}"
    head = f"Template {lead['template_id']} '{short(lead['template'])}'"
    body = f"{head} rose from {lead['baseline']:,.0f}/h to {lead['count']:,}/h ({total_lines:,} lines){where}"
    if a["type"] == "benign_burst":
        return f"Routine burst, not raised: {body}."
    if a["type"] == "ml_outlier":
        return f"Unusual template mix at {a['scope']}; largest excess: {body}."
    tied = co_leaders(a.get("top_templates") or [], lead)          # a second message with the same count is named too
    if tied:
        body += f"; the same hour also has {len(tied)} other message(s) of the same size: " + " and ".join(f"'{short(t['template'])}'" for t in tied)
    return f"{body}."


def co_leaders(top, lead, share=0.9, min_count=100):
    """Other templates in the hour that are as large as the lead one (so a tie is named, not hidden)."""
    return [t for t in top if t["template_id"] != lead["template_id"] and t["count"] >= max(share * lead["count"], min_count)][:1]


def build(dev=False):
    p = Paths(dev)
    det = pd.read_parquet(p.det)
    thr = read_json(p.out / "thresholds.json")
    routine = set(thr["routine_template_ids"])
    longs = pd.read_parquet(p.tcounts, columns=["kind", "scope", "hour", "template_id", "cnt", "err_cnt",
                                                "base_count", "surprise"])
    feats = pd.concat([pd.read_parquet(x, columns=["scope", "hour"] + BASE_COLS + [f"{c}_med" for c in BASE_COLS]
                                       + ["new_templates"]) for x in (p.feat_all, p.feat_mid)])
    feats = feats.set_index(["scope", "hour"])
    tmpl = pd.read_parquet(p.templates, columns=["template_id", "template"]).set_index("template_id")["template"].to_dict()

    f = merge_windows(det)
    # strongest window of each interval: multi-host first, then the largest normalised score
    strength = np.zeros(len(f))
    for kind in ("all", "midplane"):
        m = (f["kind"] == kind).to_numpy()
        for d in DETECTORS:
            strength[m] += np.where(f.loc[m, f"{d}_fired"], f.loc[m, f"{d}_score"] / max(thr[kind]["very_high"][d], 1e-9), 0)
    f["strength"] = strength + np.where(f["d2_multihost"], 100 + f["d2_score"], 0)
    peaks = f.loc[f.groupby("group")["strength"].idxmax()]

    lk = longs.merge(peaks[["scope", "hour", "group", "is_benign", "d2_multihost", "d2_multi_template", "d2_rare",
                            "d2_rare_template", "d2_surprise", "d2_surprise_template"]], on=["scope", "hour"])
    lk["excess"] = (lk["cnt"] - lk["base_count"]).clip(lower=0)
    lead = np.select(
        [lk["is_benign"], lk["d2_multihost"], lk["d2_rare"], lk["d2_surprise"]],
        [lk["template_id"].isin(routine), lk["template_id"] == lk["d2_multi_template"],
         lk["template_id"] == lk["d2_rare_template"], lk["template_id"] == lk["d2_surprise_template"]],
        default=(lk["err_cnt"] > 0))
    lk["is_lead"] = lead.astype(bool)
    lk = lk.sort_values(["group", "is_lead", "excess", "cnt"], ascending=[True, False, False, False])
    top = lk.groupby("group").head(5)
    top_by = {g: x for g, x in top.groupby("group")}

    # evidence from the raw events: all hosts of the lead template, and up to 5 real lines
    leads = top.groupby("group").head(1)[["group", "scope", "template_id"]]
    hours = f[["group", "hour"]].merge(leads, on="group")
    con = duckdb.connect()
    con.register("hrs", hours)
    con.register("req", top[["group", "scope", "hour", "template_id", "is_lead", "is_benign"]].assign(
        rank=top.groupby("group").cumcount()))
    con.execute(f"""
        CREATE TEMP TABLE ev AS
        SELECT e.ts, date_trunc('hour', e.ts) AS hour, e.host, e.service, e.level, e.message, e.template_id,
               e.is_error, e.line_id, n.midplane, n.rack, n.card_type
        FROM '{p.events.as_posix()}' e LEFT JOIN '{p.nodes.as_posix()}' n ON e.host = n.host
        WHERE date_trunc('hour', e.ts) IN (SELECT DISTINCT hour FROM hrs)""")
    hosts = con.execute("""
        SELECT h."group" AS g, ev.host, ev.rack, ev.midplane, ev.card_type, count(*) AS n
        FROM hrs h JOIN ev ON ev.hour = h.hour AND ev.template_id = h.template_id
             AND (h.scope = 'ALL' OR ev.midplane = h.scope)
        GROUP BY ALL ORDER BY g, n DESC, host""").df()
    samples = con.execute("""
        SELECT g, line FROM (
          SELECT r."group" AS g,
                 strftime(ev.ts, '%Y-%m-%d %H:%M:%S.%f') || ' ' || coalesce(ev.host, '-') || ' ' || ev.service || ' '
                   || ev.level || ' ' || ev.message AS line,
                 row_number() OVER (PARTITION BY r."group" ORDER BY CASE WHEN r.is_benign THEN r.rank ELSE 0 END, ev.is_error DESC, r.rank, ev.ts, ev.line_id) AS k
          FROM req r JOIN ev ON ev.hour = r.hour AND ev.template_id = r.template_id
               AND (r.scope = 'ALL' OR ev.midplane = r.scope))
        WHERE k <= 5 ORDER BY g, k""").df()
    samples = samples.groupby("g")["line"].apply(list).to_dict()
    hosts_by = {g: x for g, x in hosts.groupby("g")}

    recs = []
    peak_by = peaks.set_index("group")
    for gid, rows in f.groupby("group"):
        pk = peak_by.loc[gid]
        scope, kind = pk["scope"], pk["kind"]
        benign = bool(pk["is_benign"])
        fired_by = [d for d in DETECTORS if rows[f"{d}_fired"].any()]
        tt = [{"template_id": int(r.template_id), "template": tmpl.get(int(r.template_id), "?"), "count": int(r.cnt),
               "baseline": float(r.base_count), "surprise": round(float(r.surprise), 2)}
              for r in top_by[gid].itertuples()]
        h = hosts_by.get(gid)
        total = int(h["n"].sum()) if h is not None else 0
        hh = h[h["host"].notna()] if h is not None else pd.DataFrame(columns=["host", "rack", "midplane", "card_type", "n"])
        affected = {"n_hosts": int(hh["host"].nunique()),
                    "card_types": sorted(hh["card_type"].dropna().unique().tolist()),
                    "racks": sorted(hh["rack"].dropna().unique().tolist()),
                    "midplanes": sorted(hh["midplane"].dropna().unique().tolist()),
                    "top_hosts": hh.nlargest(5, "n")["host"].tolist()}
        row = feats.loc[(scope, pk["hour"])]
        a = {"id": None, "scope": scope,
             "window_start": str(rows["hour"].min()), "window_end": str(rows["hour"].max() + HOUR),
             "detectors": [NAMES[d] for d in fired_by],
             "scores": {NAMES[d]: round(float(rows[f"{d}_score"].max()), 3) for d in DETECTORS},
             "severity": "Low" if benign else severity_of(rows, fired_by, thr[kind]["very_high"]),
             "type": type_of(rows, fired_by, benign),
             "baseline": {c: round(float(row[f"{c}_med"]), 1) for c in BASE_COLS},
             "observed": {**{c: int(row[c]) for c in BASE_COLS}, "new_templates": int(row["new_templates"])},
             "top_templates": tt, "sample_lines": samples.get(gid, []), "affected": affected,
             "explanation": "", "label_match": None}
        a["explanation"] = explain(a, tt[0], total)
        recs.append(a)
    recs.sort(key=lambda a: (a["window_start"], a["scope"]))
    for i, a in enumerate(recs, 1):
        a["id"] = f"A{i:05d}"
    write_json(p.anomalies, recs)
    s = pd.Series([a["type"] for a in recs]).value_counts()
    print(f"anomalies: {len(recs):,} -> " + ", ".join(f"{k}={v}" for k, v in s.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    build(ap.parse_args().dev)

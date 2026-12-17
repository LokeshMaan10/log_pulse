"""Honest early-warning analysis on TEST episodes.

For each episode with >= 1 h of quiet before it, look at [start-6h, start-30min] and compare with matched controls:
same clock time on other TEST days, no episode within +/- 6 h, same midplane, and the log not silent.
Signals read raw lines (exact timestamps) or hourly detector windows that END before start-30min, so nothing later
leaks in. Ground truth is used only to pick episode times and locations (the thing being predicted).
Bootstrap resamples whole days, because episodes cluster in time.
"""
import argparse
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.detect.common import HOUR, Paths, read_json, write_json  # noqa: E402
from src.detect.evaluate import load_episodes  # noqa: E402

LEAD = pd.Timedelta(minutes=30)
LOOKBACK = pd.Timedelta(hours=6)
RECUR = pd.Timedelta(hours=24)
HALF = (LOOKBACK - LEAD) / 2
MAX_CONTROLS = 20
N_BOOT = 2000
USEFUL_CI_LOW = 1.2
CE_PATTERNS = ("CE sym", "detected and corrected", "parity error corrected")

SIGNALS = {
    "ce_rising": "Correctable errors (CE sym, DDR / cache parity corrected) rising: more in the later half, >= 5 lines",
    "alert_like_recurrence": "Any alert-like error template in the previous 24 h",
    "new_or_rare_template": "A template with fewer than 10 TRAIN lines appears",
    "hosts_error_slope": "More hosts reporting errors in the later half than the earlier half",
    "d1_fired": "D1 statistical spike fired in a complete pre-window hour",
    "d2_fired": "D2 template pattern fired in a complete pre-window hour",
    "d3_fired": "D3 Isolation Forest fired in a complete pre-window hour",
}
NODE_SIGNALS = ("alert_like_recurrence", "ce_rising", "new_or_rare_template")
ALERT_LIKE_DEF = ("templates learned on TRAIN only, without labels: at least 90% of their lines are FATAL/FAILURE, "
                  "and they are not in the routine set (frequent on >= 30% of days)")


class Lines:
    """Time-sorted arrays for one scope, for fast slicing."""

    def __init__(self, df):
        self.t = df["ts"].to_numpy("datetime64[us]")
        self.ce = df["ce"].to_numpy(bool)
        self.al = df["alert_like"].to_numpy(bool)
        self.rare = df["rare"].to_numpy(bool)
        self.err = df["is_error"].to_numpy(bool)
        self.host = df["host_code"].to_numpy()

    def cut(self, a, b):
        return slice(np.searchsorted(self.t, np.datetime64(a, "us")), np.searchsorted(self.t, np.datetime64(b, "us"), "right"))


def signal_values(L, fired, anchor):
    hi, lo = anchor - LEAD, anchor - LOOKBACK
    mid = lo + HALF
    out = {}
    if L is None:
        out.update(ce_rising=0, alert_like_recurrence=0, new_or_rare_template=0, hosts_error_slope=0)
    else:
        first, second, whole = L.cut(lo, mid), L.cut(mid, hi), L.cut(lo, hi)
        second = slice(max(second.start, first.stop), second.stop)
        c1, c2 = L.ce[first].sum(), L.ce[second].sum()
        out["ce_rising"] = int(c2 >= 5 and c2 > c1)
        out["alert_like_recurrence"] = int(L.al[L.cut(anchor - RECUR, hi)].any())
        out["new_or_rare_template"] = int(L.rare[whole].any())
        h = [len(np.unique(L.host[s][L.err[s]])) for s in (first, second)]
        out["hosts_error_slope"] = int(h[1] > h[0])
    # hourly windows [h, h+1h) fully inside [anchor-6h, anchor-30min]
    for d in ("d1", "d2", "d3"):
        arr = fired.get(d)
        if arr is None:
            out[f"{d}_fired"] = 0
            continue
        i = np.searchsorted(arr, np.datetime64(lo, "us"))
        out[f"{d}_fired"] = int(i < len(arr) and arr[i] <= np.datetime64(hi - HOUR, "us"))
    return out


def bootstrap(per_ep, rng):
    """per_ep: DataFrame[day, hit, ctrl]. Cluster bootstrap by day."""
    g = per_ep.groupby("day").agg(hit=("hit", "sum"), ctrl=("ctrl", "sum"), n=("hit", "size"))
    a = g.to_numpy(dtype=float)
    idx = rng.integers(0, len(a), size=(N_BOOT, len(a)))
    s = a[idx].sum(axis=1)
    cov, ctl = s[:, 0] / s[:, 2], s[:, 1] / s[:, 2]
    lift = np.where(ctl > 0, cov / np.where(ctl > 0, ctl, 1), np.nan)
    lift = lift[~np.isnan(lift)]
    if len(lift) < N_BOOT * 0.9:
        return None, None
    return float(np.percentile(lift, 2.5)), float(np.percentile(lift, 97.5))


def run(dev=False):
    p = Paths(dev)
    meta = read_json(p.meta)
    split, end = pd.Timestamp(meta["split"]), pd.Timestamp(meta["end"])
    thr = read_json(p.out / "thresholds.json")
    eps = load_episodes(p, meta)
    cand = eps[(eps["start"] >= split + LOOKBACK) & (eps["quiet_before_minutes"] >= 60)
               & eps["primary_midplane"].notna()].reset_index(drop=True)

    con = duckdb.connect()
    ce = " OR ".join(f"template LIKE '%{x}%'" for x in CE_PATTERNS)
    stats = con.execute(f"""
        SELECT template_id, count(*) AS train_count, avg((level IN ('FATAL','FAILURE'))::int) AS fatal_share,
               bool_or({ce}) AS ce
        FROM '{p.events.as_posix()}' WHERE ts < ? GROUP BY 1""", [split.to_pydatetime()]).df()
    routine = set(thr["routine_template_ids"])
    alert_like = set(stats.loc[(stats["fatal_share"] >= 0.9) & ~stats["template_id"].isin(routine), "template_id"])
    common = set(stats.loc[stats["train_count"] >= 10, "template_id"])
    tm = pd.read_parquet(p.templates, columns=["template_id", "template"])
    ce_ids = set(tm.loc[tm["template"].str.contains("|".join(CE_PATTERNS), regex=True), "template_id"])
    con.register("ids", pd.DataFrame({"template_id": tm["template_id"], "ce": tm["template_id"].isin(ce_ids),
                                      "alert_like": tm["template_id"].isin(alert_like),
                                      "rare": ~tm["template_id"].isin(common)}))
    # only lines that matter: test period plus the lookback
    ev = con.execute(f"""
        SELECT e.ts, n.midplane, e.is_error, ids.ce, ids.alert_like, ids.rare,
               hash(e.host) AS host_code, e.host, e.template_id, e.line_id
        FROM '{p.events.as_posix()}' e JOIN ids USING (template_id)
        LEFT JOIN '{p.nodes.as_posix()}' n ON e.host = n.host
        WHERE e.ts >= ? ORDER BY e.ts, e.line_id""", [(split - RECUR).to_pydatetime()]).df()
    L_all = Lines(ev)
    L_mid = {m: Lines(g) for m, g in ev.dropna(subset=["midplane"]).groupby("midplane")}

    nodes = set(cand["primary_node"].dropna())
    L_node = {h: Lines(g) for h, g in ev[ev["host"].isin(nodes)].groupby("host")}

    det = pd.read_parquet(p.det, columns=["scope", "hour", "d1_fired", "d2_fired", "d3_fired", "benign"])
    det = det[~det["benign"]]
    fired = {}
    for d in ("d1", "d2", "d3"):
        for s, g in det[det[f"{d}_fired"]].groupby("scope"):
            fired.setdefault(s, {})[d] = np.sort(g["hour"].to_numpy("datetime64[us]"))

    # matched controls
    es = (eps["start"] - LOOKBACK).to_numpy("datetime64[us]")
    ee = (eps["end"] + LOOKBACK).to_numpy("datetime64[us]")
    rng = np.random.default_rng(0)

    def clean(a):
        a64 = np.datetime64(a, "us")
        if ((es <= a64) & (ee >= a64)).any():
            return False
        s = L_all.cut(a - LOOKBACK, a - LEAD)
        return s.stop > s.start

    days = (end - split).days + 1
    rows, kept = [], 0
    for e in cand.itertuples():
        anchors = [e.start + pd.Timedelta(days=k) for k in range(-days, days + 1) if k]
        anchors = [a for a in anchors if split + LOOKBACK <= a <= end and clean(a)]
        if not anchors:
            continue
        if len(anchors) > MAX_CONTROLS:
            anchors = [anchors[i] for i in rng.choice(len(anchors), MAX_CONTROLS, replace=False)]
        kept += 1
        for scope_name, key in (("ALL", "ALL"), ("same_midplane", e.primary_midplane), ("same_node", e.primary_node)):
            L = L_all if key == "ALL" else (L_mid if scope_name == "same_midplane" else L_node).get(key)
            hit = signal_values(L, fired.get(key, {}), e.start)
            ctr = [signal_values(L, fired.get(key, {}), a) for a in anchors]
            # detectors and the multi-host slope have no node-level form
            for s in (NODE_SIGNALS if scope_name == "same_node" else SIGNALS):
                rows.append({"signal": s, "scope": scope_name, "episode_id": e.episode_id, "midplane": e.primary_midplane,
                             "day": e.start.date(), "start": e.start, "hit": hit[s], "quiet": e.quiet_before_minutes,
                             "ctrl": float(np.mean([c[s] for c in ctr])), "n_controls": len(anchors)})
    r = pd.DataFrame(rows)

    table = []
    for (s, sc), g in r.groupby(["signal", "scope"], sort=False):
        cov, ctl = g["hit"].mean(), g["ctrl"].mean()
        lo, hi = bootstrap(g, np.random.default_rng(1))
        # stricter check: controls have no episode nearby, so also require the same of the episode's own pre-window
        q = g[g["quiet"] >= 360]
        slo, shi = bootstrap(q, np.random.default_rng(1)) if len(q) else (None, None)
        sl = q["hit"].mean() / q["ctrl"].mean() if len(q) and q["ctrl"].mean() > 0 else None
        verdict = "not useful"
        if lo is not None and lo > USEFUL_CI_LOW:
            verdict = "USEFUL" if slo is not None and slo > USEFUL_CI_LOW else "weak (fails 6h-quiet check)"
        table.append({"strict_episodes": len(q), "strict_lift": None if sl is None else round(sl, 2),
                      "strict_ci_low": None if slo is None else round(slo, 2),
                      "strict_ci_high": None if shi is None else round(shi, 2), "signal": s, "scope": sc, "description": SIGNALS[s], "episodes": len(g), "days": g["day"].nunique(),
                      "episodes_with_signal": int(g["hit"].sum()),
                      "distinct_midplanes_hit": g.loc[g["hit"] == 1, "midplane"].nunique(),
                      "coverage": round(cov, 3), "control_rate": round(ctl, 3),
                      "lift": round(cov / ctl, 2) if ctl > 0 else None,
                      "ci_low": None if lo is None else round(lo, 2), "ci_high": None if hi is None else round(hi, 2),
                      "verdict": verdict})
    t = pd.DataFrame(table)
    front = ["signal", "scope", "description"]
    t = t[front + [c for c in t.columns if c not in front]]
    t["_o"] = t["verdict"].map(lambda v: 0 if v == "USEFUL" else 1 if v.startswith("weak") else 2)
    t = t.sort_values(["_o", "ci_low"], ascending=[True, False], na_position="last").drop(columns="_o")
    t.to_csv(p.out / "early_signals_bgl.csv", index=False)

    # best signals, worked examples with real pre-window lines, and a before-episode profile for the chart
    best = t[t["verdict"] == "USEFUL"].sort_values("ci_low", ascending=False).head(3)
    if best.empty:          # still show the strongest weak candidates, labelled as weak
        best = t[t["verdict"].str.startswith("weak")].sort_values("ci_low", ascending=False).head(2)
    flag = {"ce_rising": "ce", "alert_like_recurrence": "alert_like", "new_or_rare_template": "rare"}
    examples = []
    for b in best.itertuples():
        g = r[(r["signal"] == b.signal) & (r["scope"] == b.scope) & (r["hit"] == 1)].sort_values("ctrl")
        g = g.drop_duplicates("midplane").head(2)
        for x in g.itertuples():
            look = RECUR if b.signal == "alert_like_recurrence" else LOOKBACK
            q = ev[(ev["ts"] >= x.start - look) & (ev["ts"] <= x.start - LEAD)]
            if b.scope == "same_midplane":
                q = q[q["midplane"] == x.midplane]
            elif b.scope == "same_node":
                q = q[q["host"] == eps.loc[eps["episode_id"] == x.episode_id, "primary_node"].iloc[0]]
            col = flag.get(b.signal)
            q = q[q[col]] if col else q[q["is_error"]]
            ids = [int(i) for i in q["line_id"].tail(5)]
            lines = []
            if ids:
                lines = [l[0] for l in con.execute(f"""
                    SELECT strftime(ts, '%Y-%m-%d %H:%M:%S.%f') || ' ' || coalesce(host, '-') || ' ' || service || ' '
                           || level || ' ' || message FROM '{p.events.as_posix()}'
                    WHERE line_id IN ({",".join(map(str, ids))}) ORDER BY ts""").fetchall()]
            examples.append({"signal": b.signal, "verdict": b.verdict, "scope": b.scope, "episode_id": int(x.episode_id),
                             "midplane": x.midplane, "episode_start": str(x.start),
                             "signal_value_episode": int(x.hit), "signal_rate_in_controls": round(float(x.ctrl), 3),
                             "n_controls": int(x.n_controls), "matching_lines_in_window": int(len(q)),
                             "pre_window_lines": lines})
    write_json(p.out / "early_signal_examples.json", examples)

    # hourly profile before episodes vs controls for the strongest signal (by CI low), same population
    top = t.dropna(subset=["ci_low"]).sort_values("ci_low", ascending=False).iloc[0]
    col = flag.get(top["signal"], "is_error" if top["signal"] == "hosts_error_slope" else None)
    profile = {"signal": top["signal"], "scope": top["scope"], "verdict": top["verdict"], "points": []}
    if col is None:
        col = "is_error"
    profile["measure"] = {"ce": "correctable-error lines", "alert_like": "alert-like error lines",
                          "rare": "rare-template lines", "is_error": "error lines"}[col]
    sel = r[(r["signal"] == top["signal"]) & (r["scope"] == top["scope"])]
    acc = {"episode": np.zeros(24), "control": np.zeros(24)}
    n = {"episode": 0, "control": 0}
    crng = np.random.default_rng(0)
    for x in sel.itertuples():
        L = L_all if top["scope"] == "ALL" else L_mid.get(x.midplane)
        if top["scope"] == "same_node":
            L = L_node.get(eps.loc[eps["episode_id"] == x.episode_id, "primary_node"].iloc[0])
        anchors = [x.start + pd.Timedelta(days=k) for k in range(-days, days + 1) if k]
        anchors = [a for a in anchors if split + LOOKBACK <= a <= end and clean(a)]
        anchors = [anchors[i] for i in crng.choice(len(anchors), min(5, len(anchors)), replace=False)]
        for kind, a in [("episode", x.start)] + [("control", a) for a in anchors]:
            n[kind] += 1
            if L is None:
                continue
            arr = {"ce": L.ce, "alert_like": L.al, "rare": L.rare, "is_error": L.err}[col]
            for h in range(24):
                s = L.cut(a - (24 - h) * HOUR, a - (23 - h) * HOUR)
                acc[kind][h] += bool(arr[s].any())
    for h in range(24):
        for kind in acc:
            profile["points"].append({"hours_before": 24 - h, "group": kind,
                                      "share_with_lines": round(acc[kind][h] / max(n[kind], 1), 3)})
    write_json(p.out / "early_signal_profile.json", profile)
    write_json(p.out / "early_signals_meta.json", {
        "episodes_tested": kept, "episodes_eligible": int(len(cand)), "alert_like_definition": ALERT_LIKE_DEF,
        "alert_like_templates": len(alert_like), "pre_window": "[start-6h, start-30min]",
        "recurrence_window": "[start-24h, start-30min]", "useful_rule": ("bootstrap 95% CI lower bound of lift > 1.2, both on all episodes with >= 1 h quiet and on the "
                        "stricter subset with >= 6 h quiet (no earlier episode inside the pre-window)"),
        "signals_tested": len(t), "caveat": f"{len(t)} tests, no multiple-comparison correction; template ids were mined on the full log"})
    print(f"early signals: {kept} TEST episodes with >= 1 h quiet; {int((t['verdict'] == 'USEFUL').sum())} USEFUL of {len(t)}")
    print(t[["signal", "scope", "coverage", "control_rate", "lift", "ci_low", "ci_high", "strict_lift",
             "strict_ci_low", "verdict"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    run(ap.parse_args().dev)

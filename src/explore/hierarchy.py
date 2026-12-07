"""BGL node hierarchy: split the node id into rack / midplane / node card / card type / slot / unit and compute
node-level and roll-up metrics.

    python src/explore/hierarchy.py [--events data/processed/events_bgl.parquet]

Id shapes found in the data (see outputs/profiles/hierarchy_bgl.json -> id_shapes):
    Rrr-Mm-Nn-C:Jss-Uuu   card on a node card, card_type C   (n is 0-9 or A-F)
    Rrr-Mm-Nn-I:Jss-Uuu   card on a node card, card_type I
    Rrr-Mm-Nn             node card
    Rrr-Mm-Ln[-Uuu-A]     link card (optionally a chip on it)
    Rrr-Mm-S              service card
    Rrr-Mm / Rrr          midplane / rack
Reading C as compute card and I as I/O card follows the BGL naming convention; it is not verified inside this repo.

Outputs: data/processed/nodes_bgl.parquet (one row per host: hierarchy + metrics),
         data/processed/hierarchy_metrics_bgl.parquet (roll-ups by level), outputs/profiles/hierarchy_bgl.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config  # noqa: E402

LOC = re.compile(
    r"^R(?P<rack>\d{2})"
    r"(?:-M(?P<mid>\d))?"
    r"(?:-(?P<kind>[NLS])(?P<kidx>[0-9A-Fa-f])?)?"
    r"(?::?-?(?P<ctype>[CI]):J(?P<slot>\d{2})-U(?P<unit>\d{2}))?"
    r"(?:-U(?P<lunit>\d{2})-(?P<lsfx>[A-Z]))?$")
LOC2 = re.compile(r"^R(?P<rack>\d{2})(?:-M(?P<mid>\d))?(?:-(?P<kind>[NLS])(?P<kidx>[0-9A-Fa-f])?)?(?:-(?P<ctype>[CI]):J(?P<slot>\d{2})-U(?P<unit>\d{2}))?(?:-U(?P<lunit>\d{2})-(?P<lsfx>[A-Z]))?$")


def shape(h: str) -> str:
    return re.sub(r"\d", "9", re.sub(r"(?<=-[NL])[0-9A-Fa-f]\b", "x", h))


def parse_host(h: str) -> dict:
    m = LOC2.match(h)
    base = {"host": h, "location_level": "unparsed", "rack": None, "midplane": None, "node_card": None, "link_card": None,
            "card_type": None, "card_slot": None, "unit": None}
    if not m:
        base["location_level"] = "unknown_location" if h.upper().startswith("UNKNOWN") else "unparsed"
        return base
    g = m.groupdict()
    rack = f"R{g['rack']}"
    mid = f"{rack}-M{g['mid']}" if g["mid"] is not None else None
    base.update(rack=rack, midplane=mid)
    kind, kidx = g["kind"], g["kidx"]
    if kind == "N" and kidx is not None and mid:
        base["node_card"] = f"{mid}-N{kidx.upper()}"
    if kind == "L" and kidx is not None and mid:
        base["link_card"] = f"{mid}-L{kidx}"
    if g["ctype"]:
        base.update(card_type=g["ctype"], card_slot=f"J{g['slot']}", unit=f"U{g['unit']}", location_level="card")
    elif kind == "L":
        base.update(location_level="link_chip" if g["lunit"] else "link_card", unit=f"U{g['lunit']}" if g["lunit"] else None)
    elif kind == "S":
        base["location_level"] = "service_card"
    elif kind == "N":
        base["location_level"] = "node_card"
    elif mid:
        base["location_level"] = "midplane"
    else:
        base["location_level"] = "rack"
    return base


def build(events: Path):
    con = duckdb.connect()
    E = f"read_parquet('{events.as_posix()}')"
    m = con.execute(f"""
        SELECT host, count(*) AS lines, sum(is_error::int) AS error_lines, sum(is_anomalous::int) AS alert_lines,
               count(DISTINCT template_id) AS distinct_templates, min(ts) AS first_seen, max(ts) AS last_seen,
               count(DISTINCT date_trunc('day', ts)) AS active_days,
               string_agg(DISTINCT label, '|' ORDER BY label) FILTER (WHERE label IS NOT NULL) AS alert_categories
        FROM {E} WHERE host IS NOT NULL GROUP BY host""").df()
    h = pd.DataFrame([parse_host(x) for x in m["host"]])
    nodes = h.merge(m, on="host")
    nodes["alert_rate"] = nodes["alert_lines"] / nodes["lines"]
    nodes["error_rate"] = nodes["error_lines"] / nodes["lines"]
    nodes.to_parquet(config.PROCESSED / "nodes_bgl.parquet", index=False)

    # roll-ups
    roll = []
    for level, col in (("rack", "rack"), ("midplane", "midplane"), ("node_card", "node_card"), ("card_type", "card_type"), ("location_level", "location_level")):
        g = nodes.dropna(subset=[col]).groupby(col).agg(
            hosts=("host", "count"), hosts_with_alerts=("alert_lines", lambda s: int((s > 0).sum())),
            lines=("lines", "sum"), error_lines=("error_lines", "sum"), alert_lines=("alert_lines", "sum")).reset_index()
        g.insert(0, "level", level)
        g = g.rename(columns={col: "key"})
        g["alert_rate"] = g["alert_lines"] / g["lines"]
        roll.append(g)
    roll = pd.concat(roll, ignore_index=True)
    roll.to_parquet(config.PROCESSED / "hierarchy_metrics_bgl.parquet", index=False)

    known = nodes
    tot_alert = int(known["alert_lines"].sum())
    by = lambda level: roll[roll["level"] == level].sort_values("alert_lines", ascending=False)
    ct = by("card_type")
    ll = by("location_level")
    nsh = nodes["host"].map(shape).value_counts()
    shp = (nodes.assign(shape=nodes["host"].map(shape)).groupby("shape")
           .agg(hosts=("host", "count"), lines=("lines", "sum"), alert_lines=("alert_lines", "sum"))
           .sort_values("hosts", ascending=False).reset_index())
    top_hosts = nodes.sort_values("alert_lines", ascending=False).head(10)[["host", "lines", "alert_lines", "alert_categories"]]
    cum = nodes["alert_lines"].sort_values(ascending=False).cumsum() / max(1, tot_alert)
    summ = {
        "hosts": int(len(nodes)), "hosts_with_alerts": int((nodes["alert_lines"] > 0).sum()), "alert_lines_with_known_host": tot_alert,
        "racks": int(nodes["rack"].nunique()), "midplanes": int(nodes["midplane"].nunique()), "node_cards": int(nodes["node_card"].nunique()),
        "top_rack_share_of_alerts": float(by("rack").iloc[0]["alert_lines"] / tot_alert), "top_rack": by("rack").iloc[0]["key"],
        "top_midplane_share_of_alerts": float(by("midplane").iloc[0]["alert_lines"] / tot_alert), "top_midplane": by("midplane").iloc[0]["key"],
        "hosts_needed_for_50pct_alert_lines": int((cum < 0.5).sum() + 1),
        "hosts_needed_for_90pct_alert_lines": int((cum < 0.9).sum() + 1),
        "card_type": ct.to_dict("records"), "location_level": ll.to_dict("records"),
        "top_racks": by("rack").head(8).to_dict("records"), "top_midplanes": by("midplane").head(8).to_dict("records"),
        "top_hosts": top_hosts.to_dict("records"), "id_shapes": shp.to_dict("records"),
        "unparsed_hosts": nodes.loc[nodes["location_level"].isin(["unparsed", "unknown_location"]), "host"].tolist()[:20],
        "note": "card_type C/I read as compute/I-O card per BGL convention (not verified in this repo)",
    }
    (config.PROFILES / "hierarchy_bgl.json").write_text(json.dumps(summ, indent=1, default=str), encoding="utf-8")
    return nodes, roll, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default=None)
    a = ap.parse_args()
    ev = Path(a.events) if a.events else config.events_path("bgl")
    nodes, roll, s = build(ev)
    print(f"hosts {s['hosts']:,} (with alerts {s['hosts_with_alerts']:,}); racks {s['racks']}, midplanes {s['midplanes']}, node cards {s['node_cards']}; "
          f"unparsed {int((nodes['location_level'].isin(['unparsed', 'unknown_location'])).sum())}")


if __name__ == "__main__":
    main()

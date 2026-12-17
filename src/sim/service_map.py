"""SIMULATED service topology laid over real BGL midplanes.

    python src/sim/service_map.py     -> data/processed/service_map.json

BGL has no services. This mapping is invented so that the demo can talk about services; it is stored with
source="sim". Every BGL midplane carries I/O cards, so "db on the I/O midplanes" cannot single any out: each
service gets its own rack row, and db takes the first one.
"""
import json
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config  # noqa: E402

SERVICES = ["gateway", "auth", "order", "payment", "db", "queue", "worker"]
HOSTS_PER_SERVICE = 3
DEPENDENCIES = [("gateway", "auth"), ("gateway", "order"), ("order", "payment"), ("order", "db"),
                ("order", "queue"), ("queue", "worker"), ("auth", "db")]          # caller -> callee
RACK_ROWS = {"db": ["0"], "gateway": ["1"], "auth": ["2"], "order": ["3"], "payment": ["4"], "queue": ["5"],
             "worker": ["6", "7"]}


def hosts(service):
    return [f"{service}-{i}" for i in range(1, HOSTS_PER_SERVICE + 1)]


def upstream_depth(service):
    """Longest chain of callers above a service (0 = entry point). Larger means further from the user."""
    callers = [a for a, b in DEPENDENCIES if b == service]
    return 0 if not callers else 1 + max(upstream_depth(c) for c in callers)


def build():
    mids = [r[0] for r in duckdb.connect().execute(
        f"SELECT DISTINCT midplane FROM '{(config.PROCESSED / 'nodes_bgl.parquet').as_posix()}' "
        "WHERE midplane IS NOT NULL ORDER BY 1").fetchall()]
    mapping = {s: [m for m in mids if m[1] in RACK_ROWS[s]] for s in SERVICES}
    out = {"source": "sim", "services": SERVICES, "hosts": {s: hosts(s) for s in SERVICES},
           "dependencies": [{"caller": a, "callee": b} for a, b in DEPENDENCIES], "midplanes": mapping,
           "note": "Simulated topology over real BGL midplanes; all 128 midplanes host I/O cards."}
    config.SERVICE_MAP.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def midplane_to_service():
    m = json.loads(config.SERVICE_MAP.read_text(encoding="utf-8"))["midplanes"]
    return {mp: s for s, mps in m.items() for mp in mps}


if __name__ == "__main__":
    o = build()
    print({s: len(v) for s, v in o["midplanes"].items()})

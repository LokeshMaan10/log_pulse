"""Template mining with Drain3 (depth 4, sim_th 0.4), masking before mining, cache in front of Drain3.

Template id 0 is reserved for empty messages ('<EMPTY>').
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config  # noqa: E402

# Order matters: location -> ip -> block -> job -> hex -> path -> number
MASKS = [
    (re.compile(r"\bR\d{2}(?:-[A-Za-z0-9]+)+(?::[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)?"), "<LOC>"),   # BGL R00-M0-N0-C:J12-U11
    (re.compile(r"/?\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?"), "<IP>"),
    (re.compile(r"blk_-?\d+"), "<BLK>"),
    (re.compile(r"job_\d+_\d+"), "<JOB>"),
    (re.compile(r"0x[0-9a-fA-F]+"), "<HEX>"),
    (re.compile(r"(?:/[\w.\-$@+]+){2,}"), "<PATH>"),
    (re.compile(r"[-+]?\d+(?:\.\d+)?"), "<NUM>"),
]
RAW_CACHE_CAP = 2_000_000


def mask(msg: str) -> str:
    for rx, rep in MASKS:
        msg = rx.sub(rep, msg)
    return msg


class TemplateService:
    def __init__(self, ds: str, state_path: Path | None = None):
        from drain3 import TemplateMiner
        from drain3.file_persistence import FilePersistence
        from drain3.template_miner_config import TemplateMinerConfig

        cfg = TemplateMinerConfig()
        cfg.drain_depth = config.DRAIN_DEPTH
        cfg.drain_sim_th = config.DRAIN_SIM_TH
        cfg.drain_max_children = 100
        cfg.profiling_enabled = False
        cfg.snapshot_interval_minutes = 10_000
        self.state_path = state_path or (config.PROCESSED / f"drain_state_{ds}.bin")
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.miner = TemplateMiner(persistence_handler=FilePersistence(str(self.state_path)), config=cfg)
        # Saving the full state on every new/changed cluster is O(templates) each time; save once at the end.
        self._real_save = self.miner.save_state
        self.miner.save_state = lambda *a, **k: None
        self.raw_cache: dict[str, int] = {"": 0}
        self.masked_cache: dict[str, int] = {"": 0}
        self.drain_calls = 0
        self.cache_hits_raw = 0
        self.cache_hits_masked = 0

    def _assign(self, raw: str) -> int:
        tid = self.raw_cache.get(raw)
        if tid is not None:
            self.cache_hits_raw += 1
            return tid
        m = mask(raw)
        tid = self.masked_cache.get(m)
        if tid is not None:
            self.cache_hits_masked += 1
        else:
            self.drain_calls += 1
            tid = int(self.miner.add_log_message(m)["cluster_id"])
            self.masked_cache[m] = tid
        if len(self.raw_cache) < RAW_CACHE_CAP:
            self.raw_cache[raw] = tid
        return tid

    def ids_for(self, messages: pd.Series) -> np.ndarray:
        local = {u: self._assign(u) for u in messages.unique()}
        return messages.map(local).to_numpy(dtype="int32")

    def template_text(self) -> dict[int, str]:
        out = {0: "<EMPTY>"}
        for c in self.miner.drain.clusters:
            out[int(c.cluster_id)] = c.get_template()
        return out

    def save(self):
        self._real_save("final")

    def stats(self):
        return {"templates": len(self.miner.drain.clusters) + 1, "drain3_calls": self.drain_calls,
                "raw_cache_hits": self.cache_hits_raw, "masked_cache_hits": self.cache_hits_masked,
                "raw_cache_size": len(self.raw_cache), "masked_cache_size": len(self.masked_cache)}


def build_templates_table(events_parquet: Path, templates: dict[int, str], out: Path):
    """templates_<DS>.parquet: template_id, template, count, first_seen, last_seen, error_share, anomalous_share"""
    import duckdb
    con = duckdb.connect()
    df = con.execute(f"""
        SELECT template_id, count(*) AS count, min(ts) AS first_seen, max(ts) AS last_seen,
               avg(CASE WHEN is_error THEN 1.0 ELSE 0.0 END) AS error_share,
               avg(CASE WHEN is_anomalous THEN 1.0 ELSE 0.0 END) AS anomalous_share
        FROM read_parquet('{events_parquet.as_posix()}') GROUP BY template_id ORDER BY count DESC
    """).df()
    df["template"] = df["template_id"].map(templates)
    df = df[["template_id", "template", "count", "first_seen", "last_seen", "error_share", "anomalous_share"]]
    df.to_parquet(out, index=False)
    return df

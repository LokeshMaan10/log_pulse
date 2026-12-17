"""Shared paths, chronological split and the gap-aware hourly baseline used by Milestone 2."""
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config  # noqa: E402

TRAIN_FRAC = 0.6
HOUR = pd.Timedelta(hours=1)


class Paths:
    def d3_model(self, kind):
        return config.PROCESSED / f"d3_{kind}{'_dev' if self.dev else ''}.joblib"

    def __init__(self, dev=False):
        self.dev = dev
        tag = "_dev" if dev else ""
        self.events = config.events_path("bgl", dev)
        self.nodes = config.PROCESSED / "nodes_bgl.parquet"
        self.templates = config.PROCESSED / "templates_bgl.parquet"
        self.episodes = config.PROCESSED / "episodes_bgl.csv"
        self.feat_all = config.PROCESSED / f"features_bgl_all{tag}.parquet"
        self.feat_mid = config.PROCESSED / f"features_bgl_midplane{tag}.parquet"
        self.tcounts = config.PROCESSED / f"template_counts_bgl_1h{tag}.parquet"
        self.det = config.PROCESSED / f"detections_bgl{tag}.parquet"
        self.out = config.OUT / "anomalies" / "dev" if dev else config.OUT / "anomalies"
        self.out.mkdir(parents=True, exist_ok=True)
        self.meta = self.out / "meta.json"
        self.anomalies = self.out / "anomalies_bgl.json"


def read_json(p, default=None):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else ({} if default is None else default)


def write_json(p, obj):
    Path(p).write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")


def compute_split(events: Path):
    """TRAIN = first 60% of the timeline (by time, not by rows), TEST = the rest."""
    t0, t1 = duckdb.connect().execute(f"SELECT min(ts), max(ts) FROM '{events.as_posix()}'").fetchone()
    split = pd.Timestamp(t0 + (t1 - t0) * TRAIN_FRAC).floor("h")
    return pd.Timestamp(t0), pd.Timestamp(t1), split


def rolling_baseline(g: pd.DataFrame, col: str, floor=0.3, days=7):
    """Same method as M1 windows.build_hourly: trailing 7-day median/MAD of log1p over ACTIVE hours, current excluded."""
    lg = pd.Series(np.log1p(g[col].to_numpy(dtype=float)), index=g["hour"])
    r = lg.rolling(f"{days * 24}h", closed="left", min_periods=12)
    med = r.median()
    mad = r.apply(lambda x: np.median(np.abs(x - np.median(x))), raw=True)
    return med.to_numpy(), mad.to_numpy()

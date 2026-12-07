"""Paths and constants shared by all LogPulse scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # .../logpulse
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
OUT = ROOT / "outputs"
PROFILES = OUT / "profiles"
PLOTS = OUT / "plots"
SAMPLES = OUT / "samples"

BGL_RAW = RAW / "bgl" / "BGL.log"
HDFS_RAW = RAW / "hdfs" / "HDFS.log"
HDFS_LABELS = RAW / "hdfs" / "preprocessed" / "anomaly_label.csv"

EPISODE_GAP_MIN = 30          # alert gap that starts a new episode
WINDOW_MIN = {"bgl": 5, "hdfs": 1}
BASELINE_WINDOW_H = {"bgl": 24, "hdfs": 1}
DRAIN_DEPTH = 4
DRAIN_SIM_TH = 0.4

BGL_TZ_NOTE = "datetime field of BGL lines is log-local US Pacific time (daylight saving applies, so UTC-7 in summer and UTC-8 in winter); stored naive"


def ensure_dirs():
    for d in (PROCESSED, PROFILES, PLOTS, SAMPLES):
        d.mkdir(parents=True, exist_ok=True)


def events_path(ds, dev=False):
    return PROCESSED / f"events_{ds}{'_dev' if dev else ''}.parquet"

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

# ---- Phase A: simulated telemetry and serving -------------------------------------------------------
SIM_SEED = 42
ALERT_THRESHOLDS = {"cpu_pct": 80.0, "mem_pct": 90.0, "db_conn_used_pct": 85.0, "error_rate": 0.05, "queue_depth": 1000.0}
LATENCY_FACTOR = 3.0                      # latency_p95_ms breaches at LATENCY_FACTOR x the service base
SERVICE_LATENCY_BASE_MS = {"gateway": 120.0, "auth": 40.0, "order": 90.0, "payment": 150.0, "db": 20.0,
                           "queue": 10.0, "worker": 200.0}
METRICS_SIM = PROCESSED / "metrics_sim.parquet"
EVENTS_SIM = PROCESSED / "events_sim.parquet"
SCENARIOS_SIM = PROCESSED / "scenarios_sim.json"
SERVICE_MAP = PROCESSED / "service_map.json"
MODELS_DIR = OUT / "models"


# ---- Phase E: condition presets, models and agent -------------------------------------------------------
LLM_MODEL = "qwen2.5:3b"
LLM_FALLBACK = "qwen2.5:1.5b"
CONDITION_PRESETS = {
    "CPU > 80%": {"conditions": [{"metric": "cpu_pct", "op": ">", "value": 80}], "logic": "AND"},
    "Memory > 90%": {"conditions": [{"metric": "mem_pct", "op": ">", "value": 90}], "logic": "AND"},
    "Error rate > 5%": {"conditions": [{"metric": "error_rate", "op": ">", "value": 0.05}], "logic": "AND"},
    "Latency > 3x baseline": {"conditions": [{"metric": "latency_p95_ms", "op": "x_baseline>", "value": 3}], "logic": "AND"},
    "DB connections > 85%": {"conditions": [{"metric": "db_conn_used_pct", "op": ">", "value": 85}], "logic": "AND"},
    "Queue depth over limit": {"conditions": [{"metric": "queue_depth", "op": ">", "value": 1000}], "logic": "AND"},
    "Any critical": {"conditions": [{"metric": "cpu_pct", "op": ">", "value": 80}, {"metric": "mem_pct", "op": ">", "value": 90},
                                    {"metric": "error_rate", "op": ">", "value": 0.05},
                                    {"metric": "latency_p95_ms", "op": "x_baseline>", "value": 3},
                                    {"metric": "db_conn_used_pct", "op": ">", "value": 85},
                                    {"metric": "queue_depth", "op": ">", "value": 1000}], "logic": "OR"},
}


def threshold_for(service, metric):
    if metric == "latency_p95_ms":
        return LATENCY_FACTOR * SERVICE_LATENCY_BASE_MS[service]
    return ALERT_THRESHOLDS.get(metric)

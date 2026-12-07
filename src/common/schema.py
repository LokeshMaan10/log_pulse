"""Unified event schema (events.parquet). Milestone 2 detectors read exactly these columns."""
import pyarrow as pa

EVENT_COLUMNS = [
    "ts", "source", "service", "host", "level", "template_id", "template", "message",
    "is_error", "event_type", "label", "is_anomalous", "block_ids", "request_id", "instance_id",
]

EVENT_SCHEMA = pa.schema([
    ("ts", pa.timestamp("us")),
    ("source", pa.string()),            # "bgl" | "hdfs"
    ("service", pa.string()),           # BGL component | HDFS component
    ("host", pa.string()),              # BGL node | HDFS host IP (first IP in message, else null)
    ("level", pa.string()),             # upper-case, UNKNOWN if unmapped
    ("template_id", pa.int32()),
    ("template", pa.string()),
    ("message", pa.string()),
    ("is_error", pa.bool_()),
    ("event_type", pa.string()),        # error | restart | timeout | warning | info (taxonomy.py)
    ("label", pa.string()),             # BGL alert category (null if normal); HDFS 'Anomaly'/'Normal' per block, null if no block
    ("is_anomalous", pa.bool_()),
    ("block_ids", pa.list_(pa.string())),   # HDFS only, else null
    ("request_id", pa.string()),        # not present in these datasets (null)
    ("instance_id", pa.string()),       # not present in these datasets (null)
])

BGL_ERROR_LEVELS = {"ERROR", "SEVERE", "FATAL", "FAILURE"}
LEVEL_MAP = {"WARN": "WARNING", "ERR": "ERROR", "CRIT": "FATAL", "CRITICAL": "FATAL"}
KNOWN_LEVELS = {"INFO", "WARNING", "ERROR", "SEVERE", "FATAL", "FAILURE", "DEBUG"}

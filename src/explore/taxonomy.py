"""Event taxonomy. Priority: error > restart > timeout > warning > info. Hook for 'slow' (no latency in these datasets)."""
import re

import pandas as pd

RESTART_RE = re.compile(r"restart|reboot|re-?init|shutdown", re.I)
TIMEOUT_RE = re.compile(r"timeout|timed out", re.I)
SLOW_RE = None   # hook: set to a compiled regex (e.g. 'slow|took \d+ ms') when latency-bearing logs exist
WARNING_LEVELS = {"WARNING", "WARN"}


def classify(level: pd.Series, message: pd.Series, is_error: pd.Series) -> pd.Series:
    """Vectorised event_type: 'error' | 'restart' | 'timeout' | 'slow' | 'warning' | 'info'."""
    out = pd.Series("info", index=level.index, dtype="object")
    if SLOW_RE is not None:
        out[message.str.contains(SLOW_RE, na=False)] = "slow"
    out[level.isin(WARNING_LEVELS)] = "warning"
    out[message.str.contains(TIMEOUT_RE, na=False)] = "timeout"
    out[message.str.contains(RESTART_RE, na=False)] = "restart"
    out[is_error.astype(bool)] = "error"
    return out

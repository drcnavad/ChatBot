"""Agent self-improvement log: one JSON line per action in rank_agent/data/actions_log.jsonl (train, promote, reject,
features added/dropped, metric changes, horizon changes, scoring). The dashboard's AI Predict tab reads it."""
import json
from datetime import datetime
from zoneinfo import ZoneInfo

from rank_agent import config as C

CT = ZoneInfo("America/Chicago")


def log(event, summary, **fields):
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    rec = {"time_ct": datetime.now(CT).strftime("%Y-%m-%d %H:%M"), "event": event, "summary": summary, **fields}
    with open(C.ACTIONS_LOG, "a") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")
    return rec


def read(limit=None):
    if not C.ACTIONS_LOG.exists():
        return []
    rows = [json.loads(line) for line in C.ACTIONS_LOG.read_text().splitlines() if line.strip()]
    return rows[-limit:] if limit else rows


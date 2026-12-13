"""rank_agent settings and file paths.

The agent is READ-ONLY for trading: it reads the project's SQLite tables (bars_daily, balance_sheet, earnings_date) and
writes only under rank_agent/data/. It never imports order code and never places orders."""
import os
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parent
ROOT = AGENT_DIR.parent
DATA_DIR = Path(os.environ.get("RANK_AGENT_DATA") or (AGENT_DIR / "data"))
RANKINGS_DIR = DATA_DIR / "rankings"
MODELS_DIR = DATA_DIR / "models"
JOURNAL = DATA_DIR / "journal.csv"            # every day's predictions (all horizons), outcomes filled in later
ACTIONS_LOG = DATA_DIR / "actions_log.jsonl"   # what the agent did to improve itself (train / promote / reject / ...)
REGISTRY = DATA_DIR / "registry.json"          # model registry with holdout metrics
OOS_PRED = DATA_DIR / "oos_predictions.parquet"  # walk-forward out-of-sample predictions (backtest)
STOCK_STATS = DATA_DIR / "stock_stats.csv"     # per stock x horizon out-of-sample track record + best entry/exit style
TRACK_RECORD = DATA_DIR / "track_record.json"  # live journal scoring summary
REPORT = DATA_DIR / "report.md"

HORIZONS = (1, 2, 5, 10)                      # trading days: daily, 2 days, weekly, biweekly
HORIZON_NAMES = {1: "1 day", 2: "2 days", 5: "weekly (5d)", 10: "biweekly (10d)"}
COST_SIDE = 0.001                             # = backtest_engine.COST (0.1% per side)
ROUND_TRIP = 2 * COST_SIDE
MIN_BARS = 200                                # same eligibility as the live bot
FUND_LAG_DAYS = 60                            # a quarter's numbers are used only 60 calendar days after quarter end
BARS_START = "2016-01-01"
WF_FIRST_TEST = "2019-01-01"                  # walk-forward: first out-of-sample year
WF_STEP = 252                                 # retrain the walk-forward model once a year (expanding window)
HOLDOUT_DAYS = 126                            # champion/challenger comparison window (last ~6 months)
PROMOTE_MARGIN = 0.002                        # challenger must beat champion's holdout score by this much
MIN_STOCK_SAMPLES = 60                        # OOS predictions needed before a stock's own horizon record counts
TOP_N = 10
RETRAIN_EVERY_DAYS = 7                        # 'run' retrains when the current model is this old
KEEP_MODELS = 4                               # model files kept on disk (registry keeps every entry)
N_THREADS = int(os.environ.get("RANK_AGENT_THREADS", "4"))   # don't hog the Mac mini
TARGET_ATR, STOP_ATR = 1.5, 1.0               # target / stop distance in ATRs x sqrt(horizon)
PULLBACK_ATR = 0.5                            # pullback limit = close - 0.5 ATR
RANK_BUCKETS = [(1, 10), (11, 25), (26, 50), (51, 100), (101, 999)]

BUSY_WAIT_STEP_MIN = 5                        # pipeline running: wait and retry instead of skipping the day
BUSY_WAIT_MAX_MIN = 90

# Data-quality exclusions (Dec 13, 2026 scan of all 135 tradable symbols: unadjusted splits, reversing jumps, stale or
# missing stretches, zero-volume filler bars, bad wicks, and a 5-year comparison with Yahoo split-adjusted closes).
# No stock's data was found incorrect after the bad-wick repair in data.clean_bad_wicks, so the list is empty.
# Add "SYM": "reason" to keep a stock out of the agent's ranking and picks (symbols.json and the DB are never edited).
BAD_DATA_EXCLUDE = {}

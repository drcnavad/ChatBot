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
STOCK_STATS_PIT = DATA_DIR / "stock_stats_pit.csv"   # the same, point in time: one block per test year (Year column), earlier years only
PROD_BACKTEST = DATA_DIR / "production_backtest.json"  # last production-setup backtest (report.py reads / writes it)
TRACK_RECORD = DATA_DIR / "track_record.json"  # live journal scoring summary
REPORT = DATA_DIR / "report.md"

# Hold periods in trading days. Dec 13, 2026 (Chirag): 1- and 2-day holds are noise (they lose after costs) and replaced by
# 15 / 20 days; a walk-forward test of 5/10/15/20 beat the old set at every horizon. Changing this tuple retires the old
# champion model (model.retire_incompatible) and needs a fresh  python -m rank_agent train.
HORIZONS = (5, 10, 15, 20)
HORIZON_NAMES = {5: "weekly (5d)", 10: "biweekly (10d)", 15: "3 weeks (15d)", 20: "monthly (20d)"}
MAX_HORIZON = max(HORIZONS)                   # longest hold: sell dates need this many future sessions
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
# Dec 13, 2026 (Chirag): ranking = fill probability x expected return from the entry PER HOLD DAY, and the most volatile 20% of
# the day's stocks (63-day volatility, measured that day only) are ranked below everyone else. Walk-forward 2019-2026 (report.md):
# sort by per-day score alone 35.1% CAGR / Sharpe 0.98 / max drawdown -49%; with the top 20% volatile dropped 26.2% / 1.07 / -33%;
# dropping 33% (63d) 15.6% / 0.81 / -30%, (21d) 19.2% / 0.91 / -33%; equal-weight universe 28.3% / 1.20 / -38%.
RANK_PER_DAY = True
VOL_EXCLUDE_FRAC = 0.20
VOL_EXCLUDE_COL = "vol_63"
RETRAIN_EVERY_DAYS = 7                        # 'run' retrains when the current model is this old
KEEP_MODELS = 4                               # model files kept on disk (registry keeps every entry)
N_THREADS = int(os.environ.get("RANK_AGENT_THREADS", "4"))   # don't hog the Mac mini
# Robust ATR = rolling MEDIAN true range (ATR_WINDOW days): one gap/earnings day no longer inflates the bands.
# Target / stop distance = ATR multiple x sqrt(horizon), CAPPED per horizon so a very volatile stock never gets a
# 40%-away level, and floored at BAND_FLOOR x cap so a very calm stock does not get a hair-trigger level.
# Caps come from the whole universe's 2019-2026 labels (outcomes.labels mfe_h / mae_h, entry = next open):
#   target cap ~ 90th percentile of the max gain reached inside the hold (1 trade in 10 gets there); 2019-2026 universe:
#                9.1 / 13.6 / 17.1 / 20.2% for 5 / 10 / 15 / 20 days -> caps 8.5 / 12.5 / 16 / 19%
#   stop cap   ~ 15th percentile of the worst dip inside the hold, rounded out to 7 / 10 / 12 / 14% (about 1 trade in 7
#                dips past it; the exact 15th percentiles are 6.8 / 9.7 / 11.7 / 13.4%)
ATR_WINDOW = 20
TARGET_ATR, STOP_ATR = 1.5, 1.0               # target / stop distance in robust ATRs x sqrt(horizon), before the caps
TARGET_CAP = {5: 0.085, 10: 0.125, 15: 0.16, 20: 0.19}
STOP_CAP = {5: 0.07, 10: 0.10, 15: 0.12, 20: 0.14}


def _cap(table, h):
    """Cap for any hold period h: the table value, else scaled by sqrt(h) from the nearest listed horizon at or below h
    (the caps grow about like sqrt(h): 3.9% x sqrt(h) for targets), so new horizons such as 15 / 20 work without edits."""
    if h in table:
        return table[h]
    base = max((k for k in table if k <= h), default=min(table))
    return table[base] * (h / base) ** 0.5


def target_cap(h):
    return _cap(TARGET_CAP, h)


def stop_cap(h):
    return _cap(STOP_CAP, h)


BAND_FLOOR = 0.4                              # target / stop distance is at least this share of its cap
PULLBACK_ATR = 0.5                            # pullback limit = close - 0.5 robust ATR
MIN_FILL = 0.3                                # an entry style must have filled this often on model-positive days
EDGE_SHRINK = 60                              # entry-style edge is shrunk by n / (n + EDGE_SHRINK)
RANK_BUCKETS = [(1, 10), (11, 25), (26, 50), (51, 100), (101, 999)]

BUSY_WAIT_STEP_MIN = 5                        # pipeline running: wait and retry instead of skipping the day
BUSY_WAIT_MAX_MIN = 90

# Data-quality exclusions (Dec 13, 2026 scan of all 135 tradable symbols: unadjusted splits, reversing jumps, stale or
# missing stretches, zero-volume filler bars, bad wicks, and a 5-year comparison with Yahoo split-adjusted closes).
# No stock's data was found incorrect after the bad-wick repair in data.clean_bad_wicks, so the list is empty.
# Add "SYM": "reason" to keep a stock out of the agent's ranking and picks (symbols.json and the DB are never edited).
BAD_DATA_EXCLUDE = {}

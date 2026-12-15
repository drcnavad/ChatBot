"""AI Direction settings. Read-only for trading: reads bars_daily from data/stock_analysis.db, writes only ai_direction/data/."""
import os
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
ROOT = PKG_DIR.parent
DATA_DIR = Path(os.environ.get("AI_DIRECTION_DATA") or (PKG_DIR / "data"))
TABLES_DIR = DATA_DIR / "tables"            # daily output: tables/<last bar date>.csv
LATEST = DATA_DIR / "latest.csv"
VALIDATION = DATA_DIR / "validation.json"   # walk-forward validation (Brier, calibration, call returns)
OOS_FILE = DATA_DIR / "oos_predictions.csv.gz"

HORIZONS = (5, 10, 15, 20)
ROUND_TRIP = 0.002                          # 0.1% per side, same as the live bot's cost assumption
MIN_BARS = 200
BARS_START = "2016-01-01"
WF_FIRST_TEST = "2019-01-01"
WF_STEP = 126                               # walk-forward block: retrain every ~6 months (expanding window)
CAL_DAYS = 252                              # calibration slice: the last ~year of training rows (out of sample for the inner model)
UP_TH, DOWN_TH = 0.55, 0.45                  # call thresholds on calibrated P(up)
ATR_WINDOW = 20                             # robust ATR = 20-day MEDIAN true range
STOP_ATR = 1.0
STOP_CAP = {5: 0.07, 10: 0.10, 15: 0.12, 20: 0.14}
STOP_FLOOR = 0.4                            # stop distance at least this share of its cap
HIGH_CAP = {5: 0.12, 10: 0.18, 15: 0.23, 20: 0.27}   # projected high at most this far above the buy price
LOW_CAP = {5: 0.10, 10: 0.15, 15: 0.18, 20: 0.21}    # projected low at most this far below the buy price
RANGE_MIN_SAMPLES = 60                      # stock's own history needed for its own median range; else the universe median
N_THREADS = int(os.environ.get("AI_DIRECTION_THREADS", "4"))

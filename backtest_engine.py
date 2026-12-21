"""
backtest_engine.py
------------------
Point-in-time signal construction + honest portfolio backtests for the stock pipeline.

Rules enforced everywhere:
  * every feature at date t uses only bars <= t (no full-series min/max, no unconfirmed swings)
  * decisions are made at the CLOSE of day t and filled at the OPEN of day t+1
  * 0.1% cost per side on traded notional, no interest on cash
  * partial intraday bars are dropped before backtesting
  * fundamentals / sentiment have no history -> treated as UNAVAILABLE in backtests
  * QQQ / SPY / sector ETFs are benchmarks and inputs, never traded by the strategies

Fidelity limits (what the backtest does NOT model):
  * fills are modeled at the next session's open; live decides and trades at 2:30 PM CT with limit
    orders at the bid/ask, plus a 9 AM CT fill check for leftovers
  * no partial fills and no rejected orders (every modeled order fills in full at the open)
  * fractional shares (live: 2 decimals in market hours, whole shares after hours)
  * 0.1%/side cost only: no spread, no borrow fees, no corporate-action handling
  * a symbol untradable on its add day (halt) is not bought later; a delisted holding is
    liquidated at its last close on the first session with no bars

Market data only: market_data_client() (historical bars). No trading endpoints.
"""
from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import db  # noqa: E402  tables live in SQLite (db.py), not CSV files

from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
                                    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday, sunday_to_monday)
from pandas.tseries.offsets import CustomBusinessDay

import sector_mapping

log = logging.getLogger("backtest_engine")

PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS_DIR = PROJECT_ROOT / "Reports"
EASTERN = ZoneInfo("America/New_York")
# The daily bar counts as final 30 min after the 4 PM ET close (4:30 PM ET = 3:30 PM CT) for every job by default. The two
# after-close jobs that run at 3:00 PM CT (the non-decision-day refresh and the forward test) take it 5 min after the
# close instead (4:05 PM ET = 3:05 PM CT: the closing auction has printed): run_all.py sets BAR_FINAL_ENV for the
# refresh's notebook, forward_test.py passes AFTER_CLOSE_BAR_MIN. Decision days keep their 2:30 PM bar either way.
BAR_FINAL_MIN = 30
AFTER_CLOSE_BAR_MIN = 5
BAR_FINAL_ENV = "STOCK_ANALYSIS_BAR_FINAL_MIN"

COST = 0.001                 # per side
MIN_BARS = 200               # a stock is eligible once it has a full ma_200 (handles late IPOs consistently)
DATA_START = "2023-06-01"    # warm-up for ma_200 and 252-bar rescaling windows (live pipeline)
LONG_START = "2016-01-01"          # Alpaca SIP daily history floor (~2016)
BARS_REFRESH_OVERLAP_DAYS = 5       # re-fetch this many calendar days before each symbol's max date (corrections + gaps)
RS_WINDOWS = (21, 63, 126)
RS_WEIGHTS = {"stock_vs_sector": 0.6, "sector_vs_spy": 0.4}
# Live short-term RS: 10/21/63-day windows, 63-day counted twice (1:1:2) from Fri Nov 6 to Thu Dec 17, 2026;
# equal weight again from Fri Dec 18, 2026 (Chirag, Dec 17).
RS_SHORT_WINDOWS = (10, 21, 63)
MAX_WEIGHT = 0.15   # per-stock cap of equity (excess stays cash); paper_trade.MAX_ORDER_PCT matches this

# The live rules. The daily pipeline (main_signal_analysis.ipynb), the trade step (paper_trade.py) and the dashboard all
# read this one dict.
# Change a rule here, then run `python run_all.py`.
WINNER = {
    # Skip-stretched from Fri Nov 6, 2026 (locked ~12 weeks, to ~Jan 29, 2027); current fields = Fri Dec 18 rules
    # (equal 10/21/63, no sector cap). 100% "Short-term relative strength, skip stretched buys" (sleeves.py, one sleeve,
    # Reports/sleeve_ledger.json), Friday rebalance only. Pipeline / trade / dashboard all read this dict.
    "n": 10,                # top 10 equal weight (~9.9% each, 99% invested, whatever QQQ does)
    "score": "rs_short",    # 10/21/63-day relative strength, equal weight (RS_SHORT_WINDOWS; 63-day x2 until Dec 17, 2026)
    # No market filter live (Chirag, Nov 30, 2026, from Fri Dec 4): the QQQ-below-200-day half-cash mode is gone
    # (QQQ is mostly tech; the top 10 is often not). regime_symbol only feeds signal_analysis Regime_On, which the
    # paper lines with their own QQQ filter read (forward_test.REGIME_SCALE).
    "regime_symbol": "QQQ",
    "stretch_ma": 10,       # a stock more than stretch_max above its stretch_ma-day average is not newly bought
    "stretch_max": 0.15,    # (held ones kept, not topped up; leftover weight stays cash). 20-day until Nov 30, 2026; 10-day from Fri Dec 4 (Chirag)
    "min_score": 0.0,       # only stocks with a score above 0 can be picked
    "sector_cap": 1.0,      # no sector limit from Fri Dec 18, 2026 (Chirag, Dec 17); was 0.4 = max 4 per sector (replacements too)
    # Equal weight 1/n per stock, then MAX_WEIGHT (15% of equity); leftover cash stays cash.
    "buffer_rank": None,    # no rank buffer
    "rs_benchmark": "etf",  # relative strength vs the stock's sector ETF
    "calendar": "weekly",   # last session of the ISO week (Thursday when Friday is a holiday)
    "switch_days": [],
    "midweek_swap": None,   # no Mon-Thu trades (Nov 8, 2026)
    "midweek_exit_below": None,
    "midweek_exit_to_top": None,
    "max_pick_rank": None,      # initial walk is uncapped; replacements / new names are limited to rank 20 in sleeves.finalize_book
    "cap_soft": False,          # strict sector cap
    "earnings_block_days": 5,   # no new buys with earnings within 5 days (held: not topped up)
    "sleeve": False,            # no defensive sleeve (live dropped it Oct 29, 2026; sector_mapping.defensive remains for other forward Now lines)
    "earnings_day_stop": True,  # earnings_stop.py live: 5% stop on earnings day (Chirag, Nov 4, 2026; not in the backtest)
    "sleeves": {"rs_short": 1.0},
    "halves": True,
    # Rebalance: every pick is brought back to its weight unless it is within 1 point of it (paper_trade.NO_TRADE_BAND = this).
    "rebalance_band": 0.01,
    # Live execution (Chirag, Dec 21, 2026): at the Friday decision slot the sells go out, then every planned buy as a
    # GTC + extended-hours limit buy_limit_discount below the live price (works after hours / over the weekend).
    # Unfilled ones are canceled at the next session's 8:30 AM CT; at buy_after (8:35 AM CT) run_all re-runs the
    # pipeline, re-ranks on the live prices (sleeves.live_inputs) and buys that top 10 with the cash left, at the live
    # bid/ask (no sells). Always re-rank right before a purchase (retries re-check the live top 10).
    # Paper forward_test still marks the Friday close.
    "buy_after": (8, 35),
    "buy_limit_discount": 0.01,
}

TRADABLE = list(sector_mapping.tradable_symbols)
SECTOR_ETFS = list(sector_mapping.sector_etfs)
BENCHMARKS = list(sector_mapping.BENCHMARK_SYMBOLS)
SHORT_HISTORY_CSV = REPORTS_DIR / "short_history_reference.csv"   # stocks too new to score (main_signal_analysis.ipynb)

# The live rules of Oct 15, 2026 (weekly C6, relative strength + sleeve + Mon-Thu checks), before the Oct 16 switch to the
# monthly low-volatility rules. Only the tests of that machinery use it (tests/c6_rules.py); live reads WINNER.
C6_RULES_OCT15 = {
    "n": 10, "w_tech": 0.0, "score": "rs", "use_regime": True, "regime_symbol": "QQQ", "regime_scale": 0.5, "min_score": 0.0,
    "sector_cap": 1.0, "buffer_rank": None, "rs_benchmark": "etf",
    "calendar": "weekly", "switch_days": [],
    "midweek_swap": {"enter_top": None, "exit_below": None, "days": ["Mon", "Tue", "Wed", "Thu"]},
    "midweek_exit_below": 20, "midweek_exit_to_top": 10, "max_pick_rank": None, "cap_soft": False,
    "earnings_block_days": 5, "sleeve": True, "earnings_day_stop": True,
    "rebalance_band": 0.01,
}

def scored_stock_count():
    """Stocks the strategy scores: the list minus the short-history stocks of the latest run."""
    try:
        short = set(db.read_csv(SHORT_HISTORY_CSV)["Symbol"])
    except (OSError, KeyError, pd.errors.EmptyDataError):
        short = set()
    return len([s for s in TRADABLE if s not in short])

def winner_label(n_stocks):
    """(tag, name) of the live rules for n_stocks scored stocks, e.g. 'LV-M-U84' / 'C6-U91-NS-MW30R10-E5'."""
    S, mw = WINNER, WINNER.get("midweek_swap")
    if S.get("halves"):
        return (f"RS-S-U{n_stocks}", "Live: Short-term relative strength, skip stretched buys "
                "(skip-stretched from Fri Nov 6, 2026; current rules from Fri Dec 18) - "
                "10/21/63-day relative strength (equal weight from Dec 18; 63-day x2 Nov 6 - Dec 17), top 10 (no sector limit from Dec 18; max 4 per sector before) equal weight (~9.9%), 99% invested (no QQQ filter from Dec 4), Fridays only (no Mon-Thu trades); "
                f"a stock more than {S.get('stretch_max', 0.15):.0%} above its {S.get('stretch_ma', 10)}-day average is not newly bought (held ones kept, not topped up); blocked picks replaced down to rank 20 "
                f"({n_stocks} stocks)")
    if S.get("score") == "low_vol" and S.get("calendar") == "monthly":
        tag = f"LV-M-U{n_stocks}"
        name = (f"Low volatility in uptrend (monthly): the {S['n']} calmest stocks above their 200-day average, equal weight, "
                f"max {winner_max_per_sector()} per sector, rebalanced on the last trading day of the month + soft QQQ regime "
                f"({n_stocks} stocks)")
        return tag, name
    tag = f"C6-U{n_stocks}"
    if S.get("sector_cap", 0.4) >= 1.0 - 1e-12:
        name = f"C6: weekly top-{S['n']} ranking, no sector limit + soft QQQ regime ({n_stocks} stocks)"
    else:
        name = f"C6: weekly top-{S['n']} ranking, max {winner_max_per_sector()} per sector + soft QQQ regime ({n_stocks} stocks)"
    if S.get("rs_benchmark", "etf") != "etf":
        tag += {"sector_median": "-MED", "median_all": "-MEDALL"}[S["rs_benchmark"]]
        name += f' [RS vs {S["rs_benchmark"].replace("_", " ")}]'
    if S.get("sector_cap", 0.4) >= 1.0 - 1e-12:
        tag += "-NS"
        name += " [no sector limit: pure top-10 by rank]"
    elif S.get("max_pick_rank") or S.get("cap_soft"):
        tag += (f'-T{S["max_pick_rank"]}' + ("" if S.get("cap_soft") else "H")) if S.get("max_pick_rank") else "-SC"
        name += ((f' [picks from ranks 1-{S["max_pick_rank"]} only' if S.get("max_pick_rank") else " [")
                 + ("; sector cap relaxed to fill the 10 slots]" if S.get("cap_soft") else "]"))
    if mw and S.get("midweek_exit_below"):              # mid-week exit rule (the only mid-week rule live)
        top = S.get("midweek_exit_to_top")
        tag += f'-X{S["midweek_exit_below"]}' + (f"R{top}" if top else "")
        name += (f' + {"/".join(mw["days"])} exit (worse than rank {S["midweek_exit_below"]}: '
                 + (f"replace with best top-{top} not held; cash until Friday only if none is left)" if top
                    else "sell, cash until Friday)"))
    if S.get("earnings_block_days"):
        tag += f'-E{S["earnings_block_days"]}'
        name += f' + no new buys with earnings in the next {S["earnings_block_days"]} days'
    return tag, name

# Live portfolio size: the live weights (signal_analysis / strategy_picks / changes / mid-week check, read by paper_trade.py
# and the app) are the rule weights x LIVE_INVESTED, each rounded DOWN to a 2-decimal percent (9.87% = 0.0987), so a full
# portfolio sums to at most 99% and rounding can never push it over 100%. A paper line's QQQ halving is already in its
# rule weights (a regime-off week targets at most 49.5%; paper lines only - the live book has no QQQ filter since Fri Dec 4, 2026).
# The regression tests use the unscaled rule weights.
LIVE_INVESTED = 0.99

def live_weights(w):
    """Rule weights (number, Series or DataFrame of fractions) -> live weights: x LIVE_INVESTED, floored to 0.0001."""
    return np.floor(w * LIVE_INVESTED * 10_000) / 10_000

def winner_max_per_sector():
    """Max names per sector implied by WINNER (same formula as rank_targets)."""
    return max(1, int(np.floor(WINNER["sector_cap"] * WINNER["n"])))

def winner_rank_args(regime, regime_scale="winner"):
    """kwargs for rank_targets() implementing WINNER. The live rules have no market filter (Dec 4, 2026); a ruleset with
    use_regime / regime_scale (tests/c6_rules.py) or an explicit regime_scale (the paper lines) halves on regime-off days."""
    S = WINNER
    if regime_scale == "winner":
        regime_scale = S.get("regime_scale") if S.get("use_regime") else None
    return dict(n=S["n"], regime=regime if regime_scale is not None else None, min_score=S["min_score"],
                sector_cap=S["sector_cap"], buffer_rank=S["buffer_rank"], regime_scale=regime_scale,
                max_pick_rank=S.get("max_pick_rank"), cap_soft=bool(S.get("cap_soft")),
                **(dict(sleeve=list(sector_mapping.defensive)) if S.get("sleeve") else {}))

def winner_score(rs, close, ma_200, vol):
    """The live score (WINNER["score"]). "rs_short" / "rs": the relative-strength frame passed in (`rs` should already
    use RS_SHORT_WINDOWS when the live rules are on). "low_vol": 1 / 63-day volatility (calmest first) while the close
    is above its 200-day average, else -1 (below min_score: never picked)."""
    if WINNER.get("score", "rs") == "low_vol":
        return (1 / vol).where(close > ma_200, -1.0)
    return rs

def winner_rebalance_days(dates, live=True):
    """The live rebalance calendar (WINNER["calendar"]): "monthly" = the last trading day of each month (forward_test's
    "monthly": the next session is in another month) + WINNER["switch_days"]; else the weekly Friday rebalance."""
    if WINNER.get("calendar") != "monthly":
        return weekly_rebalance_days(dates, live=live)
    dates = pd.DatetimeIndex(dates)
    sw = {pd.Timestamp(x).date() for x in (WINNER.get("switch_days") or [])}
    return pd.Series([next_sessions(d, 1)[0].month != d.month or d.date() in sw for d in dates], index=dates)

WINNER["tag"], WINNER["name"] = winner_label(scored_stock_count())

def rules_version():
    """Rules version stored in signal_analysis.csv (older rows of the same version keep their BUY/SELL/HOLD)."""
    S, mw = WINNER, WINNER.get("midweek_swap")
    if S.get("halves") or S.get("score") in ("rs_short", "rs_short_63"):
        # v8 from Fri Dec 4, 2026: no QQQ half-cash filter, 10-day stretch rule (v7: Nov 6 - Nov 30)
        return "v8-rs-s" + (f"-e{S['earnings_block_days']}" if S.get("earnings_block_days") else "")
    if S.get("score") == "low_vol":
        return "v6-lv-" + str(S.get("calendar", "weekly"))
    v = f"v5-x{S.get('midweek_exit_below') or 0}" if mw else "v3"      # v5-x20r10-ns-e5: Mon-Thu exit rule, no swap
    if S.get("midweek_exit_below") and S.get("midweek_exit_to_top"):
        v += f"r{S['midweek_exit_to_top']}"
    if S.get("sector_cap", 0.4) >= 1.0 - 1e-12:
        v += "-ns"
    elif S.get("max_pick_rank"):
        v += "-t20"
    return v + (f"-e{S['earnings_block_days']}" if S.get("earnings_block_days") else "")

# ----------------------------------------------------------------------------- calendar
SPECIAL_CLOSURES = ["2025-01-09"]   # one-off full-day NYSE closures (national day of mourning); add new ones here

class NYSEHolidayCalendar(AbstractHolidayCalendar):
    """Full-day NYSE holidays + SPECIAL_CLOSURES (early closes: see is_early_close)."""
    rules = [
        *[Holiday(f"Closed {d}", year=int(d[:4]), month=int(d[5:7]), day=int(d[8:])) for d in SPECIAL_CLOSURES],
        Holiday("NewYearsDay", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("IndependenceDay", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]

NYSE_SESSION = CustomBusinessDay(calendar=NYSEHolidayCalendar())

def is_early_close(d):
    """NYSE 1 PM ET close: the day after Thanksgiving, and July 3 / Dec 24 when they fall Mon-Thu (on a Friday they
    are the observed holiday). After-hours trading then ends at 5 PM ET (4 PM CT) instead of 8 PM ET."""
    d = pd.Timestamp(d).normalize()
    thanksgiving = USThanksgivingDay.dates(f"{d.year}-11-01", f"{d.year}-11-30")[0]
    return bool(d == thanksgiving + pd.Timedelta(days=1) or ((d.month, d.day) in ((7, 3), (12, 24)) and d.weekday() < 4))

def volatility(close, window=63):
    """Rolling std of daily returns. A single missing close (e.g. a halted day) is filled with the average of its
    neighbours, so one gap no longer blanks the window for 64 sessions; the gap day itself keeps the previous day's
    value because its fill uses the next close (no lookahead)."""
    gap = close.isna() & close.shift(1).notna() & close.shift(-1).notna()
    filled = close.mask(gap, (close.shift(1) + close.shift(-1)) / 2)
    return filled.pct_change(fill_method=None).rolling(window).std().mask(gap).ffill(limit=1)

def next_sessions(after, n):
    """The n NYSE sessions strictly after `after`."""
    return pd.date_range(pd.Timestamp(after).normalize() + NYSE_SESSION, periods=n, freq=NYSE_SESSION)

# ----------------------------------------------------------------------------- data
def market_data_client():
    """Alpaca market-data client (historical bars only; no trading or account endpoints). Keys: ALPACA_LIVE_KEY_ID /
    ALPACA_LIVE_SECRET_KEY in .env (falls back to ALPACA_API_KEY / ALPACA_SECRET_KEY)."""
    import os
    from alpaca.data.historical import StockHistoricalDataClient
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
    key = os.getenv("ALPACA_LIVE_KEY_ID") or os.getenv("ALPACA_API_KEY")
    secret = os.getenv("ALPACA_LIVE_SECRET_KEY") or os.getenv("ALPACA_SECRET_KEY")
    if not key or not secret:
        raise EnvironmentError("Missing API keys. Make sure .env has ALPACA_LIVE_KEY_ID and ALPACA_LIVE_SECRET_KEY")
    return StockHistoricalDataClient(key, secret)

def fetch_daily_bars(symbols, start=DATA_START, end=None, data_client=None, retries=3):
    """Split+dividend adjusted daily bars (long format). Market-data endpoint only."""
    from alpaca.data.enums import Adjustment
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    if data_client is None:
        data_client = market_data_client()
    symbols = list(dict.fromkeys(symbols))
    # Free Alpaca plans cannot query the most recent 15 minutes of SIP data -> stop 16 minutes ago.
    end_ts = pd.Timestamp(end).to_pydatetime() if end else datetime.now(EASTERN) - timedelta(minutes=16)

    def fetch_chunk(chunk):
        """Download one chunk of symbols, retrying on errors."""
        req = StockBarsRequest(symbol_or_symbols=chunk, timeframe=TimeFrame.Day,
                               start=pd.Timestamp(start).to_pydatetime(), end=end_ts, adjustment=Adjustment.ALL)
        for attempt in range(retries):
            try:
                got = data_client.get_stock_bars(req).df
                return got.reset_index() if got is not None and len(got) else None
            except Exception as e:  # network / rate limit (HTTP 429) -> back off and retry
                if attempt == retries - 1:
                    raise RuntimeError(f"Alpaca bars failed for {chunk[:3]}... after {retries} tries: {e}") from e
                wait = 2 ** attempt * 3
                log.warning("Alpaca bars attempt %d failed (%s); retrying in %ss", attempt + 1, e, wait)
                time.sleep(wait)

    # chunks of 40 symbols, requested in parallel (3 requests for the live universe); results are kept in chunk order
    chunks = [symbols[i:i + 40] for i in range(0, len(symbols), 40)]
    with ThreadPoolExecutor(max_workers=min(4, len(chunks) or 1)) as pool:
        frames = [f for f in pool.map(fetch_chunk, chunks) if f is not None]
    if not frames:
        raise RuntimeError("Alpaca returned no bars at all - check keys / network")
    bars = pd.concat(frames, ignore_index=True).rename(columns={
        "symbol": "Symbol", "timestamp": "Date", "open": "Open", "high": "High",
        "low": "Low", "close": "Close", "volume": "Volume"})
    bars["Date"] = pd.to_datetime(bars["Date"].dt.tz_convert(EASTERN).dt.date)
    missing = sorted(set(symbols) - set(bars["Symbol"]))
    if missing:
        log.warning("No Alpaca bars for: %s", missing)
    bars = apply_history_start(bars)
    return bars[["Symbol", "Date", "Open", "High", "Low", "Close", "Volume"]].sort_values(["Symbol", "Date"]).reset_index(drop=True)

def apply_history_start(bars):
    """Drop vendor bars before sector_mapping.HISTORY_START[symbol] (e.g. NBIS before 2024-10-21 = Yandex N.V. history incl. a flat
    zero-volume 2022-24 halt). Bar counts, MAs and the 200-bar eligibility then start at the first real session: no lookahead."""
    starts = getattr(sector_mapping, "HISTORY_START", {}) or {}
    if not starts or not len(bars):
        return bars
    first = bars["Symbol"].map(lambda s: pd.Timestamp(starts[s]) if s in starts else pd.NaT)
    return bars[first.isna() | (bars["Date"] >= first)].reset_index(drop=True)

def bar_final_min():
    """Minutes after the 4 PM ET close from which today's bar counts as final: BAR_FINAL_MIN, or BAR_FINAL_ENV when a job
    sets it (the 3:00 PM CT dashboard refresh sets AFTER_CLOSE_BAR_MIN)."""
    try:
        return int(os.environ.get(BAR_FINAL_ENV, BAR_FINAL_MIN))
    except ValueError:
        return BAR_FINAL_MIN

def drop_partial_last_bar(bars, now=None, close_buffer_min=None):
    """Drop today's bar if the US session (16:00 ET + buffer, default bar_final_min()) has not finished yet - except on a
    decision day from its decision slot (2:30 PM CT) on: that decision is made on today's bar as of then (the price ~30
    min before the close)."""
    close_buffer_min = bar_final_min() if close_buffer_min is None else close_buffer_min
    now = now or datetime.now(EASTERN)
    now = now.astimezone(EASTERN) if now.tzinfo else now   # an aware time in another zone (CT) is read in ET
    today = pd.Timestamp(now.date())
    session_done = (now.hour * 60 + now.minute) >= (16 * 60 + close_buffer_min)
    if not session_done and decision_bar_ready(now):
        session_done = True
    if not session_done and (bars["Date"] == today).any():
        return bars[bars["Date"] < today].reset_index(drop=True), True
    return bars, False

DECISION_BARS_CSV = REPORTS_DIR / "decision_bars.csv"   # each decision day's 2:30 PM bar, as ratios (keep_decision_bars)
BAR_COLS = ["Open", "High", "Low", "Close", "Volume"]

def _apply_decision_bar_ratios(bars, saved):
    """Rebuild decision-day OHLCV from stored ratios x the previous session. Pure (does not write)."""
    if saved is None or not len(saved):
        return bars
    prev = bars.groupby("Symbol")[["Close", "Volume"]].shift(1)
    base = np.column_stack([prev["Close"]] * 4 + [prev["Volume"]]).astype(float)
    r = bars[["Date", "Symbol"]].merge(saved, on=["Date", "Symbol"], how="left")[BAR_COLS].to_numpy(float)
    fix = np.isfinite(r) & np.isfinite(base)
    if not fix.any():
        return bars
    vals = bars[BAR_COLS].to_numpy(float)
    vals[fix] = (r * base)[fix]
    return bars.assign(**dict(zip(BAR_COLS, vals.T)))


def _keep_decision_bars_once(bars, now=None, path=DECISION_BARS_CSV, state_path=REPORTS_DIR / "run_state.json"):
    """One attempt: maybe save today's 2:30 bar as ratios, then rebuild stored decision days. Raises on failure."""
    now = now or datetime.now(EASTERN)
    et = now.astimezone(EASTERN) if now.tzinfo else now
    today, path = pd.Timestamp(et.date()), Path(path)
    prev = bars.groupby("Symbol")[["Close", "Volume"]].shift(1)
    base = np.column_stack([prev["Close"]] * 4 + [prev["Volume"]]).astype(float)
    saved = db.read_csv(path, parse_dates=["Date"]) if db.exists(path) else pd.DataFrame(columns=["Date", "Symbol", *BAR_COLS])
    state = json.loads(Path(state_path).read_text()) if Path(state_path).exists() else {}
    traded = str(state.get("last_decision") or "") >= str(today.date())
    live = bars["Date"].eq(today) & (decision_bar_ready(now) and et.hour * 60 + et.minute < 16 * 60 + 30 and not traded)
    if live.any():   # the 2:30 run: save today's bar (it is the bar being traded, so it is used as is)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = bars.loc[live, BAR_COLS].to_numpy(float) / base[live.to_numpy()]
        new = bars.loc[live, ["Date", "Symbol"]].assign(**dict(zip(BAR_COLS, ratio.T)))
        saved = pd.concat([saved[saved["Date"] != today], new]) if len(saved) else new
        saved.pipe(db.to_csv, path, index=False)          # one SQLite transaction (all or nothing)
        saved = saved[saved["Date"] != today]
    return _apply_decision_bar_ratios(bars, saved)


def keep_decision_bars(bars, now=None, path=DECISION_BARS_CSV, state_path=REPORTS_DIR / "run_state.json"):
    """Every decision day keeps the bar its 2:30 PM CT run traded on, not the final close, so later runs rebuild the same
    decision and the strategy record matches the account. The 2:30 run (today's bar before the close, decision not traded
    yet) saves today's bar as ratios to the previous session: prices / previous close, volume / previous volume. Ratios stay
    right after splits and dividends. Every run rebuilds the saved days from them.

    Retries twice after a failure. Still failing: logs a loud ERROR, does not rewrite the stored ratio file, and tries
    once more to apply whatever ratios are already stored. If that apply also fails, returns `bars` unchanged (the 2:30
    run still has today's live bar in `bars`, so Friday trading is not blocked). Official closes are never written over
    the stored decision-day file."""
    last_err = None
    for attempt in range(1, 4):
        try:
            return _keep_decision_bars_once(bars, now=now, path=path, state_path=state_path)
        except Exception as e:
            last_err = e
            log.warning("decision bars attempt %s/3 failed: %s", attempt, e)
    msg = (f"ERROR: decision bars ({path}) failed after 3 tries ({type(last_err).__name__}: {last_err}). "
           "Not rewriting the stored decision-day file. Trying to rebuild from the ratios already stored.")
    log.error(msg)
    print(msg, flush=True)
    try:
        saved = db.read_csv(path, parse_dates=["Date"]) if db.exists(path) else None
        if saved is not None and len(saved):
            return _apply_decision_bar_ratios(bars, saved)
    except Exception as e:
        msg2 = (f"ERROR: could not apply stored decision-day ratios ({type(e).__name__}: {e}). "
                "Returning input bars unchanged (Friday trading is not blocked).")
        log.error(msg2)
        print(msg2, flush=True)
    return bars

def load_long_bars(symbols=None, start=None, end=None):
    """Daily OHLCV from the SQLite bars_daily table (single source of truth). Same columns as fetch_daily_bars."""
    return db.load_bars(symbols=symbols, start=start, end=end)

# Relative Close drift on the overlap window that triggers a full-history restatement for that symbol.
# Alpaca Adjustment.ALL restates every prior close after a split or dividend; append-only IGNORE would keep the
# pre-event prices forever. 0.05% catches real corporate-action restatements and ignores SIP penny noise.
ADJUSTMENT_DRIFT_TOL = 0.0005

def restate_daily_bars(symbols=None, start=LONG_START, data_client=None, close_buffer_min=None):
    """Replace stored OHLCV for `symbols` with a fresh Alpaca Adjustment.ALL fetch from `start`.

    Use after backup when corporate actions (or a one-shot repair) require restating history. Daily freshness
    stays on refresh_daily_bars (append-only + short overlap REPLACE); this is the explicit full rewrite.
    Returns the symbols that were rewritten.
    """
    symbols = list(dict.fromkeys(symbols if symbols is not None else (TRADABLE + BENCHMARKS + SECTOR_ETFS)))
    if not symbols:
        return []
    try:
        bars = fetch_daily_bars(symbols, start=start, data_client=data_client)
    except Exception as e:
        raise RuntimeError(f"bars_daily restate failed for {symbols[:5]}{'...' if len(symbols) > 5 else ''}: {e}") from e
    bars, _ = drop_partial_last_bar(bars, close_buffer_min=close_buffer_min)
    if not len(bars):
        return []
    # REPLACE every fetched date (history + newest session)
    db.append_bars(bars, replace_from=pd.Timestamp(start))
    log.warning("bars_daily: restated %d symbols from %s (%d rows)", bars["Symbol"].nunique(), start, len(bars))
    return sorted(set(bars["Symbol"]))

def _adjustment_drift_symbols(fetched, stored_max_by, overlap_days, tol=ADJUSTMENT_DRIFT_TOL):
    """Symbols whose overlap closes disagree with bars_daily by more than `tol` (median relative |diff|).

    Compares only settled overlap dates (not the newest session, which may still be partial). A near-constant
    ratio across the overlap means Alpaca restated Adjustment.ALL after a split/dividend and bars_daily is stale.
    """
    if fetched is None or not len(fetched) or not stored_max_by:
        return []
    newest = fetched["Date"].max()
    settled = fetched[fetched["Date"] < newest]
    if not len(settled):
        return []
    # Load the overlapping stored rows once
    syms = sorted(set(settled["Symbol"]) & set(stored_max_by))
    if not syms:
        return []
    cut = min(pd.Timestamp(stored_max_by[s]) - pd.Timedelta(days=overlap_days) for s in syms)
    old = db.load_bars(symbols=syms, start=cut)
    if not len(old):
        return []
    m = settled.merge(old[["Symbol", "Date", "Close"]], on=["Symbol", "Date"], suffixes=("_new", "_old"))
    if not len(m):
        return []
    m["rel"] = (m["Close_new"] / m["Close_old"] - 1).abs()
    med = m.groupby("Symbol")["rel"].median()
    return sorted(med[med >= tol].index)

def refresh_daily_bars(symbols=None, start=LONG_START, data_client=None, overlap_days=None, close_buffer_min=None):
    """Incremental refresh of bars_daily (single source of truth).

    For each symbol, fetches from max(stored_max - overlap, start) forward (new symbols: from `start`).
    Writes via db.append_bars with REPLACE for the whole overlap+new window (so SIP corrections in the last
    few days land) and IGNORE only for anything older that slipped into the batch. When the overlap closes
    disagree with stored history by ADJUSTMENT_DRIFT_TOL or more (split/dividend restatement), that symbol is
    fully restated from `start` via restate_daily_bars. Returns the list of symbols that were fetched.
    close_buffer_min is passed to drop_partial_last_bar (forward_test uses AFTER_CLOSE_BAR_MIN = 3:05 PM CT).
    """
    symbols = list(dict.fromkeys(symbols if symbols is not None else (TRADABLE + BENCHMARKS + SECTOR_ETFS)))
    if not symbols:
        return []
    overlap_days = BARS_REFRESH_OVERLAP_DAYS if overlap_days is None else int(overlap_days)
    max_by = db.bars_symbol_max_dates(symbols)
    floor = pd.Timestamp(start)
    starts = []
    for s in symbols:
        if s in max_by:
            starts.append(max(floor, pd.Timestamp(max_by[s]) - pd.Timedelta(days=overlap_days)))
        else:
            starts.append(floor)
    fetch_start = min(starts)
    try:
        new = fetch_daily_bars(symbols, start=fetch_start, data_client=data_client)
    except Exception as e:
        raise RuntimeError(f"bars_daily refresh failed for {symbols[:5]}{'...' if len(symbols) > 5 else ''}: {e}") from e
    new, _ = drop_partial_last_bar(new, close_buffer_min=close_buffer_min)
    if not len(new):
        return []
    # Detect Adjustment.ALL restatements before we overwrite the overlap (compare against current DB).
    drifted = _adjustment_drift_symbols(new, max_by, overlap_days) if overlap_days > 0 else []
    # Per-symbol: keep only the overlap+new window for the normal path.
    keep, cuts = [], []
    for s, g in new.groupby("Symbol", sort=False):
        if s in drifted:
            continue  # restated below from `start`
        if s in max_by:
            cut = pd.Timestamp(max_by[s]) - pd.Timedelta(days=overlap_days)
            g = g[g["Date"] >= cut]
            cuts.append(cut)
        keep.append(g)
    touched = set()
    if keep:
        batch = pd.concat(keep, ignore_index=True)
        if len(batch):
            # REPLACE the entire overlap+new window (not just the newest day) so corrections stick.
            replace_from = min(cuts) if cuts else batch["Date"].min()
            db.append_bars(batch, replace_from=replace_from)
            touched |= set(batch["Symbol"])
    if drifted:
        log.warning("bars_daily: adjustment drift on %s — restating from %s", drifted, start)
        touched |= set(restate_daily_bars(drifted, start=start, data_client=data_client,
                                          close_buffer_min=close_buffer_min))
    return sorted(touched)

def ensure_long_cache(start=LONG_START, data_client=None):
    """Make sure bars_daily has every TRADABLE + BENCHMARKS + SECTOR_ETFS symbol (append-only).

    New symbols are fetched from `start`; existing symbols are left alone here (daily freshness is
    refresh_daily_bars / forward_bars). Returns the symbols that were newly added. Raises when a brand-new
    symbol cannot be fetched.
    """
    db.ensure_bars_daily()
    want = list(dict.fromkeys(TRADABLE + BENCHMARKS + SECTOR_ETFS))
    have = set(db.bars_symbol_max_dates(want))
    missing = sorted(set(want) - have)
    if not missing:
        return []
    try:
        got = refresh_daily_bars(missing, start=start, data_client=data_client, overlap_days=0)
    except Exception as e:
        raise RuntimeError(f"bars_daily has no bars for {missing} (new in sector_mapping.py) and fetching "
                           f"them failed: {e}. Fix: run with network + Alpaca keys: python -c \"import backtest_engine as be; "
                           f"print(be.ensure_long_cache())\"") from e
    still = sorted(set(missing) - set(got))
    if got:
        log.warning("bars_daily: added %s", got)
    if still:
        log.warning("bars_daily: Alpaca has no bars for %s - check the ticker in sector_mapping.py", still)
    return got

# ----------------------------------------------------------------------------- technical indicators
# (merged from signal_analysis_functions.py) calculate_technical_indicators (moving averages, RSI, MACD, Bollinger
# bands, ATR, OBV, Force Index) -> one signal column per indicator (+1 buy / 0 / -1 sell) -> weighted_signal combines
# them into combined_signal = Technical_Score. All rescaling is point-in-time (trailing windows only).
pd.options.display.float_format = '{:.2f}'.format    # notebook display only (2 decimals, all columns)
pd.set_option('display.max_columns', None)

def apply_by_symbol(df, fn, ticker_col='Symbol'):
    """Run fn on each symbol's rows and concatenate (keeps the Symbol column; avoids the deprecated
    DataFrameGroupBy.apply-on-grouping-columns behaviour that drops it in pandas 3)."""
    if df.empty:
        return fn(df)
    return pd.concat([fn(g) for _, g in df.groupby(ticker_col, sort=False)], ignore_index=False)

# Point-in-time settings: every indicator below uses only data available at each row's date.
SCALE_WINDOW = 252      # trailing window (bars) for rescaling Force Index / OBV (expanding until full)
SCALE_MIN_PERIODS = 20
OBV_SLOPE_DAYS = 3
OBV_THRESHOLD = 1.0     # 3-day net signed volume must exceed 1x the 20-day average daily volume
BB_WINDOW = 20          # same window as bb_middle/bb_upper/bb_lower in calculate_technical_indicators

def pit_scale(series, window=SCALE_WINDOW, min_periods=SCALE_MIN_PERIODS):
    """Point-in-time rescale to -100..100: value / trailing max(|value|) over `window` bars.

    """
    s = pd.Series(series, dtype=float)
    denom = s.abs().rolling(window, min_periods=min_periods).max()
    return (s / denom.replace(0, np.nan) * 100).clip(-100, 100)

def wilder_rsi(close, period=14):
    """RSI with Wilder smoothing; 100 when there are no losses, 50 when flat."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50.0)
    return rsi

def calculate_technical_indicators(df):
    """Indicators for ONE symbol (rows sorted by date). All values are point-in-time."""
    df = df.copy()
    # --- Moving Averages ---
    for window in [10, 30, 50, 100, 200]:
        df[f'ma_{window}'] = df['Close'].rolling(window=window).mean()

    # --- RSI (Wilder) ---
    df['rsi'] = wilder_rsi(df['Close'], 14)

    # --- ATR (Wilder, 14) for stops / volatility sizing ---
    prev_close = df['Close'].shift(1)
    true_range = pd.concat([df['High'] - df['Low'], (df['High'] - prev_close).abs(),
                            (df['Low'] - prev_close).abs()], axis=1).max(axis=1)
    df['atr'] = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    # --- Bollinger Bands ---
    df['bb_middle'] = df['Close'].rolling(window=BB_WINDOW).mean()
    df['bb_std'] = df['Close'].rolling(window=BB_WINDOW).std()
    df['bb_upper'] = df['bb_middle'] + 2 * df['bb_std']
    df['bb_lower'] = df['bb_middle'] - 2 * df['bb_std']

    # --- MACD ---
    ema_12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema_26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema_12 - ema_26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()

    # --- Force Index ---
    # fi_raw keeps the sign/units; fi is rescaled point-in-time to -100..100 (trailing 252-bar max |fi|)
    df['fi_raw'] = (df['Close'].diff() * df['Volume']).ewm(span=13, adjust=False).mean()
    df['fi'] = pit_scale(df['fi_raw'])

    # --- OBV ---
    df['obv_std'] = (np.sign(df['Close'].diff()).fillna(0) * df['Volume']).cumsum()
    roll_min = df['obv_std'].rolling(SCALE_WINDOW, min_periods=SCALE_MIN_PERIODS).min()
    roll_max = df['obv_std'].rolling(SCALE_WINDOW, min_periods=SCALE_MIN_PERIODS).max()
    df['obv'] = ((df['obv_std'] - roll_min) / (roll_max - roll_min).replace(0, np.nan)).fillna(0.5)  # 0..1, trailing window
    avg_volume = df['Volume'].rolling(20, min_periods=5).mean()
    df['obv_slope'] = df['obv_std'].diff(OBV_SLOPE_DAYS) / avg_volume.replace(0, np.nan)  # in "average days of volume"

    # --- Adaptive Fibonacci levels from the most recent CONFIRMED swing high/low ---
    # A 3-bar fractal at bar j needs bar j+1 to exist, so it is only known from bar j+1 onward:
    # the swing value is placed on j+1 (shift(1)) and carried forward.
    high, low = df['High'], df['Low']
    is_swing_high = (high > high.shift(1)) & (high > high.shift(-1))
    is_swing_low = (low < low.shift(1)) & (low < low.shift(-1))
    last_high = high.where(is_swing_high).shift(1).ffill()
    last_low = low.where(is_swing_low).shift(1).ffill()
    last_high = last_high.fillna(high.cummax())
    last_low = last_low.fillna(low.cummin())

    diff = last_high - last_low
    df['fib_0%'] = last_high
    df['fib_23.6%'] = last_high - diff * 0.236
    df['fib_38.2%'] = last_high - diff * 0.382
    df['fib_50%'] = last_high - diff * 0.500
    df['fib_61.8%'] = last_high - diff * 0.618
    df['fib_76.4%'] = last_high - diff * 0.764
    df['fib_100%'] = last_low

    # --- Clean up --- (warm-up rows get 0; callers drop rows without a full ma_200)
    df = df.fillna(0)
    return df

def generate_strict_signals(df):
    """Moving-average signals (+1 when the close is 1% above an MA, -1 when 1% below; MA50/100/200 also need the
    shorter MAs to agree) and the OBV momentum signal."""
    # --- MA Signals ---
    for ma in ['ma_10', 'ma_30', 'ma_50', 'ma_100', 'ma_200']:
        buffer = df[ma] * 0.01  # Increased to 1% buffer for stricter BUY
        df[f'signal_{ma}'] = np.where(df['Close'] > df[ma] + buffer, 1,
                                      np.where(df['Close'] < df[ma] - buffer, -1, 0))
        
        # Additional strictness: For longer MAs, require shorter MA alignment
        if ma == 'ma_50':
            # For MA50 BUY, require MA10 > MA30 (short-term uptrend)
            df.loc[(df['signal_ma_50'] == 1) & (df['ma_10'] <= df['ma_30']), 'signal_ma_50'] = 0
            # STRICT: For MA50 SELL, require MA10 < MA30 (short-term downtrend)
            df.loc[(df['signal_ma_50'] == -1) & (df['ma_10'] >= df['ma_30']), 'signal_ma_50'] = 0
        elif ma == 'ma_100':
            # For MA100 BUY, require MA30 > MA50 (medium-term uptrend)
            df.loc[(df['signal_ma_100'] == 1) & (df['ma_30'] <= df['ma_50']), 'signal_ma_100'] = 0
            # STRICT: For MA100 SELL, require MA30 < MA50 (medium-term downtrend)
            df.loc[(df['signal_ma_100'] == -1) & (df['ma_30'] >= df['ma_50']), 'signal_ma_100'] = 0
        elif ma == 'ma_200':
            # For MA200 BUY, require MA50 > MA100 (long-term uptrend)
            df.loc[(df['signal_ma_200'] == 1) & (df['ma_50'] <= df['ma_100']), 'signal_ma_200'] = 0
            # STRICT: For MA200 SELL, require MA50 < MA100 (long-term downtrend)
            df.loc[(df['signal_ma_200'] == -1) & (df['ma_50'] >= df['ma_100']), 'signal_ma_200'] = 0

    # --- OBV momentum ---
    # obv_slope = 3-day OBV change / 20-day average volume (computed in calculate_technical_indicators).
    # Threshold is in the same units (1.0 = one average day of net buying), not on a 0-100 rescale.
    df['signal_obv'] = np.where(df['obv_slope'] > OBV_THRESHOLD, 1,
                                np.where(df['obv_slope'] < -OBV_THRESHOLD, -1, 0))

    return df

def rsi_signals(group, lower=20, upper=85, ma_period=3, oversold_threshold=30):
    """RSI signals for one symbol: +1 when RSI is oversold (< 30) and the price is at/above its short MA,
    -1 when RSI is overbought (> 70) and the price is at/below it."""
    group = group.copy()
    group['rsi_signal'] = 0
    
    # Rolling MA trend filter
    group['ma'] = group['Close'].rolling(ma_period).mean()  # no bfill (would use future bars)
    
    # --- BUY ---
    # STRICT: RSI oversold in uptrend - price must be above MA (not in downtrend)
    buy_condition = group['rsi'] < lower  # RSI < 20
    trend_buy = group['Close'] > group['ma']  # Price above short-term MA (uptrend)
    group.loc[buy_condition & trend_buy, 'rsi_signal'] = 1
    
    # STRICT: Moderate oversold (RSI 20-30) but ONLY if price is at least at MA level (not below)
    # Removed the loose conditions that allowed buying 20-30% below MA
    moderate_oversold = (group['rsi'] < oversold_threshold) & (group['rsi'] >= 20)
    price_at_ma = group['Close'] >= group['ma']  # Price at or above MA (strict)
    group.loc[moderate_oversold & price_at_ma, 'rsi_signal'] = 1
    
    # --- SELL ---
    # STRICT: RSI overbought in downtrend - price must be below MA (not in uptrend)
    sell_condition = group['rsi'] > upper  # RSI > 85
    trend_sell = group['Close'] < group['ma']  # Price below short-term MA (downtrend)
    group.loc[sell_condition & trend_sell, 'rsi_signal'] = -1
    
    # STRICT: Moderate overbought (RSI 70-85) but ONLY if price is at or below MA level (not above)
    # This catches overbought conditions in downtrends
    moderate_overbought = (group['rsi'] > 70) & (group['rsi'] <= upper)
    price_at_or_below_ma = group['Close'] <= group['ma']  # Price at or below MA (strict)
    group.loc[moderate_overbought & price_at_or_below_ma, 'rsi_signal'] = -1
    
    return group.drop(columns=['ma'])

def fi_signals_strict(df, lookback=3, min_fi=2):
    """
    fi_signal = 1 for buy, -1 for sell, 0 for hold.
    lookback = number of consecutive FI values needed
    min_fi = minimum absolute FI value to count toward streak
    """
    df = df.copy()
    df['fi_signal'] = 0

    # Only consider FI values above threshold
    df['fi_direction'] = df['fi'].apply(lambda x: 1 if x >= min_fi else -1 if x <= -min_fi else 0)
    
    # Compute streaks
    df['fi_streak'] = df['fi_direction'].groupby((df['fi_direction'] != df['fi_direction'].shift()).cumsum()).cumcount() + 1
    
    # STRICT: For BUY, require price to be in uptrend (Close > MA10) to avoid buying in downtrends
    # (ma_10 comes from calculate_technical_indicators)
    # Buy after lookback consecutive positives AND price above MA10 (uptrend confirmation)
    buy_condition = (df['fi_direction'] == 1) & (df['fi_streak'] >= lookback)
    trend_confirmation = df['Close'] > df['ma_10']  # Price in uptrend
    df.loc[buy_condition & trend_confirmation, 'fi_signal'] = 1
    
    # STRICT: Sell after lookback consecutive negatives AND price below MA10 (downtrend confirmation)
    sell_condition = (df['fi_direction'] == -1) & (df['fi_streak'] >= lookback)
    downtrend_confirmation = df['Close'] < df['ma_10']  # Price in downtrend
    df.loc[sell_condition & downtrend_confirmation, 'fi_signal'] = -1

    # Clean up helper columns
    df = df.drop(columns=["fi_direction", "fi_streak"], errors='ignore')
    return df

def bollinger_signal_middle(df, bb_window=BB_WINDOW, rsi_col='rsi', close_col='Close', ticker_col='Symbol'):
    """
    Generates BB+RSI signals using middle band as trend filter.
    Now also detects oversold conditions when price is at/below lower Bollinger band.
    """
    def bb_middle_group(group):
        """Bollinger middle-band signals for one symbol."""
        group = group.copy()
        
        # Bollinger Bands (recalculate to ensure we have lower band)
        group['bb_middle'] = group[close_col].rolling(bb_window).mean()
        group['bb_std'] = group[close_col].rolling(bb_window).std()
        group['bb_lower'] = group['bb_middle'] - 2 * group['bb_std']
        group['bb_upper'] = group['bb_middle'] + 2 * group['bb_std']
        
        # Buy: price above middle band + RSI in healthy range (not overbought)
        # STRICT: RSI must be < 60 (not just < 70) to avoid buying in overbought conditions
        group['bb_signal'] = 0
        healthy_rsi = (group[rsi_col] < 60) & (group[rsi_col] > 30)  # RSI in healthy range
        price_above_middle = group[close_col] > group['bb_middle']
        group.loc[price_above_middle & healthy_rsi, 'bb_signal'] = 1
        
        # Additional buy signal: price at or below lower Bollinger band + RSI oversold
        # STRICT: RSI must be < 30 (not < 35) for stronger oversold confirmation
        oversold_bb = (group[close_col] <= group['bb_lower']) & (group[rsi_col] < 30)
        group.loc[oversold_bb, 'bb_signal'] = 1
        
        # STRICT: Sell: price below middle band + RSI in overbought range (not just > 30)
        # Require RSI > 50 to ensure we're selling in overbought conditions, not just neutral
        overbought_rsi = group[rsi_col] > 50  # RSI in overbought range
        price_below_middle = group[close_col] < group['bb_middle']
        group.loc[price_below_middle & overbought_rsi, 'bb_signal'] = -1
        
        # Additional sell signal: price at or above upper Bollinger band + RSI overbought
        # STRICT: RSI must be > 70 (not just > 50) for stronger overbought confirmation
        overbought_bb = (group[close_col] >= group['bb_upper']) & (group[rsi_col] > 70)
        group.loc[overbought_bb, 'bb_signal'] = -1
        
        return group.drop(columns=['bb_middle', 'bb_std', 'bb_lower', 'bb_upper'])
    
    return apply_by_symbol(df, bb_middle_group, ticker_col)

def macd_signals(group):
    """MACD signals for one symbol: +1 on a cross above the signal line with MACD rising, -1 on a cross below with MACD falling."""
    group = group.copy()
    group['macd_trade'] = 0
    
    # MACD crossover conditions
    cross_up = (group['macd'].shift(1) < group['macd_signal'].shift(1)) & (group['macd'] >= group['macd_signal'])
    cross_down = (group['macd'].shift(1) > group['macd_signal'].shift(1)) & (group['macd'] <= group['macd_signal'])
    
    # STRICT: For BUY, require MACD histogram to be positive (MACD > Signal) and increasing
    # This ensures we're buying on confirmed bullish momentum, not just a weak crossover
    macd_positive = group['macd'] > group['macd_signal']  # Histogram positive
    macd_increasing = group['macd'] > group['macd'].shift(1)  # MACD line increasing
    
    group.loc[cross_up & macd_positive & macd_increasing, 'macd_trade'] = 1
    
    # STRICT: For SELL, require MACD histogram to be negative (MACD < Signal) and decreasing
    # This ensures we're selling on confirmed bearish momentum, not just a weak crossover
    macd_negative = group['macd'] < group['macd_signal']  # Histogram negative
    macd_decreasing = group['macd'] < group['macd'].shift(1)  # MACD line decreasing
    
    group.loc[cross_down & macd_negative & macd_decreasing, 'macd_trade'] = -1
    
    return group

def fibonacci_signals(df, close_col='Close'):
    """
    Generates signals based on price position relative to Fibonacci retracement levels.
    Buy signal when price is near key support levels (fib_61.8%, fib_50%, fib_38.2%).
    Sell signal when price is near resistance levels (fib_0%, fib_23.6%).
    """
    df = df.copy()
    df['fib_signal'] = 0
    
    # Calculate distance from each Fibonacci level (as percentage)
    tolerance = 0.015  # Reduced to 1.5% tolerance for stricter matching
    
    # STRICT: Require trend confirmation - price should be above MA50 for BUY signals
    # This ensures we're buying at support in an uptrend, not in a downtrend (ma_50 from calculate_technical_indicators)
    # Buy signals: Price near support levels (fib_61.8%, fib_50%, fib_38.2%)
    for fib_level in ['fib_61.8%', 'fib_50%', 'fib_38.2%']:
        if fib_level in df.columns:
            distance = abs((df[close_col] - df[fib_level]) / df[fib_level])
            # Buy when price is near support and potentially bouncing up
            near_support = distance <= tolerance
            price_above_fib = df[close_col] >= df[fib_level] * 0.98  # Allow slight below
            # STRICT: Require price above MA50 (uptrend) to avoid buying in downtrends
            uptrend_confirmation = df[close_col] > df['ma_50']
            df.loc[near_support & price_above_fib & uptrend_confirmation, 'fib_signal'] = 1
    
    # Sell signals: Price near resistance levels (fib_0%, fib_23.6%)
    for fib_level in ['fib_0%', 'fib_23.6%']:
        if fib_level in df.columns:
            distance = abs((df[close_col] - df[fib_level]) / df[fib_level])
            # Sell when price is near resistance and potentially reversing
            near_resistance = distance <= tolerance
            price_below_fib = df[close_col] <= df[fib_level] * 1.02  # Allow slight above
            # STRICT: Require price below MA50 (downtrend) to avoid selling in uptrends
            downtrend_confirmation = df[close_col] < df['ma_50']
            df.loc[near_resistance & price_below_fib & downtrend_confirmation, 'fib_signal'] = -1
    return df

def weighted_signal(df, weights=None, signal_cols=None, final_col='combined_signal'):
    """
    Combine multiple signals with given weights into a final score.
    Arguments:
        df: dataframe with signal columns
        weights: dict of {column_name: weight_in_percent}
        signal_cols: list of columns to include (optional, inferred from weights if None)
        final_col: name of output column
    Returns:
        df with new weighted score column
    """
    df = df.copy()
    
    # Default weights if not provided
    # Optimized based on strictness updates and signal reliability
    if weights is None:
        weights = {
            # Moving Averages - Trend indicators (Total: 38)
            # Higher weights for MAs with trend alignment confirmations
            'signal_ma_10': 3,      # Short-term, no alignment → Lower weight (less reliable)
            'signal_ma_30': 6,      # Medium-term, no alignment → Moderate weight
            'signal_ma_50': 10,     # Medium-term WITH MA10>MA30 alignment → High weight (very reliable)
            'signal_ma_100': 8,     # Long-term WITH MA30>MA50 alignment → High weight (very reliable)
            'signal_ma_200': 11,    # Major trend WITH MA50>MA100 alignment → Highest weight (most reliable)
            
            # Momentum Indicators (Total: 20)
            # High weights for momentum indicators with trend confirmations
            'rsi_signal': 10,       # Trend-confirmed RSI → Very high weight (most reliable momentum)
            'macd_trade': 4,        # Crossovers lagged (pointed the wrong way in 1-year check) → Low weight
            'fi_signal': 6,         # Streak + trend confirmed → Moderate weight (good reliability)
            
            # Volume & Volatility (Total: 7)
            # Moderate weights - important but may generate fewer signals due to strictness
            'signal_obv': 4,        # Threshold-based, might be too strict → Lower weight
            'bb_signal': 3,         # RSI-filtered BB (pointed the wrong way in 1-year check) → Low weight
            
            # Support/Resistance (Total: 3)
            # Lower weight - strict conditions may generate fewer signals
            'fib_signal': 3         # Trend-confirmed Fibonacci (weak in 1-year check) → Low weight
            }
    
    if signal_cols is None:
        signal_cols = list(weights.keys())
    
    # Normalize weights to sum to 100
    total_weight = sum(weights.values())
    norm_weights = {k: v/total_weight for k,v in weights.items()}
    
    # Compute weighted score
    df[final_col] = 0.0
    
    for col in signal_cols:
        if col not in df.columns:
            continue
            
        signal_value = df[col].fillna(0)
        weight = norm_weights[col] * 100
        df[final_col] += signal_value * weight
    
    return df

# ----------------------------------------------------------------------------- signals
def build_technical(bars, symbols=None):
    """Current technical rules recomputed from raw bars, point-in-time. Returns long df."""
    symbols = symbols or TRADABLE
    b = bars[bars["Symbol"].isin(symbols)]
    df = pd.concat([calculate_technical_indicators(g.reset_index(drop=True)) for _, g in b.groupby("Symbol")],
                   ignore_index=True)
    df["bar_n"] = df.groupby("Symbol").cumcount() + 1
    df = generate_strict_signals(df)
    df = apply_by_symbol(df, rsi_signals)
    df = apply_by_symbol(df, fi_signals_strict)
    df = bollinger_signal_middle(df)
    df = apply_by_symbol(df, macd_signals)
    df = fibonacci_signals(df)
    df = weighted_signal(df).reset_index(drop=True)
    df["Technical_Score"] = pd.to_numeric(df["combined_signal"], errors="coerce").fillna(0.0)
    df["eligible"] = df["bar_n"] >= MIN_BARS
    # B-6: warm-up rows lack a full ma_200 lookback, so their indicator values (NaN -> 0 in
    # calculate_technical_indicators) and the signals derived from them are fake (e.g. Close >
    # ma_200 = 0 reads as a buy). Zero them so no caller can turn a warm-up row into a rank/pick
    # even if it forgets the `eligible` filter (rank_targets and apply_midweek_swaps already filter).
    warm = ~df["eligible"].to_numpy(dtype=bool)
    if warm.any():
        sig_cols = [c for c in df.columns
                    if c.startswith("signal_") or c.endswith("_signal") or c == "macd_trade"]
        df.loc[warm, sig_cols + ["Technical_Score"]] = 0.0
    return df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

# ----------------------------------------------------------------------------- short history (too new to trade)
SHORT_HISTORY_COLUMNS = ["As_Of", "Symbol", "Name", "First_Trade", "Days_Of_History", "Days_Needed", "Est_Eligible_Date",
                         "Last_Date", "Last_Close", "Return_Since_First_Close_%", "Return_21d_%", "Return_63d_%", "RSI_14",
                         "MA_10", "MA_30", "MA_50", "High_Since_First", "Off_High_%", "Rough_Signal"]   # all shown by the app
def rough_signal(close, ma10, ma30, ma50, rsi):
    """Rough Buy / Hold / Sell for a short-history stock (display only, never traded): Buy if close > ma_10 > ma_30 > ma_50 and
    RSI 50-70; Sell if close < ma_30 and < ma_50, or RSI < 40; otherwise (or a value missing) Hold."""
    if any(pd.isna(v) for v in (close, ma10, ma30, ma50, rsi)):
        return "Hold"
    if close > ma10 > ma30 > ma50 and 50 <= rsi <= 70:
        return "Buy"
    if (close < ma30 and close < ma50) or rsi < 40:
        return "Sell"
    return "Hold"

def short_history_symbols(bars, symbols=None, min_bars=MIN_BARS):
    """Stocks of the list (default TRADABLE) with some, but fewer than `min_bars`, daily bars in `bars`: too new for a full
    ma_200. They are NOT scored, ranked, picked or traded, and they stay out of the relative-strength cross-section (which
    would otherwise shift every other stock's percentile score). Derived from the data, never a list: a stock joins by
    itself once it has `min_bars` bars. A symbol with no bars at all is not listed here (the pipeline reports it as missing)."""
    symbols = list(symbols if symbols is not None else TRADABLE)
    n = bars.loc[bars["Symbol"].isin(symbols), "Symbol"].value_counts()
    return [s for s in symbols if 0 < n.get(s, 0) < min_bars]

def short_history_reference(bars, symbols=None, min_bars=MIN_BARS):
    """Reference table (display only, never traded) for every short-history stock: first trade, days of history vs the
    `min_bars` needed, the estimated date it becomes eligible (its `min_bars`-th NYSE session, assuming it trades every
    session), the last close and the indicators its history allows (returns, RSI 14, short moving averages)."""
    rows = []
    as_of = bars["Date"].max() if len(bars) else pd.NaT
    for sym in short_history_symbols(bars, symbols, min_bars):
        b = bars[bars["Symbol"] == sym].sort_values("Date").reset_index(drop=True)
        c, n, last = b["Close"].astype(float), len(b), b["Date"].iloc[-1]

        def ret(k):
            return round((c.iloc[-1] / c.iloc[-1 - k] - 1) * 100, 2) if n > k else np.nan

        def ma(k):
            return round(float(c.tail(k).mean()), 2) if n >= k else np.nan

        rsi = wilder_rsi(c, 14).iloc[-1] if n > 14 else np.nan
        hi = float(b["High"].max())
        rows.append({"As_Of": as_of.date(), "Symbol": sym, "Name": sector_mapping.symbol_name.get(sym, ""),
                     "First_Trade": b["Date"].iloc[0].date(), "Days_Of_History": n, "Days_Needed": min_bars,
                     "Est_Eligible_Date": (last + (min_bars - n) * NYSE_SESSION).date(),
                     "Last_Date": last.date(), "Last_Close": round(float(c.iloc[-1]), 2),
                     "Return_Since_First_Close_%": round((c.iloc[-1] / c.iloc[0] - 1) * 100, 2),
                     "Return_21d_%": ret(21), "Return_63d_%": ret(63),
                     "RSI_14": round(float(rsi), 1) if pd.notna(rsi) else np.nan,
                     "MA_10": ma(10), "MA_30": ma(30), "MA_50": ma(50),
                     "High_Since_First": round(hi, 2), "Off_High_%": round((c.iloc[-1] / hi - 1) * 100, 2),
                     "Rough_Signal": rough_signal(c.iloc[-1], ma(10), ma(30), ma(50), rsi)})
    return pd.DataFrame(rows, columns=SHORT_HISTORY_COLUMNS)


def wide(df, col, index="Date", columns="Symbol"):
    """Long table -> wide Date x Symbol matrix of one column (last value per cell)."""
    return df.pivot_table(index=index, columns=columns, values=col, aggfunc="last").sort_index()

def bool_wide(df, col, index, columns):
    """Boolean dates x symbols matrix (missing -> False) without object-dtype downcasting warnings."""
    w = df.pivot_table(index="Date", columns="Symbol", values=col, aggfunc="last").astype(float)
    return w.reindex(index=index, columns=columns).fillna(0.0).astype(bool)

def _peer_median(r, symbols, sector_of, min_peers=3, leave_one_out=True):
    """Per stock: median return of its sector peers inside `symbols` (excluding the stock itself when leave_one_out),
    NaN where fewer than `min_peers` peers have a value on that date (the caller falls back to the sector ETF)."""
    out = {}
    by_sector = {}
    for s in symbols:
        by_sector.setdefault(sector_of.get(s), []).append(s)
    for members in by_sector.values():
        block = r[members]
        for s in members:
            peers = block.drop(columns=[s]) if leave_one_out else block
            med = peers.median(axis=1, skipna=True)
            out[s] = med.where(peers.notna().sum(axis=1) >= min_peers)
    return pd.DataFrame(out, index=r.index)[symbols]

def window_returns(close_w, offset):
    """Date x Symbol return of each close vs the last close on or before that date - offset (closes forward-filled; NaN
    without one). The Home tab sector table (its latest row) and forward_test's 1-year sector rule share it."""
    c = close_w.sort_index().ffill()
    return c / c.reindex(c.index - offset, method="ffill").set_axis(c.index) - 1

def relative_strength(close_w, symbols=None, benchmark=None, eligible_w=None, windows=None):
    """Point-in-time relative strength, all -100..100 cross-sectional scores.

    benchmark (default WINNER['rs_benchmark'], live = 'etf'):
      'etf'           stock vs its SPDR sector ETF; sector ETF vs SPY (original rule)
      'sector_median' stock vs the MEDIAN return of its sector peers in `symbols` (leave-one-out, >= 3 peers with data,
                      otherwise the sector ETF); the sector-vs-SPY half is unchanged (ETF vs SPY)
      'median_all'    as 'sector_median', and the second half = sector median (all members, >= 3) vs the median of the
                      whole universe instead of ETF vs SPY (falls back to ETF vs SPY for small sectors)
    Medians are cross-sectional on each date over the same 21/63/126-day returns, so there is no lookahead.

    stock_vs_sector: stock return - its sector ETF return; sector_vs_spy: sector ETF return - SPY return,
    each over 21/63/126 trading days, converted to cross-sectional percentile ranks per date and blended
    60/40. eligible_w (dates x symbols, build_technical's 'eligible'): each date ranks only the stocks eligible on it
    (others NaN), so a stock still short of MIN_BARS never moves the others' percentiles (no look-ahead from a
    symbol list chosen at the end of the data).
    """
    symbols = symbols or [s for s in TRADABLE if s in close_w.columns]
    benchmark = benchmark or WINNER.get("rs_benchmark", "etf")
    assert benchmark in ("etf", "sector_median", "median_all"), benchmark
    etf_of = {s: sector_mapping.sector_etf_for(s) for s in symbols}
    ok = (eligible_w.reindex(index=close_w.index, columns=symbols).astype("boolean").fillna(False).astype(bool)
          if eligible_w is not None else close_w[symbols].notna())
    parts_sv, parts_ss = [], []
    for w in windows or RS_WINDOWS:   # windows: other return windows (forward-test variants)
        r = close_w / close_w.shift(w) - 1
        stock = r[symbols]
        sector = pd.DataFrame({s: r[etf_of[s]] if etf_of[s] in r else r["SPY"] for s in symbols})
        if benchmark == "etf":
            sv = stock - sector
            ss = sector.sub(r["SPY"], axis=0)
        else:
            sec_of = sector_mapping.symbol_sector
            sv = stock - _peer_median(r, symbols, sec_of).fillna(sector)
            if benchmark == "sector_median":
                ss = sector.sub(r["SPY"], axis=0)
            else:
                sec_all = _peer_median(r, symbols, sec_of, leave_one_out=False)
                univ_med = stock.median(axis=1, skipna=True)
                ss = sec_all.sub(univ_med, axis=0).fillna(sector.sub(r["SPY"], axis=0))
        parts_sv.append(sv.where(ok).rank(axis=1, pct=True))
        parts_ss.append(ss.where(ok).rank(axis=1, pct=True))
    pct = (RS_WEIGHTS["stock_vs_sector"] * sum(parts_sv) / len(parts_sv)
           + RS_WEIGHTS["sector_vs_spy"] * sum(parts_ss) / len(parts_ss))
    return (pct * 2 - 1) * 100

def regime_series(close_w, symbol=None, ma=200):
    """Market filter: True while the regime symbol (WINNER["regime_symbol"], QQQ) closes above its 200-day average."""
    c = close_w[symbol or WINNER["regime_symbol"]]
    return (c > c.rolling(ma).mean()).fillna(False)

# ----------------------------------------------------------------------------- earnings
def load_earnings(path=None):
    """Reports/earnings_date.csv with clean symbols and normalized dates."""
    e = db.read_csv(path or REPORTS_DIR / "earnings_date.csv")
    e["Symbol"] = e["Symbol"].str.strip().str.upper()
    e["Earnings Date"] = pd.to_datetime(e["Earnings Date"], errors="coerce").dt.normalize()
    return e.dropna(subset=["Earnings Date"])

def earnings_days_ahead(dates, symbols, earnings, block_days):
    """Days from each decision date d (2:30 PM CT) to the stock's next earnings report E not yet out at the decision, when
    E <= d + block_days (calendar days): d < E, or E = d for a report after the close (Time PM or unknown; an AM report
    is already out) - so 0 = reports today after the close. NaN when there is none in that window or no date on file.
    `earnings` = load_earnings() frame."""
    d = pd.DatetimeIndex(dates).normalize().values
    out = np.full((len(d), len(symbols)), np.nan)
    e_all = earnings.drop_duplicates(["Symbol", "Earnings Date"]).sort_values("Earnings Date")
    pm = e_all.reindex(columns=["Time"])["Time"].ne("AM").to_numpy()
    e_all = e_all.assign(Out=e_all["Earnings Date"] + pd.to_timedelta(pm.astype(int), unit="D"))   # first date it is out
    by_symbol = {s: (g["Out"].to_numpy("datetime64[ns]"), g["Earnings Date"].to_numpy("datetime64[ns]"))
                 for s, g in e_all.groupby("Symbol")}
    for j, sym in enumerate(symbols):
        out_d, e = by_symbol.get(sym, (None, None))
        if e is None or not len(e):
            continue
        k = np.searchsorted(out_d, d, side="right")                 # first report not yet out at d's decision
        nxt = e[np.minimum(k, len(e) - 1)]
        days = (nxt - d) / np.timedelta64(1, "D")
        out[:, j] = np.where((k < len(e)) & (days <= block_days), days, np.nan)
    return pd.DataFrame(out, index=dates, columns=symbols)

def earnings_note(days, d):
    """'earnings in 3 days (Wed Sep 30)' (or 'earnings today after the close (...)') for a decision on date d."""
    days = int(days)
    when = "today after the close" if days == 0 else f"in {days} day{'' if days == 1 else 's'}"
    return f"earnings {when} ({pd.Timestamp(d) + pd.Timedelta(days=days):%a %b %d})"

# ----------------------------------------------------------------------------- simulator
def simulate(open_w, close_w, target, start, end=None, rebalance=None, cost=COST, band=None, block=None, stretch=None):
    """Share-based daily simulation.

    band (live rule from 2026-09-28, WINNER['rebalance_band']): when given, the fills follow the CURRENT live planner -
    at a weekly rebalance (``rebalance`` True on the decision day) every held pick is brought back to its target unless it
    is within band x equity of it; on other decision days only adds and exits are traded. ``block`` (days until earnings, earnings_days_ahead; NaN = none): a held
    pick with earnings in the window is never bought up. ``stretch`` (bool frame, True = stretched that session): a held
    stretched pick is never bought up (Dec 3, 2026; leftover target weight stays cash; a trim still goes through).
    band=None keeps the rule described below (adds and exits only).
    Trim fix (with a band): when new buys would not fit (end above max(sum of targets, LIVE_INVESTED) or above the cash),
    band-held picks above target are trimmed toward their target first - the same rule as paper_trade._trim_band_holds.

    target: weights decided at the close of each date (row d executes at the open of d+1).
    Trading follows the LIVE rule: only adds and exits are ever traded, holds are never resized.
    An "add" is a symbol whose target went 0 -> positive since the previous decision: it is traded
    to exactly its target weight (bought, or trimmed if the position is already above target). An
    "exit" is a symbol whose target went to 0: its position is closed entirely. A "hold" (target
    positive on both decisions) is left untouched, so positions drift with prices between decisions.
    The book starts flat, so at `start` every positive target is an add.
    rebalance: the weekly decision days. With band=None it has no effect (trading is driven by target changes);
    with a band, the day after a rebalance day is when every held pick is brought back to its weight.
    A holding whose bars end (delisted) is liquidated at the last available close (normal cost) on
    the first session with no bars, instead of being carried at a frozen price.
    Accounting starts flat with equity 1.0 just before the open of `start`; the order from the
    previous session's decision (close before `start`) is filled at `start`'s open. Sells execute
    before buys; buys are scaled to available cash. 0.1%/side cost on traded notional, no interest
    on cash.

    Fidelity limits (honest): fills are modeled at the next session's open (live trades at 2:30 PM CT
    with limit orders at the bid/ask plus a 9 AM CT fill check); no partial fills, no rejected orders,
    no corporate-action handling; fractional shares; a symbol untradable
    on its add day (halt) is not bought later - its add day has passed.
    """
    dates = open_w.index
    s0 = dates.searchsorted(pd.Timestamp(start))
    s1 = len(dates) if end is None else dates.searchsorted(pd.Timestamp(end), side="right")
    cols = list(open_w.columns)
    O = open_w.to_numpy(float)
    C = close_w.reindex(columns=cols).ffill().to_numpy(float)
    W = target.reindex(index=dates, columns=cols).fillna(0.0).to_numpy(float)
    REB = (rebalance.reindex(dates).astype("boolean").fillna(False).to_numpy(bool) if rebalance is not None
           else np.zeros(len(dates), bool))
    BLK = block.reindex(index=dates, columns=cols).to_numpy(float) if block is not None else None
    ST = (stretch.reindex(index=dates, columns=cols).fillna(False).to_numpy(bool) if stretch is not None else None)
    N = len(cols)
    # B-4: last session with a real open per symbol; a held symbol past that point is delisted.
    last_open = np.where(~np.isnan(O), np.arange(len(dates))[:, None], -1).max(axis=0)
    shares = np.zeros(N)
    basis = np.zeros(N)            # cost basis per share incl. buy cost
    entry_day = np.full(N, -1)
    cash = 1.0
    eq, expo, turn = [], [], []
    trades = []
    for t in range(s0, s1):
        o = O[t]
        tradable = ~np.isnan(o)
        # B-4: delisted while held -> liquidate at the last available close (normal cost), so no
        # phantom position is carried at a frozen price. Only fires when no future bars exist at
        # all (a mere halt has later bars, so t <= last_open there and the position is kept).
        delist_notional = 0.0
        for j in np.where((shares > 0) & ~tradable & (last_open >= 0) & (t > last_open))[0]:
            px = C[t, j]
            if not np.isfinite(px):
                continue
            q = shares[j]
            px_net = px * (1 - cost)
            cash += q * px_net
            delist_notional += q * px  # delisting sale counts toward turnover (gross, like other sales)
            entry = dates[entry_day[j]] if entry_day[j] >= 0 else dates[t]
            trades.append((cols[j], entry, dates[t], basis[j], px_net,
                           px_net / basis[j] - 1 if basis[j] > 0 else np.nan, "delist"))
            shares[j] = 0.0
            basis[j] = 0.0
            entry_day[j] = -1
        px_open = np.where(np.isnan(o), C[t - 1] if t > 0 else np.nan, o)
        V = cash + np.nansum(shares * np.nan_to_num(px_open))
        w = W[t - 1] if t > 0 else np.zeros(N)          # decision executed at today's open
        wp = W[t - 2] if t > s0 and t >= 2 else np.zeros(N)  # previous decision's target (flat at start)
        # B-1 (live rule): trade only adds and exits, never resize holds.
        desired = shares.copy()
        is_exit = tradable & (shares > 0) & (w <= 0)
        is_add = tradable & (w > 0) & (wp <= 0)
        desired[is_exit] = 0.0
        desired[is_add] = w[is_add] * V / o[is_add]     # adds trade to exactly target (buy or trim)
        if band is not None and t > 0 and REB[t - 1]:   # weekly rebalance: every pick back to target outside the band
            held = tradable & (shares > 0) & (w > 0) & (wp > 0)
            tgt = np.where(held, w * V / np.where(tradable, o, 1.0), shares)
            move = held & (np.abs(tgt - shares) * np.nan_to_num(o) > band * V)
            if BLK is not None:                          # earnings soon: a held pick is not bought up
                move &= ~((tgt > shares) & ~np.isnan(BLK[t - 1]))
            if ST is not None:                           # held stretched: not bought up (trim still moves)
                move &= ~((tgt > shares) & ST[t - 1])
            desired[move] = tgt[move]
            # Trim fix (live from 2026-10-02, paper_trade._trim_band_holds): when the buys would end the book above the cap
            # (max(sum of targets, LIVE_INVESTED), <= 100%) or not fit the cash, band-held picks above target are trimmed
            # toward (never below) their target, pro rata to their excess, so each new pick gets its full weight.
            pxo = np.nan_to_num(px_open)
            buy_val = float(np.sum(np.clip(desired - shares, 0, None) * pxo))
            over = held & ~move & (shares > tgt)
            if buy_val > 0 and over.any():
                sell_val = float(np.sum(np.clip(shares - desired, 0, None) * pxo))
                cap = min(1.0, max(float(np.sum(w)), LIVE_INVESTED))
                need = max(float(np.sum(desired * pxo)) - cap * V,
                           (buy_val * (1 + cost) - cash - sell_val * (1 - cost)) / (1 - cost))
                excess = (shares - tgt) * pxo
                if need > 0:
                    f = min(1.0, need / float(np.sum(excess[over])))
                    desired[over] = shares[over] - (shares[over] - tgt[over]) * f
        delta = desired - shares
        delta[np.abs(delta * np.nan_to_num(px_open)) < 1e-10] = 0.0
        traded_notional = delist_notional  # delisting sales already counted above
        # sells first
        for j in np.where(delta < 0)[0]:
            q = -delta[j]
            exit_px = o[j] * (1 - cost)
            cash += q * exit_px
            traded_notional += q * o[j]
            entry = dates[entry_day[j]] if entry_day[j] >= 0 else dates[t]
            ret = exit_px / basis[j] - 1 if basis[j] > 0 else np.nan
            if desired[j] == 0:
                trades.append((cols[j], entry, dates[t], basis[j], exit_px, ret, "close"))
                basis[j] = 0.0
                entry_day[j] = -1
            else:
                trades.append((cols[j], entry, dates[t], basis[j], exit_px, ret, "trim"))  # B-5: partial sells
            shares[j] = desired[j]
        buys = np.where(delta > 0)[0]
        need = float(np.sum(delta[buys] * o[buys] * (1 + cost))) if len(buys) else 0.0
        scale = min(1.0, max(cash, 0.0) / need) if need > 0 else 1.0
        for j in buys:
            q = delta[j] * scale
            if q <= 0:
                continue
            cash -= q * o[j] * (1 + cost)
            traded_notional += q * o[j]
            new_sh = shares[j] + q
            basis[j] = (basis[j] * shares[j] + q * o[j] * (1 + cost)) / new_sh
            if shares[j] == 0:
                entry_day[j] = t
            shares[j] = new_sh
        pos_val = np.nansum(shares * C[t])
        e = cash + pos_val
        eq.append(e)
        expo.append(pos_val / e if e > 0 else 0.0)
        turn.append(traded_notional / V if V > 0 else 0.0)
    idx = dates[s0:s1]
    trades = pd.DataFrame(trades, columns=["Symbol", "Entry", "Exit", "EntryPx", "ExitPx", "Return", "Kind"])
    open_pos = pd.DataFrame({"Symbol": [cols[j] for j in np.where(shares > 0)[0]],
                             "Entry": [dates[entry_day[j]] for j in np.where(shares > 0)[0]]})
    return {"equity": pd.Series(eq, idx), "exposure": pd.Series(expo, idx), "turnover": pd.Series(turn, idx),
            "trades": trades, "open_positions": open_pos}


# ----------------------------------------------------------------------------- ranking and selection
def _name_positions(cols):
    """Alphabetical position of each column name (final, deterministic tie-break)."""
    pos = np.empty(len(cols), int)
    pos[np.argsort(np.array([str(c) for c in cols]))] = np.arange(len(cols))
    return pos

def ranking_order(idx, scores, tiebreak, name_pos, decimals=6):
    """Indices idx sorted best-first: score (rounded to `decimals`) desc, then tiebreak desc, then name A-Z.

    Rounding removes float noise (0.5*a + 0.5*b can differ in the last bit for mathematically equal scores),
    so exact ties are broken by a documented rule instead of by floating-point accident or sort instability.
    """
    idx = np.asarray(idx, int)
    if len(idx) == 0:
        return idx
    s = np.round(scores[idx], decimals)
    tb = np.zeros(len(idx)) if tiebreak is None else np.nan_to_num(np.round(tiebreak[idx], decimals), nan=-np.inf)
    return idx[np.lexsort((name_pos[idx], -tb, -s))]

def deterministic_rank(score_w, eligible_w=None, tiebreak_w=None):
    """Per-date rank 1..N (1 = best) over eligible symbols with a score; NaN otherwise. Unique ranks, same order
    as rank_targets (score desc at 6 decimals, then tiebreak desc, then name A-Z). Computed date by date."""
    s = score_w.where(eligible_w.reindex_like(score_w).astype("boolean").fillna(False)) if eligible_w is not None else score_w
    S = s.to_numpy(float)
    TB = tiebreak_w.reindex_like(score_w).to_numpy(float) if tiebreak_w is not None else None
    name_pos = _name_positions(list(score_w.columns))
    out = np.full(S.shape, np.nan)
    for t in range(len(S)):
        o = ranking_order(np.flatnonzero(~np.isnan(S[t])), S[t], None if TB is None else TB[t], name_pos)
        out[t, o] = np.arange(1, len(o) + 1)
    return pd.DataFrame(out, index=score_w.index, columns=score_w.columns)

def rank_targets(score_w, eligible_w, vol_w, n=10, regime=None, rebalance_days=None, min_score=0.0,
                 sector_cap=0.4, buffer_rank=None, regime_scale=None, decision_log=None,
                 tiebreak_w=None, max_pick_rank=None, cap_soft=False, buy_block=None, held_w=None, start_holdings=None,
                 sleeve=()):
    """Weekly top-N by score with sector cap, equal weights (1/n each; Oct 21, 2026: no vol sizing, no weight caps).

    On rebalance days: candidates = eligible & score > min_score, best first, at most floor(sector_cap*n)
    per sector. If the regime is off, no NEW names are bought (held names that still qualify are kept).
    Each pick = 1/n (fewer picks than n: the rest is cash). Between rebalances the
    target is carried forward unchanged.
    buffer_rank: keep a current holding while its rank among qualifying names is <= buffer_rank
                 (cuts turnover); free slots are then filled best-first.
    regime_scale: if given, a regime-off rebalance still selects normally but scales weights by this
                  factor (soft regime) instead of blocking new names.
    decision_log: optional list; one dict per symbol per rebalance with status and reason.
    tiebreak_w: optional frame used to order equal scores (higher first); remaining ties go alphabetically.
                Scores are compared at 6 decimals so float noise never decides the order (see ranking_order).
    max_pick_rank: only names ranked 1..max_pick_rank may be picked (T20: 20); fewer than n candidates -> the rest is cash.
    cap_soft: after the capped walk, fill any free slots from the unused candidates in rank order ignoring the sector cap.
    buy_block: optional frame of days until earnings (earnings_days_ahead; NaN = no block): such a stock is not bought unless
               already held; its slot goes to the next candidate. held_w: holdings that count as "already held" (default:
               this function's own carried holdings). start_holdings: holdings before the first date (default: none).
    sleeve: symbols always picked when they have data (score / vol), on top of the n best; 1/(n + sleeve) each.
    """
    dates, cols = score_w.index, list(score_w.columns)
    S = score_w.to_numpy(float)
    E = eligible_w.reindex_like(score_w).astype("boolean").fillna(False).to_numpy(bool)
    Vv = vol_w.reindex_like(score_w).to_numpy(float)
    TB = tiebreak_w.reindex_like(score_w).to_numpy(float) if tiebreak_w is not None else None
    name_pos = _name_positions(cols)
    R = (regime.reindex(dates).astype("boolean").fillna(False).to_numpy(bool) if regime is not None else np.ones(len(dates), bool))
    reb = rebalance_days.reindex(dates).astype("boolean").fillna(False).to_numpy(bool)
    sectors = np.array([sector_mapping.symbol_sector.get(c, "Other") for c in cols])
    max_per_sector = max(1, int(np.floor(sector_cap * n)))
    BB = buy_block.reindex(index=dates, columns=cols).to_numpy(float) if buy_block is not None else None
    H = held_w.reindex(index=dates, columns=cols).fillna(0.0).to_numpy(float) if held_w is not None else None
    out = np.zeros((len(dates), len(cols)))
    current = np.zeros(len(cols)) if start_holdings is None else np.asarray(start_holdings, float).copy()
    sleeve_j = [cols.index(s) for s in sleeve if s in cols]
    for t in range(len(dates)):
        if reb[t]:
            blocked = set()
            if BB is not None:                 # earnings rule: not held and earnings within the window -> not bought
                held_now = H[t] > 0 if H is not None else current > 0
                blocked = set(np.where(~np.isnan(BB[t]) & ~held_now)[0])
            base_ok = E[t] & ~np.isnan(S[t]) & ~np.isnan(Vv[t]) & (Vv[t] > 0)
            ok = base_ok & (S[t] > min_score)
            soft = regime_scale is not None
            if not R[t] and not soft:
                ok &= current > 0
            order = ranking_order(np.where(ok)[0], S[t], None if TB is None else TB[t], name_pos)
            rank_of = {j: r + 1 for r, j in enumerate(order)}
            picked, per_sector, reason = [], {}, {}
            for j in sleeve_j:                 # defensive sleeve: always held (no earnings / score rule), on top of n
                if base_ok[j]:
                    picked.append(j)
                    reason[j] = f"defensive sleeve (rank {rank_of.get(j, '-')})"
            n_all = n + len(picked)
            if buffer_rank is not None:  # keep holdings still within the buffer first
                for j in order:
                    if current[j] > 0 and rank_of[j] <= buffer_rank and len(picked) < n_all \
                            and per_sector.get(sectors[j], 0) < max_per_sector:
                        picked.append(j)
                        per_sector[sectors[j]] = per_sector.get(sectors[j], 0) + 1
                        reason[j] = f"kept (rank {rank_of[j]} <= buffer {buffer_rank})"
            cands = order if max_pick_rank is None else order[:max_pick_rank]
            for j in cands:
                if len(picked) >= n_all:
                    break
                if j in reason:
                    continue
                if j in blocked:
                    reason[j] = f"{earnings_note(BB[t, j], dates[t])}: not bought"
                    continue
                if per_sector.get(sectors[j], 0) >= max_per_sector:
                    reason[j] = f"skipped: sector cap ({sectors[j]} already {max_per_sector})"
                    continue
                picked.append(j)
                per_sector[sectors[j]] = per_sector.get(sectors[j], 0) + 1
                reason[j] = f"selected (rank {rank_of[j]})"
            if cap_soft:                   # free slots left: unused candidates in rank order, sector cap ignored
                for j in cands:
                    if len(picked) >= n_all:
                        break
                    if j in picked or j in blocked:
                        continue
                    picked.append(j)
                    per_sector[sectors[j]] = per_sector.get(sectors[j], 0) + 1
                    reason[j] = (f"selected (rank {rank_of[j]}; sector cap relaxed: fewer than {n} fit the cap within the top "
                                 f"{max_pick_rank or len(cands)})")
            if max_pick_rank is not None:
                for j in order[max_pick_rank:]:
                    if j not in reason and current[j] > 0:
                        reason[j] = f"rank {rank_of[j]} worse than {max_pick_rank} (picks only from ranks 1-{max_pick_rank})"
            new = np.zeros(len(cols))
            if picked:
                new[picked] = 1.0 / n_all          # equal weight
                if soft and not R[t]:
                    new *= regime_scale
            if decision_log is not None:
                for j in range(len(cols)):
                    if new[j] == 0 and current[j] == 0 and j not in reason:
                        continue
                    if new[j] > 0:
                        status = "hold" if current[j] > 0 else "add"
                        why = reason.get(j, "selected")
                    else:
                        status = "drop" if current[j] > 0 else "not selected"
                        if not base_ok[j]:
                            why = "not eligible / no data"
                        elif not (S[t, j] > min_score):
                            why = f"score {S[t, j]:.1f} <= {min_score:g}"
                        elif not R[t] and not soft and current[j] == 0:
                            why = "regime off: no new names"
                        elif j in reason:
                            why = reason[j]
                        else:
                            why = f"rank {rank_of.get(j, '-')} outside top {n}" + (f" / buffer {buffer_rank}" if buffer_rank else "")
                    decision_log.append({"Date": dates[t], "Symbol": cols[j], "Status": status, "Reason": why,
                                         "Rank": rank_of.get(j, np.nan), "Score": S[t, j], "Sector": sectors[j],
                                         "Old_Weight": current[j], "New_Weight": new[j]})
            current = new
        out[t] = current
    return pd.DataFrame(out, index=dates, columns=cols)

def weekly_rebalance_days(dates, live=False):
    """Last trading day of each ISO week (decision at that close, fill next open).

    live=True: the current (possibly unfinished) week only counts as rebalanced if its latest
    session is a Friday, so a Thursday run does not pretend the week is over.
    """
    d = pd.Series(dates, index=dates)
    wk = d.dt.isocalendar()
    key = wk["year"].astype(str) + "-" + wk["week"].astype(str)
    out = d.groupby(key.values).transform("max").eq(d)
    if live and len(d):
        last = d.iloc[-1]
        nxt = next_sessions(last, 1)[0]
        if nxt.isocalendar()[:2] == last.isocalendar()[:2]:  # another session left this week -> not yet
            out.iloc[-1] = False
    return out

WEEKDAY_CODES = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4}

def midweek_check_days(dates, days=("Mon", "Wed"), rebalance_days=None):
    """Sessions with a mid-week swap check (decision at that close, fill next open).

    Each calendar check day (``days``, e.g. Mon / Wed) maps to the first session on or after it, so a Monday holiday moves the check to
    Tuesday. Sessions that are also a weekly rebalance day are excluded (the full rebalance wins). Same mapping as
    the tested variant D.
    """
    dates = pd.DatetimeIndex(dates)
    if rebalance_days is None:
        rebalance_days = weekly_rebalance_days(dates, live=True)
    if not len(dates):
        return pd.Series(False, index=dates)
    cal = pd.date_range(dates[0], dates[-1], freq="D")
    cal = cal[cal.dayofweek.isin([WEEKDAY_CODES[d] for d in days])]
    mapped = {dates[p] for p in dates.searchsorted(cal) if p < len(dates)}
    weekly = rebalance_days.reindex(dates).astype("boolean").fillna(False).to_numpy(bool)
    return pd.Series(dates.isin(list(mapped)) & ~weekly, index=dates)

def midweek_swap_pairs(cur, order, rank, sectors, enter_top=3, exit_below=15, cap=4, skip=None):
    """The mid-week swap rule on one check day (used by apply_midweek_swaps).

    cur: weight array (modified in place: each entrant takes the sold holding's weight); order: qualifying column indices,
    best first; rank: {index: rank}; sectors: sector per column. While a held name ranks worse than exit_below (or has no
    rank) and a NOT-held name is in order[:enter_top], take the best entrant and the worst-ranked holding whose removal
    leaves the entrant's sector below cap (ties among unranked holdings: column order). skip: top-N names that may not be
    bought (earnings rule); they are passed over, not replaced by rank N+1. Returns [(entrant, sold, weight)].
    """
    swaps = []
    while True:
        held = np.where(cur > 0)[0]
        weak = sorted([j for j in held if rank.get(j, 1e6) > exit_below], key=lambda j: -rank.get(j, 1e6))
        if not weak:
            break
        entrants = [j for j in order[:enter_top] if cur[j] == 0 and not (skip and j in skip)]
        done = False
        for e in entrants:
            for h in weak:
                in_sector = sum(1 for k in np.where(cur > 0)[0] if k != h and sectors[k] == sectors[e])
                if in_sector < cap:
                    swaps.append((e, h, cur[h]))
                    cur[e], cur[h] = cur[h], 0.0
                    done = True
                    break
            if done:
                break
        if not done:
            break
    return swaps

def midweek_exit_replacements(cur, order, rank, exit_all_below, exit_to_top, skip=None):
    """After midweek_swap_pairs: each holding ranked worse than exit_all_below is swapped for the best non-held name in
    order[:exit_to_top] (same weight). skip: column indices that may not be bought (earnings rule). Worst-ranked first;
    stops when no refill is left (leftovers go to midweek_exit_sells -> cash until Friday). Returns
    [(entrant, sold, weight)]."""
    if not exit_all_below or not exit_to_top:
        return []
    skip = skip or set()
    reps = []
    for h in sorted((j for j in np.where(cur > 0)[0] if rank.get(j, 1e6) > exit_all_below),
                    key=lambda j: -rank.get(j, 1e6)):
        # Chirag, Oct 29, 2026: an earnings-blocked (skip) name no longer leaves the slot in cash - the refill walks on
        # past the top exit_to_top to the next eligible name, never worse than exit_all_below (it would be sold at once).
        e = next((j for j in order[:max(exit_to_top, exit_all_below)] if cur[j] == 0 and j not in skip
                  and rank.get(j, 1e6) <= exit_all_below), None)
        if e is None:
            break
        reps.append((e, h, cur[h]))
        cur[e], cur[h] = cur[h], 0.0
    return reps

def midweek_exit_sells(cur, rank, exit_all_below):
    """The mid-week exit rule on one check day, applied AFTER midweek_swap_pairs (and midweek_exit_replacements when
    exit_to_top is on). Every remaining holding ranked worse than exit_all_below (or with no rank) is sold; the cash
    stays idle until the next weekly rebalance. cur is modified in place. Returns [(sold, weight)] in column order."""
    if not exit_all_below:
        return []
    sells = [(j, cur[j]) for j in np.where(cur > 0)[0] if rank.get(j, 1e6) > exit_all_below]
    for j, _ in sells:
        cur[j] = 0.0
    return sells

def apply_midweek_swaps(base, score_w, eligible_w, vol_w, rebalance_days, check_days, enter_top=3, exit_below=15,
                        sector_cap=0.4, n=10, min_score=0.0, tiebreak_w=None, decision_log=None, check_log=None,
                        exit_all_below=None, cap_soft=False, buy_block=None, reselect=None, exit_to_top=None, keep=()):
    """Weekly targets (``base`` from rank_targets) + mid-week swaps on ``check_days``.

    On a check day: rank = position among qualifying names (eligible, score > min_score, valid vol), same order as
    rank_targets (score at 6 decimals, then tiebreak, then name). While some held name ranks worse than ``exit_below``
    (or no longer qualifies) and some NOT-held name ranks in the top ``enter_top``: take the best entrant and the
    worst-ranked held name whose removal leaves room in the entrant's sector (max floor(sector_cap*n)); the entrant takes
    the held name's weight. Repeated until no pair qualifies. Weekly rebalance days reset to ``base``.
    Ties: several held names that no longer qualify (no rank) are taken in column order (= sector_mapping.tradable_symbols),
    exactly as in the tested variant D. enter_top None (live since 2026-10-07): no top-3 swap, only the exits below run.
    exit_all_below (mid-week exit, e.g. 30): after the swaps, every holding ranked worse than this (or unranked) leaves.
    exit_to_top (e.g. 10, live): each such holding is first offered to the best non-held name in the top exit_to_top
    (same weight, earnings rule); only leftovers stay in cash until the weekly rebalance. exit_to_top None = always cash
    (variant S3 of Reports/sell_rule_test.csv; the midweek repro pins).
    cap_soft (T20): the sector cap is ignored at mid-week swaps - a non-held top-3 stock always replaces the worst-ranked
    holding below exit_below.
    buy_block (earnings rule): days-until-earnings frame; a top-N candidate with earnings in the window is skipped.
    reselect(t, held) -> (weights, log rows): redo the weekly selection with the REAL holdings (needed when the earnings
    rule is on, because "already held" then matters); its rows replace rank_targets' rows for that date.
    decision_log: rows (like rank_targets) for check days WITH a swap or exit (hold / add / drop).
    check_log: one dict per check day and swap (Action 'SWAP', forward-test pins only) / exit-replace (Action 'REPLACE') /
    cash exit (Action 'SELL'), or one 'NO CHANGE' row (live, exit rule only) / 'NO SWAP' row (swap pins) with a Note.
    """
    dates, cols = base.index, list(base.columns)
    S = score_w.reindex(index=dates, columns=cols).to_numpy(float)
    E = eligible_w.reindex(index=dates, columns=cols).astype("boolean").fillna(False).to_numpy(bool)
    Vv = vol_w.reindex(index=dates, columns=cols).to_numpy(float)
    TB = tiebreak_w.reindex(index=dates, columns=cols).to_numpy(float) if tiebreak_w is not None else None
    B = base.to_numpy(float)
    reb = rebalance_days.reindex(dates).astype("boolean").fillna(False).to_numpy(bool)
    chk = check_days.reindex(dates).astype("boolean").fillna(False).to_numpy(bool)
    name_pos = _name_positions(cols)
    sectors = np.array([sector_mapping.symbol_sector.get(c, "Other") for c in cols])
    cap = 10 ** 6 if cap_soft else max(1, int(np.floor(sector_cap * n)))
    BB = buy_block.reindex(index=dates, columns=cols).to_numpy(float) if buy_block is not None else None
    out = np.zeros_like(B)
    cur = np.zeros(len(cols))
    replaced = {}                                 # date -> re-selected weekly log rows (earnings rule)
    by_date = {}
    if decision_log is not None:                  # weekly rows written by rank_targets, to re-base them on the swapped holdings
        for k, row in enumerate(decision_log):
            by_date.setdefault(row["Date"], []).append(k)
    for t in range(len(dates)):
        if reb[t] and reselect is not None:
            cur, rows = reselect(t, cur.copy())
            replaced[dates[t]] = rows
        elif reb[t]:
            if decision_log is not None and t > 0 and not np.array_equal(cur, B[t - 1]):
                _rebase_weekly_log(decision_log, dates[t], by_date.get(dates[t], []), cur, B[t], cols, sectors, S[t], E[t], Vv[t],
                                   None if TB is None else TB[t], name_pos, min_score, n)
            cur = B[t].copy()
        elif chk[t] and cur.sum() > 0:
            ok = E[t] & ~np.isnan(S[t]) & ~np.isnan(Vv[t]) & (Vv[t] > 0) & (S[t] > min_score)
            order = ranking_order(np.where(ok)[0], S[t], None if TB is None else TB[t], name_pos)
            rank = {j: r + 1 for r, j in enumerate(order)}
            before = cur.copy()
            skip = ({j for j in order[:enter_top] if cur[j] == 0 and not np.isnan(BB[t, j])}
                    if BB is not None and enter_top else set())
            swaps = midweek_swap_pairs(cur, order, rank, sectors, enter_top, exit_below, cap, skip=skip) if enter_top else []
            # Exit replacements use the full top-N earnings skip (not only enter_top), matching forward_test.
            skip_exit = ({j for j in order[:max(exit_to_top, exit_all_below or 0)] if cur[j] == 0 and not np.isnan(BB[t, j])}
                         if BB is not None and exit_to_top else set())
            xrank = {**rank, **{cols.index(s): 0 for s in keep if s in cols}}   # keep (defensive sleeve): never exited
            reps = midweek_exit_replacements(cur, order, xrank, exit_all_below, exit_to_top, skip=skip_exit)
            exits = midweek_exit_sells(cur, xrank, exit_all_below)
            if check_log is not None:
                if swaps or reps or exits:
                    for e, h, w in swaps:
                        check_log.append({"Date": dates[t], "Action": "SWAP", "Sell": cols[h], "Sell_Rank": rank.get(h, np.nan),
                                          "Sell_Score": S[t, h], "Buy": cols[e], "Buy_Rank": rank[e], "Buy_Score": S[t, e],
                                          "Weight": w, "Sell_Sector": sectors[h], "Buy_Sector": sectors[e], "Note": ""})
                    for e, h, w in reps:
                        check_log.append({"Date": dates[t], "Action": "REPLACE", "Sell": cols[h], "Sell_Rank": rank.get(h, np.nan),
                                          "Sell_Score": S[t, h], "Buy": cols[e], "Buy_Rank": rank[e], "Buy_Score": S[t, e],
                                          "Weight": w, "Sell_Sector": sectors[h], "Buy_Sector": sectors[e],
                                          "Note": f"worse than rank {exit_all_below}: replaced by top-{exit_to_top}"})
                    for h, w in exits:
                        check_log.append({"Date": dates[t], "Action": "SELL", "Sell": cols[h], "Sell_Rank": rank.get(h, np.nan),
                                          "Sell_Score": S[t, h], "Buy": "", "Buy_Rank": np.nan, "Buy_Score": np.nan,
                                          "Weight": w, "Sell_Sector": sectors[h], "Buy_Sector": "",
                                          "Note": f"worse than rank {exit_all_below}: sold, cash until the weekly rebalance"
                                                  + (f" (no top-{exit_to_top} refill)" if exit_to_top else "")})
                elif not enter_top:                       # exit-only checks (live: no top-3 swap)
                    check_log.append({"Date": dates[t], "Action": "NO CHANGE", "Sell": "", "Sell_Rank": np.nan,
                                      "Sell_Score": np.nan, "Buy": "", "Buy_Rank": np.nan, "Buy_Score": np.nan,
                                      "Weight": np.nan, "Sell_Sector": "", "Buy_Sector": "",
                                      "Note": f"no holding is worse than rank {exit_all_below}" if exit_all_below
                                              else "no mid-week rule is on"})
                else:
                    held = np.where(before > 0)[0]
                    worst = max((rank.get(j, 1e6) for j in held), default=np.nan)
                    entrants = [cols[j] for j in order[:enter_top] if before[j] == 0 and j not in skip]
                    if not entrants:
                        note = (f"no new top-{enter_top} stock can be bought" if skip
                                else f"all top-{enter_top} stocks are already held")
                    elif worst <= exit_below:
                        note = (f"no held stock is below rank {exit_below} (worst held rank {int(worst)}; "
                                f"new top-{enter_top}: {', '.join(entrants)})")
                    else:
                        weak_txt = ", ".join(f"{cols[j]} {'rank ' + str(rank[j]) if j in rank else 'no longer qualifies'}"
                                             for j in sorted(held, key=lambda k: rank.get(k, 1e6)) if rank.get(j, 1e6) > exit_below)
                        ent_txt = ", ".join(f"{cols[j]} rank {rank[j]} {sectors[j]}" for j in order[:enter_top] if before[j] == 0)
                        note = (f"max {cap} per sector blocks it: new top-{enter_top} {ent_txt} - that sector already has {cap} "
                                f"holdings and the weak holdings below rank {exit_below} ({weak_txt}) are in other sectors")
                    if skip:
                        note += "; " + ", ".join(f"{cols[j]} (rank {rank[j]}) not bought: {earnings_note(BB[t, j], dates[t])}"
                                                 for j in order[:enter_top] if j in skip)
                    if exit_all_below:
                        note += f"; no holding is worse than rank {exit_all_below}"
                    check_log.append({"Date": dates[t], "Action": "NO SWAP", "Sell": "", "Sell_Rank": np.nan,
                                      "Sell_Score": np.nan, "Buy": "", "Buy_Rank": np.nan, "Buy_Score": np.nan,
                                      "Weight": np.nan, "Sell_Sector": "", "Buy_Sector": "", "Note": note})
            if (swaps or reps or exits) and decision_log is not None:
                partner = {h: e for e, h, _ in swaps}
                partner.update({e: h for e, h, _ in swaps})
                replaced_by = {h: e for e, h, _ in reps}
                replaced_by.update({e: h for e, h, _ in reps})
                exited = {h for h, _ in exits}
                for j in np.where((before > 0) | (cur > 0))[0]:
                    r = rank.get(j, np.nan)
                    rtxt = f"rank {r}" if r == r else "no longer qualifies"
                    p = partner.get(j)
                    q = replaced_by.get(j)
                    if cur[j] > 0 and before[j] == 0 and j in replaced_by:
                        status = "add"
                        why = (f"mid-week exit replace in: {rtxt} is in the top {exit_to_top}; replaces {cols[q]} "
                               f"({'rank ' + str(rank[q]) if q in rank else 'no longer qualifies'})")
                    elif cur[j] > 0 and before[j] == 0:
                        status = "add"
                        why = (f"mid-week swap in: {rtxt} is in the top {enter_top}; replaces {cols[p]} "
                               f"({'rank ' + str(rank[p]) if p in rank else 'no longer qualifies'})")
                    elif cur[j] == 0 and j in exited:
                        status = "drop"
                        why = (f"mid-week exit: {rtxt} (worse than {exit_all_below}); sold, cash until the weekly rebalance"
                               + (f" (no top-{exit_to_top} refill)" if exit_to_top else "")
                               if r == r else "mid-week exit: no longer qualifies (score <= 0 or no data); sold, cash until "
                               "the weekly rebalance")
                    elif cur[j] == 0 and j in replaced_by:
                        status = "drop"
                        why = (f"mid-week exit: {rtxt} (worse than {exit_all_below}); replaced by {cols[q]} "
                               f"(rank {rank[q]})")
                    elif cur[j] == 0:
                        status = "drop"
                        why = f"mid-week swap out: {rtxt} (below {exit_below}); replaced by {cols[p]} (rank {rank[p]})"
                    else:
                        status, why = "hold", f"kept at mid-week check ({rtxt})"
                    decision_log.append({"Date": dates[t], "Symbol": cols[j], "Status": status, "Reason": why,
                                         "Rank": r, "Score": S[t, j], "Sector": sectors[j],
                                         "Old_Weight": before[j], "New_Weight": cur[j]})
        out[t] = cur
    if replaced and decision_log is not None:     # swap in the re-selected weekly rows, keeping the log's order
        new_log, done = [], set()                 # (rebalance days never have mid-week rows)
        for row in decision_log:
            d = row["Date"]
            if d in replaced:
                if d not in done:
                    new_log.extend(replaced[d])
                    done.add(d)
                continue
            new_log.append(row)
        new_log += [r for d, rows in replaced.items() if d not in done for r in rows]
        decision_log[:] = new_log
    return pd.DataFrame(out, index=dates, columns=cols)

def _rebase_weekly_log(decision_log, date, idx, held_before, new, cols, sectors, s_t, e_t, v_t, tb_t, name_pos, min_score, n):
    """After mid-week swaps the holdings going into a weekly rebalance differ from rank_targets' own carry-forward: fix that
    day's rows (Old_Weight, add/hold/drop) so the log compares with what is really held; add rows for held names it skipped."""
    ok = e_t & ~np.isnan(s_t) & ~np.isnan(v_t) & (v_t > 0) & (s_t > min_score)
    rank = {j: r + 1 for r, j in enumerate(ranking_order(np.where(ok)[0], s_t, tb_t, name_pos))}
    pos = {c: j for j, c in enumerate(cols)}
    seen = set()
    for k in idx:
        row = decision_log[k]
        j = pos[row["Symbol"]]
        seen.add(j)
        old_w = held_before[j]
        if row["Old_Weight"] == old_w:
            continue
        row["Old_Weight"] = old_w
        if row["New_Weight"] > 0:
            row["Status"] = "hold" if old_w > 0 else "add"
        elif old_w > 0:
            row["Status"] = "drop"
            if not str(row["Reason"]).startswith(("score", "not eligible", "skipped", "rank")):
                row["Reason"] = f"rank {rank.get(j, '-')} outside top {n}"
        else:
            row["Status"] = "not selected"
    for j in np.where(held_before > 0)[0]:
        if j in seen:
            continue
        if not (e_t[j] and not np.isnan(s_t[j])):
            why = "not eligible / no data"
        elif not s_t[j] > min_score:
            why = f"score {s_t[j]:.1f} <= {min_score:g}"
        else:
            why = f"rank {rank.get(j, '-')} outside top {n}"
        decision_log.append({"Date": date, "Symbol": cols[j], "Status": "drop",
                             "Reason": why, "Rank": rank.get(j, np.nan), "Score": s_t[j], "Sector": sectors[j],
                             "Old_Weight": held_before[j], "New_Weight": new[j]})

def winner_targets(score_w, eligible_w, vol_w, regime, rebalance_days, tiebreak_w=None, decision_log=None,
                   check_log=None, midweek=None, exit_all_below="winner", selection=None, earnings_block_days="winner",
                   earnings=None, exit_to_top="winner", never_buy=()):
    """Live WINNER targets: weekly rank_targets + (if WINNER['midweek_swap']) mid-week swaps + (if
    WINNER['midweek_exit_below']) mid-week exits, replaced from the top WINNER['midweek_exit_to_top'] when set.

    Returns (targets, check_days). check_days is all-False when the mid-week swap is off. ``midweek`` overrides
    WINNER['midweek_swap'] (pass False to force plain weekly); ``exit_all_below`` overrides WINNER['midweek_exit_below']
    (None = no mid-week exit); ``exit_to_top`` overrides WINNER['midweek_exit_to_top'] (None = always cash until Friday);
    ``selection`` = dict(max_pick_rank=..., cap_soft=..., sector_cap=...) overrides Friday + mid-week selection keys;
    ``earnings_block_days`` overrides WINNER['earnings_block_days'] (None = no earnings rule); ``earnings`` = earnings dates
    (default: load_earnings(), i.e. Reports/earnings_date.csv)."""
    mw = WINNER.get("midweek_swap") if midweek is None else midweek
    if exit_all_below == "winner":
        exit_all_below = WINNER.get("midweek_exit_below")
    if exit_to_top == "winner":
        exit_to_top = WINNER.get("midweek_exit_to_top")
    if earnings_block_days == "winner":
        earnings_block_days = WINNER.get("earnings_block_days")
    args = winner_rank_args(regime)
    args.update(selection or {})
    block = None
    if earnings_block_days:
        block = earnings_days_ahead(score_w.index, list(score_w.columns),
                                    load_earnings() if earnings is None else earnings, earnings_block_days)
    if never_buy:                 # never bought (sector_mapping.do_not_buy; forward test): blocked like earnings, rank kept
        block = block if block is not None else pd.DataFrame(np.nan, index=score_w.index, columns=score_w.columns)
        block.loc[:, [x for x in never_buy if x in block]] = 999.0
    base = rank_targets(score_w, eligible_w, vol_w, rebalance_days=rebalance_days, decision_log=decision_log,
                        tiebreak_w=tiebreak_w, buy_block=block, **args)
    if not mw:
        return base, pd.Series(False, index=base.index)

    def reselect(t, held):
        """Friday selection with the REAL holdings (after mid-week changes): needed for the earnings rule."""
        rows = [] if decision_log is not None else None
        day = score_w.index[[t]]
        one = rank_targets(score_w.iloc[[t]], eligible_w, vol_w, rebalance_days=pd.Series(True, index=day),
                           decision_log=rows, tiebreak_w=tiebreak_w, buy_block=block.iloc[[t]], start_holdings=held, **args)
        return one.iloc[0].to_numpy(float), rows or []
    checks = midweek_check_days(base.index, mw.get("days", ("Mon", "Wed")), rebalance_days)
    tgt = apply_midweek_swaps(base, score_w, eligible_w, vol_w, rebalance_days, checks, mw["enter_top"], mw["exit_below"],
                              args["sector_cap"], args["n"], args["min_score"], tiebreak_w=tiebreak_w,
                              decision_log=decision_log, check_log=check_log, exit_all_below=exit_all_below,
                              cap_soft=args["cap_soft"], buy_block=block,
                              reselect=reselect if block is not None else None, exit_to_top=exit_to_top,
                              keep=args.get("sleeve") or ())
    return tgt, checks

def next_decision(latest, days=None):
    """Next decision session after ``latest``: (date, 'full rebalance' | 'mid-week check', fill_date).

    Weekly rebalance = last session of an ISO week; mid-week check = first session on/after each check day (live: Mon-Thu)
    that is not the week's last session (same rules as weekly_rebalance_days / midweek_check_days)."""
    mw = WINNER.get("midweek_swap")
    if days is None and WINNER.get("halves"):                  # RS short-term (sleeves.py)
        latest = pd.Timestamp(latest).normalize()
        sess = list(next_sessions(latest, 12))
        if mw:                                                # Mon-Thu checks on: every session decides (Oct 27 - Nov 8, 2026)
            kind = "full rebalance" if sess[0].isocalendar()[:2] != sess[1].isocalendar()[:2] else "mid-week check"
            return sess[0], kind, sess[1]
        # (Chirag, Nov 8, 2026) Friday only: the week's last session (Thursday when Friday is a holiday) is the one
        # decision; Mon-Thu 2:30 PM runs place no orders and sell nothing (run_all treats them as non-decision days).
        for i in range(len(sess) - 1):
            if sess[i].isocalendar()[:2] != sess[i + 1].isocalendar()[:2]:
                return sess[i], "full rebalance", sess[i + 1]
        return sess[0], "full rebalance", sess[1]
    if days is None and WINNER.get("calendar") == "monthly":     # monthly: the next rebalance day, no mid-week checks
        latest = pd.Timestamp(latest).normalize()
        sess = list(next_sessions(latest, 70))
        reb = winner_rebalance_days(sess[:-1])
        for i, d in enumerate(sess[:-1]):
            if reb.iloc[i]:
                return d, "full rebalance", sess[i + 1]
        return sess[0], "full rebalance", sess[1]
    if days is None:
        days = mw.get("days", ("Mon", "Wed")) if mw else ()
    codes = {WEEKDAY_CODES[d] for d in days}
    latest = pd.Timestamp(latest).normalize()
    sess = [latest] + list(next_sessions(latest, 12))
    for i in range(1, len(sess) - 1):
        d, prev = sess[i], sess[i - 1]
        if d.isocalendar()[:2] != sess[i + 1].isocalendar()[:2]:
            return d, "full rebalance", sess[i + 1]
        if any(c.dayofweek in codes for c in pd.date_range(prev + pd.Timedelta(days=1), d, freq="D")):
            return d, "mid-week check", sess[i + 1]
    return sess[1], "full rebalance", sess[2]

# ----------------------------------------------------------------------------- decision calendar (live schedule)
DECISION_SEARCH_DAYS = 50                      # calendar days searched for a decision (monthly rebalances: up to ~45 apart)
DECISION_TIME_CT = (14, 30)                    # normal sessions: decision + trade at 2:30 PM CT (30 min before the 3 PM CT close)
EARLY_CLOSE_DECISION_TIME_CT = (11, 0)         # early-close sessions (noon CT close): 11:00 AM CT (Chirag, Oct 27, 2026)
CENTRAL = ZoneInfo("America/Chicago")

def is_session(d):
    """True when date d is an NYSE session (full-day holidays excluded)."""
    d = pd.Timestamp(d).normalize()
    return len(pd.date_range(d, d, freq=NYSE_SESSION)) == 1

def decision_kind(d):
    """'full rebalance' / 'mid-week check' when date d is a decision session (same calendar as next_decision:
    Thursday rebalance when Friday is a holiday, Tuesday check after a Monday holiday), else None."""
    d = pd.Timestamp(d).normalize()
    if not is_session(d):
        return None
    nxt, kind, _ = next_decision(d - NYSE_SESSION)
    return kind if nxt == d else None

def decision_time_ct(d):
    """(hour, minute) CT for the live decision slot on session d: 11:00 on early-close days, else 14:30."""
    return EARLY_CLOSE_DECISION_TIME_CT if is_early_close(d) else DECISION_TIME_CT

def slot_text(d=None):
    """Plain 'H:MM AM/PM CT' for session d (normal 2:30 PM CT when d is None)."""
    h, m = decision_time_ct(d) if d is not None else DECISION_TIME_CT
    suffix = "AM" if h < 12 else "PM"
    h12 = h if h <= 12 else h - 12
    if h12 == 0:
        h12 = 12
    return f"{h12}:{m:02d} {suffix} CT"

def decision_slot(d):
    """The decision's scheduled time on session d (tz-aware CT): 2:30 PM normally, 11:00 AM on early-close days."""
    d = pd.Timestamp(d)
    h, m = decision_time_ct(d)
    return datetime(d.year, d.month, d.day, h, m, tzinfo=CENTRAL)

def last_decision_date(t):
    """The latest decision session whose decision slot is at or before t (tz-aware), as a Timestamp."""
    d = pd.Timestamp(t.astimezone(CENTRAL).date())
    for _ in range(DECISION_SEARCH_DAYS):
        if decision_kind(d) and decision_slot(d) <= t:
            return d
        d -= pd.Timedelta(days=1)
    return None

def next_decision_slot(t):
    """The first decision slot strictly after t (tz-aware; 2:30 PM or 11:00 AM CT). A missed decision can be caught up until then."""
    d = pd.Timestamp(t.astimezone(CENTRAL).date())
    for _ in range(DECISION_SEARCH_DAYS):
        if decision_kind(d) and decision_slot(d) > t:
            return decision_slot(d)
        d += pd.Timedelta(days=1)
    return None

def decision_bar_ready(t):
    """True when today (at t, tz-aware) is a decision day and its decision slot has passed: the decision uses today's
    bar as of then, before it is final. A naive t is read as US Eastern (like drop_partial_last_bar's `now`)."""
    t = t if t.tzinfo else t.replace(tzinfo=EASTERN)
    d = pd.Timestamp(t.astimezone(CENTRAL).date())
    return bool(decision_kind(d)) and t >= decision_slot(d)

def last_complete_session(t):
    """The latest session whose daily bar the pipeline uses at t (the drop_partial_last_bar rule): today after 4:30 PM ET
    (final bar), or on a decision day from its decision slot (2:30 PM CT, or 11:00 AM CT on early-close days); else the previous session."""
    et = t.astimezone(EASTERN)
    d = pd.Timestamp(et.date())
    if is_session(d) and ((et.hour, et.minute) >= (16, 30) or decision_bar_ready(t)):
        return d
    return pd.Timestamp(pd.date_range(end=d - pd.Timedelta(days=1), periods=1, freq=NYSE_SESSION)[0])


# ----------------------------------------------------------------------------- per-stock forward test (dashboard)
FORWARD_START = "2026-10-29"          # Chirag Oct 29, 2026: forward test restarted; prior Oct 2-28 archived in DB

def forward_test(close, weight, start=None):
    """One stock's live rules from `start` on. `close` and `weight` (the live daily target, Strategy_Weight) are Series by
    date; earlier bars only warm up the indicators that made the targets. Flat at `start`: a trade opens at the close of the
    first session on/after `start` with a target > 0 and closes at the close where it returns to 0 (orders go out that day
    at 2:30 PM CT), COST per side. Returns the stats (None while there is nothing to count yet)."""
    start = FORWARD_START if start is None else start
    c = close.loc[pd.Timestamp(start):].dropna()
    held = weight.reindex(c.index).fillna(0).to_numpy() > 0
    trades, entry = [], None
    for i, h in enumerate(held):
        if h and entry is None:
            entry = i
        elif not h and entry is not None:
            trades.append((c.iloc[i] * (1 - COST) / (c.iloc[entry] * (1 + COST)) - 1, i - entry))
            entry = None
    ret, hold = np.array([t[0] for t in trades]), [t[1] for t in trades]
    return {"Start": pd.Timestamp(start), "Sessions": len(c), "Closed trades": len(trades),
            "Win rate %": (ret > 0).mean() * 100 if trades else None,
            "Median trade %": np.median(ret) * 100 if trades else None,
            "Median hold (sessions)": float(np.median(hold)) if trades else None,
            "Held % of sessions": held.mean() * 100 if len(c) else None,
            "Buy & hold %": (c.iloc[-1] / c.iloc[0] - 1) * 100 if len(c) else None,
            "Open trade": None if entry is None else {"Entry": c.index[entry], "Price": float(c.iloc[entry]),
                                                      "Change %": (c.iloc[-1] / c.iloc[entry] - 1) * 100}}

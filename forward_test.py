"""Forward test from backtest_engine.FORWARD_START (Thu Oct 29, 2026 restart), counted only from that close on:
  1. the real Alpaca account (read-only GETs through alpaca_paper, never orders) -> Reports/forward_test_daily.csv, one
     row per trading day: equity, cash, net deposits (a deposit booked after the close, ~4:15 PM CT, counts from the next
     row), positions, closed / winning picks, $ traded and its cost vs the decision price;
  2. STRATEGIES: the paper-only strategies (the current live rules and paper-only variants (50/50 and event lines; never traded), built from the saved Reports files
     (signal_analysis, factor_history, earnings_date, benchmark_prices) + Alpaca daily volume (forward_bars) ->
     Reports/forward_strategies.csv (Value = shares×close+cash, START_CASH at the start; Cash) + holdings.
leaderboard(): every strategy + the account + QQQ / SPY, ranked by total return; This week (so far) % plus one column per completed week.
Same accounting for all: decide at the day's close (the 2:30 PM bar on decision days), trade only names whose target
changed (all back to target on the strategy's rebalance day, 1-point band, earnings rule), be.COST per side, equal weight
per stock (1/n), 99% invested, buys never exceed the cash (no margin), cash earns 0. Saved days are never redone; missed
days are caught up from the saved bars. Archive tables keep the Oct 2–28 run; the active board is Oct 29 onward only.

    python forward_test.py --record   # run_all.daily_step (Mon-Fri from 3:05 PM CT): strategies + today's account row
    python forward_test.py            # strategies only (no account request) + the leaderboard
"""
import argparse
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import db  # noqa: E402  tables live in SQLite (db.py), not CSV files
from frames import concat_rows  # noqa: E402  pd.concat with today's dtypes and no FutureWarning

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import backtest_engine as be  # noqa: E402

REPORTS = os.path.join(ROOT, "Reports")
DAILY_CSV = os.path.join(REPORTS, "forward_test_daily.csv")
STRATEGIES_CSV = os.path.join(REPORTS, "forward_strategies.csv")
HOLDINGS_CSV = os.path.join(REPORTS, "forward_strategies_holdings.csv")
BENCH_CSV = os.path.join(REPORTS, "benchmark_prices.csv")
ORDERS_CSV = os.path.join(REPORTS, "live_orders_log.csv")
SIGNAL_CSV = os.path.join(REPORTS, "signal_analysis.csv")
FACTOR_CSV = os.path.join(REPORTS, "factor_history.csv")
SENT_HIST_CSV = os.path.join(REPORTS, "sentiment_history.csv")  # Positive/Negative article counts for worst-news
CT = ZoneInfo("America/Chicago")
DAILY_COLS = ["Date", "Time_CT", "Equity", "Cash", "Net_Deposits", "Positions", "Closed_Picks", "Winning_Picks",
              "Traded_USD", "Cost_USD"]
SIG_COLS = ["Date", "Symbol", "Close", "ma_50", "ma_10", "ma_30", "ma_100", "ma_200", "RSI", "macd", "MACD Signal",
            "Technical_Score", "RS_Score", "Strategy_Score", "Regime_On", "final_trade"]
# The paper strategies' base selection = the live WINNER of Oct 15, 2026 (pinned when live moved to the monthly low-volatility
# rules on Oct 16): no sector limit, no rank gate, earnings rule E5. Oct 21, 2026: equal weight everywhere (1/n each).
PIN = {"n": 10, "sector_cap": 1.0, "max_pick_rank": None, "cap_soft": False, "sleeve": ()}
# The paper lines' soft QQQ filter (pinned; live dropped it Nov 30, 2026): on a rebalance with QQQ at or below its
# 200-day average (signal_analysis Regime_On = 0) every weight is x REGIME_SCALE. A line with "regime": None has none.
REGIME_SCALE = 0.5
EARN_DAYS = 5
BAND = be.WINNER.get("rebalance_band") or 0.0   # a holding within 1 point of its new target is not traded (live band)
WEEKS_TO_WIN = 12
START_CASH = 185_000.0   # each paper strategy starts with this cash on FORWARD_START (Chirag Oct 29 restart; ~account size)
# Live rules (Chirag, Oct 27): 100% short-term relative strength. Defensive sleeve off Oct 29. From Fri Nov 6: LIVE_COOL (Chirag t279u).
LIVE_NOW = "Short-term relative strength"
LIVE_COLD = "Short-term relative strength, skip top 2 sectors (1-year)"
COLD_COOL = "Short-term relative strength, skip top 2 sectors (1-year) and stretched buys"
LIVE_COOL = "Short-term relative strength, skip stretched buys"
RS_FRIDAYS = "Relative strength, Fridays only"
NOW_HALVES = (LIVE_NOW, RS_FRIDAYS)   # the 50/50 paper line's two halves
BLEND = "Half short-term, half Friday relative strength"
LIVE = LIVE_COOL    # skip-stretched from Fri Nov 6, 2026; Dec 18 rules via LIVE_CFG_DEC18; paper comparison line
LV = ("lowvol", "full", "month", 0.5)   # the low vol half of the 50/50 lines (forward_combos legs)
LIVE_MARK = " · Current strategy (live)"
ACCOUNT = "My Alpaca account"

# Name color on the Strategy tab (dashboard/details/forward_test.py). One family per strategy.
GROUPS = {
    "quant": "#7c3aed",          # purple
    "rs": "#dc2626",             # red
    "technical": "#1d4ed8",      # blue
    "momentum": "#c2410c",       # orange
    "lowvol": "#0f766e",         # teal
    "sector": "#15803d",         # green
    "blend": "#4338ca",          # indigo: half technical + half relative strength (the Oct 2 / C6 score)
    "fundamental": "#92400e",    # brown
    "event": "#be185d",          # pink: earnings drift, dips, breakouts, reversal
    "combo": "#0369a1",          # sky: a 50/50 of two families
}
GROUP_LABEL = {
    "quant": "Quant", "rs": "Relative strength", "technical": "Technical", "momentum": "Momentum",
    "lowvol": "Low volatility", "sector": "Sector rotation", "blend": "Technical + relative strength",
    "fundamental": "Fundamentals", "event": "Earnings, dips, breakouts", "combo": "50/50 combo",
}

# ---------------------------------------------------------------------------------------------------- the strategies
# One dict per strategy. Ranked strategies go through the engine's own selection (be.winner_targets); their defaults = the
# Oct 2 rules (C6): score "live" (0.5 x technical + 0.5 x relative strength), relative strength tiebreak, Friday rebalance +
# Mon-Thu swaps and exits ("mwf": MIDWEEK / EXIT_BELOW / EXIT_TO_TOP below); Friday = pure top-10 by rank (no sector / no rank-20 gate), equal
# weights, half size when QQQ is below its 200-day average, no buys 5 days before earnings. "select" changes rank_targets
# keys (n, sector_cap, regime, ...), "earnings" None drops the earnings skip, "calendar" is "mwf" / "weekly"
# (Friday only) / "monthly" (last session of the month). "weights" = a rule that is not a ranking (its own weights below);
# "stop" = the live rules + an ATR stop around earnings (STOPS);
# "midweek" = other Mon-Thu swap settings;
# "replay" = the live rules replayed day by day with a changed Mon-Thu exit (atr_stop_targets).
#
# The "Now" strategies (**NOW) = one change each to the Oct 15 pinned rules: relative strength only, top 10 +
# the defensive sleeve (sector_mapping.defensive; paper lines only — live RS short-term dropped it Oct 29, 2026),
# Mon-Thu sell worse than rank 20 refilled from the top 10 / next eligible rank <= 20, do_not_buy never bought;
# "exit" = (sell below, refill from top), "regime" = another market filter; no spare-cash buys.
PLAIN = {"max_pick_rank": None, "cap_soft": False, "sector_cap": 0.4}  # walk every rank, strict max 4/sector (live Nov 6 - Dec 17, 2026; replacements use the same cap)
# The mid-week rules every C6 "mwf" strategy started with on Oct 2, 2026 (live until 2026-10-07), pinned here so a later
# live change (t187u: no top-3 swap, exit below 20) never alters a forward-test strategy: top-3 swap below rank 15,
# exit below rank 30 refilled from the best non-held top 10. Days Mon-Thu like live (Chirag, Oct 15; Mon/Wed before).
MON_THU = ["Mon", "Tue", "Wed", "Thu"]
MIDWEEK = {"enter_top": 3, "exit_below": 15, "days": MON_THU}
EXIT_BELOW, EXIT_TO_TOP = 30, 10
NOW = dict(score="rs", midweek={"enter_top": None, "exit_below": None, "days": MON_THU}, exit=(20, 10), sleeve=True,
           never_buy=True)
EQ = PLAIN                                                # (equal weight is now the only sizing)
SIMPLE = dict(select=PLAIN, earnings=None)                # a plain top-10 strategy: no rank-20 limit, no earnings skip
# the live line's config through Thu Dec 17, 2026: from Fri Dec 4, 2026 (Chirag, Nov 30) no QQQ filter and the 10-day
# stretch rule; 63-day counted double, max 4 per sector. Kept by the paper variants and the 'Live until Dec 17' line.
# Historical Dec 4 - Dec 17 rules: pin the 10-day / 15% stretch frame (do not follow a later WINNER stretch_ma change).
LIVE_CFG = dict(**{**NOW, "score": "rs_short_63", "sleeve": False}, select=PLAIN, calendar="weekly", cool_buys=True,
                stretch="stretched_live10", regime=None, group="rs")
# Current live paper line (Fri Dec 18+): equal 10/21/63, no sector cap; stretch tracks WINNER so the paper LIVE line
# stays aligned with the account when stretch_ma / stretch_max are edited on purpose.
LIVE_CFG_DEC18 = {**LIVE_CFG, "score": "rs_short", "select": {**PLAIN, "sector_cap": 1.0},
                  "stretch": "stretched_live"}
LIVE_DEC17 = "Live until Dec 17: 63 double + sector cap"
# the live line as it was through Nov 30, 2026 (QQQ half-cash filter, 20-day stretch): the Nov 4 variants below keep it
LIVE_CFG_NOV30 = {**LIVE_CFG, "stretch": "stretched_live20", "regime": "regime"}
STRATEGIES = [
    dict(name="Half tech half strength, max 4 per sector", select=PLAIN, earnings=None, group="blend",
         rule="Half technical score, half relative strength, top 10, Friday rebalance and Mon-Thu checks, with two "
              "changes from the plain blend: at most 4 stocks from any one sector, and an earnings date never blocks a buy. "
              "It still ranks the whole list. Best stocks in hottest sectors is different: it first keeps only the 3 sectors "
              "whose ETF has the best 63-day return."),
    dict(name="Top technical scores", score="tech", group="technical",
         rule="Ranks on the technical score alone (moving averages, RSI, MACD). Top 10, Friday rebalance and Mon-Thu checks."),
    dict(name="Top 10 quant scores", score="quant", tiebreak=None, select={"n": 10}, group="quant",
         rule="Holds 10 stocks: the 10 highest Quant Scores above 50 (0-100 from trend, moving averages, 20-day VWAP, RSI, "
              "MACD and Bollinger bands; a missing part counts as 50), with no relative strength tiebreak. Friday rebalance and Mon-Thu checks, equal weights. "
              "Not every stock with a Quant Score — only the top 10."),
    dict(name="Quant plus relative strength", score="quant_rs", group="quant",
         rule="Ranks on a 50/50 blend of Quant Score rank and relative strength rank. Top 10, Friday rebalance and Mon-Thu checks."),
    dict(name="Best company fundamentals", score="fundamental", calendar="monthly", select=EQ, earnings=None, group="fundamental",
         rule="Top 10 by the company-report score (Fundamental_Weight), equal weight, monthly."),
    dict(name="Low volatility in uptrend", score="low_vol", calendar="monthly", select=EQ, earnings=None, group="lowvol",
         rule="The 10 calmest stocks by 63-day volatility, and only those whose close is above the 200-day average. "
              "How far the price rose is not the rank. Equal weight, monthly. Momentum per unit of risk is a different "
              "line: it ranks 6-month return divided by 6-month volatility, every Friday, with no 200-day filter."),
    dict(name="Buy the dip", weights="dip", group="event",
         rule="Buy a stock at the close when it is 8% or more below its 50-day average; sell when it is back at the average or "
              "after 30 days; 10% each, at most 10, deepest first, checked daily."),
    dict(name="Half tech half strength, monthly", calendar="monthly", group="blend",
         rule="Half technical score, half relative strength, top 10, rebalanced on the last trading day of each month only."),
    dict(name="Above both 50-day and 200-day averages", weights="trend", group="technical",
         rule="Every Friday, each scored stock whose 50-day average is above its 200-day average gets one equal slot: "
              "1 divided by how many stocks are scored that day. A stock below that trend gets nothing, so part of the book "
              "stays in cash when few stocks qualify. Slots stay put until the next Friday. The count is however many stocks "
              "are in the uptrend, not a fixed top 10."),
    dict(name="Momentum per unit of risk", score="mom_risk", calendar="weekly", select=EQ, earnings=None, group="momentum",
         rule="Top 10 by the 6-month return divided by 6-month volatility, so more gain per unit of swing ranks higher. "
              "The 6-month return must be positive. Equal weight, every Friday. Low volatility in uptrend is a different "
              "line: it holds the calmest stocks above their 200-day average and does not rank the size of the gain."),
    dict(name="Closest to 200-day highs", score="high_200", calendar="monthly", select={**EQ, "n": 20}, earnings=None, group="momentum",
         rule="Holds the 20 stocks closest to their highest close of the last 200 trading days (close / 200-day high; "
              "1 means at the high). Equal weight, monthly."),
    dict(name="Quality plus momentum", score="quality_mom", calendar="monthly", **SIMPLE, group="fundamental",
         rule="Top 10 by half the company-report score (Fundamental_Weight, the quality rank) and half the 12-1 month momentum "
              "rank (return from 12 months ago to 1 month ago). Monthly, equal weights."),
    dict(name="Post-earnings winners", score="drift", calendar="weekly", **SIMPLE, group="event",
         rule="Stocks whose last earnings reaction beat SPY, biggest jump first. A morning report is judged that same day; "
              "an afternoon report is judged the next session. That one-day jump versus SPY is kept for 60 trading days. "
              "Top 10, every Friday. There is no EPS-surprise feed, so the price jump stands in for the beat."),
    dict(name="Best stocks in hottest sectors", score="sector_rot", calendar="weekly", **SIMPLE, group="sector",
         rule="The 3 sector ETFs with the best 63-day (about 3-month) return, then the best half-technical half-relative-strength "
              "scores inside only those sectors. Top 10, every Friday, no Mon-Thu checks, and an earnings date "
              "never blocks a buy. Half tech half strength, max 4 per sector is different: it ranks the whole list and can hold any sector."),
    dict(name=RS_FRIDAYS, **NOW, calendar="weekly", group="rs",
         rule="Relative strength, top 10, the five defensive stocks, with the Friday rebalance only. "
              "Mon-Thu does not sell or replace anything."),
    dict(name="Relative strength, top 15", **NOW, select={"n": 15}, group="rs",
         rule="Relative strength only, Friday rebalance, Mon-Thu sell below rank 20, with 15 ranked stocks "
              "plus the five defensive stocks."),
    dict(name=LIVE_NOW, **{**NOW, "score": "rs_short", "sleeve": False}, group="rs",
         rule="Traded live Oct 29 - Nov 5, 2026 (Chirag): relative strength over 10, 21 and 63 trading days (60% stock vs its sector "
              "ETF, 40% that ETF vs SPY), top 10 equal weight (no defensive sleeve), Friday rebalance + Mon-Thu sell below "
              "rank 20 refilled by the next eligible stock ranked 20 or better (earnings within 5 days skipped). "
              "do_not_buy never bought."),
    dict(name="Longer-term relative strength", **{**NOW, "score": "rs_long"}, group="rs",
         rule="Relative strength measured over 63, 126 and 252 trading days (about 3 months, 6 months "
              "and 1 year), top 10 plus the five defensive stocks, Friday rebalance, Mon-Thu sell below rank 20. "
              "Same blend on each window: 60% the stock versus its sector ETF, 40% that ETF versus SPY."),
    dict(name="Mostly relative strength plus technical", **{**NOW, "score": "tech30"}, group="blend",
         rule="Top 10 plus the five defensive stocks, Friday rebalance, Mon-Thu sell below rank 20, ranked 30% technical "
              "score and 70% relative strength."),
    dict(name="Relative strength among calm stocks", **{**NOW, "score": "rs_calm"}, group="rs",
         rule="Relative strength, top 10, the five defensive stocks, Mon-Thu sell below rank 20, limited to "
              "the calmer half of the list. A stock can be bought only when its 63-day volatility is at or below the middle of "
              "the list that day. A holding that moves into the jumpier half is sold on Mon-Thu."),
    dict(name=BLEND, blend=NOW_HALVES, ranked=True, group="combo",
         rule="Two independent halves of 50% each. Half 1 = Short-term relative strength (Friday rebalance + Mon-Thu sell "
              "below rank 20, refilled from the top 10); half 2 = Relative strength, Fridays only. Each half follows its own "
              "line exactly; a stock both pick is held by both, each paying from its own half (no overlap rule). "
              "Value = the average of the two lines."),
    dict(name="Short-term relative strength, skip stretched", **{**NOW, "score": "rs_short_cool", "sleeve": False}, group="rs",
         rule="Nov 4, 2026 paper line (not the Dec 18 live stretch rule): Short-term relative strength, top 10, with Mon-Thu sell "
              "below rank 20, but a stock more than 8% above its 20-day average cannot be bought or kept that day. "
              "The live line instead skips new buys more than 15% above the 10-day average and trades Fridays only."),
    dict(name="Short-term relative strength, max 3 per sector", **{**NOW, "score": "rs_short", "sleeve": False},
         select={**PLAIN, "sector_cap": 0.3}, group="rs",
         rule="Nov 4, 2026 (Chirag): same as Short-term relative strength (Mon-Thu sell below rank 20, equal 10/21/63, no stretch "
              "rule — not the Dec 18 Friday-only live line), but at most 3 of the 10 stocks from one sector "
              "(the next best rank from another sector fills the slot)."),
    dict(name="Short-term relative strength, max 2 per sector", **{**NOW, "score": "rs_short", "sleeve": False},
         select={**PLAIN, "sector_cap": 0.2}, group="rs",
         rule="Nov 4, 2026 (Chirag): same as Short-term relative strength (Mon-Thu sell below rank 20, equal 10/21/63, no stretch "
              "rule — not the Dec 18 Friday-only live line), but at most 2 of the 10 stocks from one sector "
              "(the next best rank from another sector fills the slot)."),
    dict(name="Short-term relative strength, 5%/1% exits, refill next day", **{**NOW, "score": "rs_short", "sleeve": False},
         select=PLAIN, calendar="weekly", tpsl=(0.05, 0.01), refill=True, group="rs",
         rule="Nov 4, 2026 (Chirag): Friday-only short-term RS (equal 10/21/63, max 4 per sector, no stretch rule — not the "
              "Dec 18 live stretch line), but each trading day a holding whose close is "
              "+5% or more above its entry close is sold (take profit), or -1% or more below it (stop); the next trading day the freed cash "
              "buys the best-ranked eligible stock not held (live ranking, positive score, never a do-not-buy or a stock "
              "sold this week). Friday rebalances back to the plain top 10."),
    dict(name=LIVE_COLD, **{**NOW, "score": "rs_short_cold", "sleeve": False},
         select=PLAIN, calendar="weekly", group="rs",
         rule="Nov 4, 2026 (Chirag): Friday-only short-term RS (equal 10/21/63, max 4 per sector, no stretch rule — not the "
              "Dec 18 live stretch line), but no stock from the 2 sectors "
              "with the best 1-year return (the Home tab sector table: equal-weight mean of each sector's stocks) is bought "
              "or kept; the next ranks fill the 10 slots."),
    dict(name=COLD_COOL, **{**NOW, "score": "rs_short_cold", "sleeve": False},
         select=PLAIN, calendar="weekly", cool_buys=True, group="rs",
         rule="Nov 4, 2026 (Chirag): Friday-only short-term RS skipping the top 2 sectors (1-year), and a stock more than 8% above its 20-day average "
              "is not newly bought (a held one is kept, not topped up); the next ranks fill the 10 slots."),
    dict(name=LIVE_COOL, **LIVE_CFG_DEC18,
         rule="Live from Fri Dec 18, 2026 (Chirag, Dec 17): Short-term relative strength over 10/21/63 days weighted equally, top 10 equal weight, no sector limit, "
              "99% invested whatever QQQ does, Fridays only; a stock more than 15% above its 10-day average is not newly bought (a held one in the top 10 is kept, not topped up; leftover target weight stays cash); "
              "the next ranks fill the 10 slots. do_not_buy never bought. "
               "History: live Nov 6 - Dec 3 with the 63-day counted double, max 4 per sector, 20-day stretch and the QQQ half-cash filter; Dec 4 - Dec 17 with the 63-day counted double, max 4 per sector, 10-day stretch and no QQQ filter (see the 'Live until Dec 17' line). This paper line is replayed from Oct 29 with the Dec 18 rules."),
    dict(name=LIVE_DEC17, **LIVE_CFG,
         rule="Dec 17, 2026 paper line (Chirag): the live rules as they were from Fri Dec 4 through Thu Dec 17, 2026 - 10/21/63-day relative strength with the 63-day counted double, top 10 equal weight (max 4 per sector), 10-day stretch rule, no QQQ filter, Friday only. Replayed from Oct 29 for comparison with the new live rules."),
    dict(name="Live, score-weighted", **LIVE_CFG_NOV30, score_weight=True,
         rule="Nov 4, 2026 (Chirag): the live line as of Nov 30 (63-day heavy, 20-day stretch, half cash when QQQ is below its 200-day), but each Friday the 10 picks are weighted by their score instead of equally."),
    dict(name="Live, 8 stocks", **{**LIVE_CFG_NOV30, "select": {**PLAIN, "n": 8}},
         rule="Nov 4, 2026 (Chirag): the live line as of Nov 30 (63-day heavy, 20-day stretch, half cash when QQQ is below its 200-day) with 8 stocks (max 3 per sector) instead of 10."),
    # Dec 2, 2026 paper-only concentration tests on the live rules of Dec 4 - Dec 17, 2026 (LIVE_CFG: 63-day heavy, 10-day
    # stretch, no QQQ filter, max 4 per sector). Never traded; replayed from Oct 29 like every line.
    dict(name="Live rules, 6 stocks", **{**LIVE_CFG, "select": {**PLAIN, "n": 6}},
         rule="Dec 2, 2026 paper test: the live rules of Dec 4 - Dec 17, 2026 (63-day heavy relative strength, 10-day stretch rule, no QQQ filter, Friday only) with 6 stocks (max 2 per sector) instead of 10. Paper only."),
    dict(name="Live rules, 15 stocks", **{**LIVE_CFG, "select": {**PLAIN, "n": 15}},
         rule="Dec 2, 2026 paper test: the live rules of Dec 4 - Dec 17, 2026 (63-day heavy relative strength, 10-day stretch rule, no QQQ filter, Friday only) with 15 stocks (max 6 per sector) instead of 10. Paper only."),
    dict(name="Live rules, no sector cap", **{**LIVE_CFG, "select": {**PLAIN, "sector_cap": 1.0}},
         rule="Dec 2, 2026 paper test: the live rules of Dec 4 - Dec 17, 2026 (63-day heavy) with 10 stocks but no per-sector limit (live then held at most 4 per sector; from Fri Dec 18 live has no sector limit and weights 10/21/63 equally). Paper only."),
    dict(name="Live until Nov 5 (10/21/63 equal)", **{**LIVE_CFG_NOV30, "score": "rs_short"},
         rule="Nov 4, 2026 (Chirag): paper line - the Nov 6 live rules (Fridays only, 20-day stretch rule, half cash when QQQ is below its 200-day, max 4 per sector) but with 10/21/63-day relative strength weighted equally instead of the 63-day counted double. Paper only; the account itself traded Short-term relative strength (Friday + Mon-Thu sells) through Thu Nov 5."),
    dict(name="Half relative strength, half buy the dip", blend=(LIVE_NOW, "Buy the dip"), group="combo",
         rule="Nov 4, 2026 (Chirag): 50% Short-term relative strength + 50% Buy the dip, each half follows its own line."),
    dict(name="Half relative strength, half worst sectors", blend=(LIVE_NOW, "Best stocks in worst sectors (2 months)"),
         group="combo", rule="Nov 4, 2026 (Chirag): 50% Short-term relative strength + 50% Best stocks in worst sectors "
                             "(2 months), each half follows its own line."),
    dict(name="Half low vol, half sector rotation every 2 weeks", combo=dict(legs=(LV, ("sr63", "full", "2week", 0.5))),
         group="combo",
         rule="50/50: low-volatility half monthly + sector-rotation half (63 days) rebalanced every other Friday, no overlap."),
    dict(name="Half low vol, half sector Friday swap", combo=dict(legs=(LV, ("sr63", "swap10", "week", 0.5))),
         group="combo",
         rule="50/50: low-volatility half monthly + sector-rotation half that only swaps (keeps top 10) on Fridays."),
    dict(name="Half low vol, half risk-adjusted momentum", combo=dict(legs=(LV, ("vam", "full", "week", 0.5))),
         group="combo",
         rule="50/50: low-volatility half monthly + volatility-adjusted momentum (6-month return / 6-month volatility), top 10, "
              "equal weight, weekly, no overlap."),
    dict(name="Half low vol, half calm relative strength", combo=dict(legs=(LV, ("calm", "full", "week", 0.5))),
         group="combo",
         rule="50/50: low-volatility half monthly + relative strength among stocks at or below the median 63-day volatility, "
              "rebalanced weekly, no Mon-Thu checks, no overlap."),
    dict(name="Break above 200-day average (2 days)", b200=dict(tp=0.2, days=2, buffer=0.98), earnings=None, group="event",
         rule="Buy a stock on the 2nd close in a row above its 200-day average after a close at or below it (10% each, at most 10, calmest first). Sell at +20% from the entry or when the close is 2% or more below the 200-day average (no other stop). Checked at the close."),
    dict(name="Break above 200-day average (4 days)", b200=dict(tp=0.2, days=4, buffer=0.98), earnings=None, group="event",
         rule="Buy a stock on the 4th close in a row above its 200-day average after a close at or below it (10% each, at most 10, calmest first). Sell at +20% from the entry or when the close is 2% or more below the 200-day average (no other stop). Checked at the close."),
    dict(name="Technical surge with 20% take-profit", event=dict(kind="tech80", tp=0.2), earnings=None, group="event",
         rule="Buy when the stock's Technical_Score percentile (among the day's stocks) crosses above 80; sell when it falls below 60 or at +20% from the entry (10% each, at most 10, calmest first; checked at the close)."),
    dict(name="Technical rise, exit if extreme", event=dict(kind="tech70", tp=None), earnings=None, group="event",
         rule="Buy when the Technical_Score percentile crosses above 70 (not if already 90+); sell when it falls below 60 or reaches 90 or above (10% each, at most 10, calmest first; checked at the close)."),
    dict(name="10-day average crosses above 30-day", event=dict(kind="ma10_30", tp=None), earnings=None, group="event",
         rule="Buy on the 2nd close after the 10-day average crosses above the 30-day; sell when the 10-day is 2% or more below the 30-day (10% each, at most 10, calmest first; checked at the close)."),
    dict(name="Golden cross (50-day above 200-day)", event=dict(kind="golden", tp=0.2), earnings=None, group="event",
         rule="Buy on the 2nd close after the 50-day average crosses above the 200-day; sell when the 10-day drops below the 50-day or at +20% from the entry (10% each, at most 10, calmest first; checked at the close)."),
    dict(name="MACD bullish cross above 200-day", event=dict(kind="macd", tp=0.2), earnings=None, group="event",
         rule="Buy when MACD(12,26) crosses above its 9-day signal line with the close above the 200-day average; sell when MACD crosses below the signal or at +20% from the entry (10% each, at most 10, calmest first; checked at the close)."),
    dict(name="New 20-day high breakout", event=dict(kind="donchian"), earnings=None, group="event",
         rule="Turtle-style: buy on a close at a new 20-day high; sell on a close at a 10-day low (10% each, at most 10, calmest first; checked at the close)."),
    dict(name="Bounce from lower Bollinger band", event=dict(kind="bollinger", stop=0.05), earnings=None, group="event",
         rule="Buy when the close is below the lower Bollinger band (20, 2) with the close above the 200-day average; sell when the close is at or above the middle band or 5% below the entry (10% each, at most 10, calmest first; checked at the close)."),
    dict(name="Fast EMA crosses above slow EMA", event=dict(kind="ema"), earnings=None, group="event",
         rule="Buy on the 2nd close after the 9-day EMA crosses above the 21-day EMA; sell when the 9-day crosses below the 21-day (10% each, at most 10, calmest first; checked at the close)."),
    dict(name="Minervini uptrend template", event=dict(kind="minervini"), earnings=None, group="event",
         rule="Buy when price > SMA50 > SMA150 > SMA200, the SMA200 is up over 1 month, within 25% of the 52-week high and over 30% above the 52-week low; sell on a close below the SMA50 (10% each, at most 10, calmest first; checked at the close)."),
    dict(name="Near 52-week highs", event=dict(kind="high52", stop=0.08), earnings=None, group="event",
         rule="Buy when the close gets within 5% of its 52-week high and is above the 200-day average; sell 8% below the entry or on a close below the SMA50 (10% each, at most 10, calmest first; checked at the close)."),
    dict(name="Uptrend with healthy RSI", event=dict(kind="ma_rsi"), earnings=None, group="event",
         rule="Buy when the SMA50 is above the SMA200 and RSI(14) is 50-70; sell when RSI(14) falls below 40 (10% each, at most 10, calmest first; checked at the close)."),
    dict(name="Best stocks in worst sectors (2 weeks)", worst=dict(look=10), earnings=None, group="event",
         rule="Each day, find the 3 sectors (sector_mapping.py) with the worst average stock return over the last 14 days (10 sessions); hold the top 10 stocks across them by Strategy_Score (the signal-analysis score), 10% each. Sell at +10% or -3% from the entry close; freed cash buys the best unheld stock of the current 3 worst sectors (not one sold that same day) (fewer than 10 eligible: the rest stays cash). Skips do-not-buy and manual buy blocks. Checked at the close."),
    dict(name="Best stocks in worst sectors (1 month)", worst=dict(look=21), earnings=None, group="event",
         rule="Each day, find the 3 sectors (sector_mapping.py) with the worst average stock return over the last month (21 sessions); hold the top 10 stocks across them by Strategy_Score (the signal-analysis score), 10% each. Sell at +10% or -3% from the entry close; freed cash buys the best unheld stock of the current 3 worst sectors (not one sold that same day) (fewer than 10 eligible: the rest stays cash). Skips do-not-buy and manual buy blocks. Checked at the close."),
    dict(name="Best stocks in worst sectors (2 months)", worst=dict(look=42), earnings=None, group="event",
         rule="Each day, find the 3 sectors (sector_mapping.py) with the worst average stock return over the last 2 months (42 sessions); hold the top 10 stocks across them by Strategy_Score (the signal-analysis score), 10% each. Sell at +10% or -3% from the entry close; freed cash buys the best unheld stock of the current 3 worst sectors (not one sold that same day) (fewer than 10 eligible: the rest stays cash). Skips do-not-buy and manual buy blocks. Checked at the close."),
    dict(name="Golden cross confirmed by MACD", event=dict(kind="golden_macd"), earnings=None, group="event",
         rule="Buy when the SMA50 is above the SMA200 and MACD is above its signal; sell when MACD falls below the signal (10% each, at most 10, calmest first; checked at the close)."),
    dict(name="Worst news sentiment (top 10)", news=dict(n=10, min_articles=5), earnings=None, group="event",
         rule="Every Friday, hold the 10 stocks with the most negative news SentimentScore from that day's bottom-45 "
              "news universe (the same buyable order as run_all.news_symbols: positive RS ranks first, then unranked / "
              "score <= 0; historically reconstructed from the saved RS score when the exact news-run list was not stored). "
              "A stock needs at least 5 labeled articles (Positive+Negative in sentiment_history) and a SentimentScore < 0 "
              "to qualify; equal weight 10% each, cash if fewer than 10. No earnings skip. Skips do_not_buy and manual buy "
              "blocks. Sentiment comes from the Friday support job (factor_history / sentiment_history); the strategy "
              "starts on the first Friday with enough scores and never invents fake scores."),
]

def _common_rules(c):
    """The limits a line inherits from strategy_targets / be.winner_targets, said once (appended to its rule)."""
    if c.get("combo"):
        return "" if c["name"].startswith("Live") or c["name"] == LIVE else " do_not_buy stocks are never held."
    if c.get("blend"):
        return ""
    if c.get("event") or c.get("b200") or c.get("weights"):
        return " do_not_buy stocks are never held."
    if c.get("worst") or c.get("news"):
        return ""
    sel = {**PIN, **(c.get("select") or {})}
    cap = int(np.floor(sel["sector_cap"] * sel["n"] + 1e-9))
    earn = c.get("earnings", EARN_DAYS)
    # the line's own QQQ filter (strategy_targets: regime default "regime"; None = no filter) and its own sizing
    qqq = ("weights halved at a rebalance while QQQ is below its 200-day average" if c.get("regime", "regime")
           else "no QQQ filter: about 99% invested whatever QQQ does")
    sizing = "weighted by score instead of equally" if c.get("score_weight") else "equal weight"
    return (f" Common rules: {sizing}; {'no sector limit' if sel['sector_cap'] >= 1 else f'at most {cap} per sector'}; "
            f"{f'no new buy within {earn} trading days before earnings' if earn else 'earnings dates never block a buy'}; "
            f"only scores above 0 are picked; {qqq}; "
            "do_not_buy stocks are never held.")
for _c in STRATEGIES:                                     # the limits the code applies (said once, here)
    _c["rule"] += _common_rules(_c)
    if _c.get("group") not in GROUPS:
        raise ValueError(f"{_c['name']}: missing color group")
GROUP_OF = {c["name"]: c["group"] for c in STRATEGIES}

# Display names on the Strategy tab (Chirag, Dec 18, 2026). The stored names above stay the keys of the saved
# forward-test history (forward_strategies / forward_strategies_holdings); only what the dashboard shows changes.
# Names of the short-term RS lines lead with what differs between them (weighting, sector cap, stretch, calendar).
# "(last traded <date>)": the line's rules were traded on the real account, last on that date.
# "(live from Dec 18)": the Dec 18 rules, traded live from the Fri Dec 18, 2026 2:30 PM CT rebalance.
# A line that was never traded live gets no suffix.
# Live history (sleeves.STRATEGY, git log, live ledger): Short-term relative strength Oct 29 - Thu Nov 5;
# skip-stretched-buys rules Fri Nov 6 - Dec 3 (63-day double, 20-day stretch, QQQ half-cash; no paper line keeps exactly
# those rules); Dec 4 - Thu Dec 17 (63-day double, max 4 per sector, 10-day stretch, no QQQ filter); Dec 17 manual
# leveraged ETFs; Dec 18 rules from Fri Dec 18.
DISPLAY_NAMES = {
    LIVE_COOL: "Equal 10/21/63, no sector cap (live from Dec 18)",
    LIVE_DEC17: "63-day double, max 4 per sector (last traded Dec 17)",
    LIVE_NOW: "Short-term RS, Mon-Thu sells below rank 20, no stretch rule (last traded Nov 5)",
    "Live until Nov 5 (10/21/63 equal)": "Equal 10/21/63, Friday only, 20-day stretch, QQQ half-cash",
    "Short-term relative strength, skip stretched": "Short-term RS, Mon-Thu, exclude stocks >8% above 20-day average",
    "Live, score-weighted": "63-day double, score-weighted, 20-day stretch, QQQ half-cash",
    "Live, 8 stocks": "63-day double, 8 stocks, 20-day stretch, QQQ half-cash",
    "Live rules, 6 stocks": "63-day double, 6 stocks",
    "Live rules, 15 stocks": "63-day double, 15 stocks",
    "Live rules, no sector cap": "63-day double, no sector cap",
}

AUTO_LIVE = "Alpaca account"             # the real account row while automated trading is on
PAUSED_LIVE = "Alpaca account (paused)"  # the real account row while the kill switch is on


def live_account_label():
    """Strategy-tab label of the real Alpaca account row: 'Alpaca account (paused)' while the kill switch is on
    (Reports/TRADING_PAUSED, trading_pause.py), 'Alpaca account' otherwise. Read on every call,
    so flipping `trading_pause.py on/off` changes the label without a code change."""
    import trading_pause
    return PAUSED_LIVE if trading_pause.is_paused() else AUTO_LIVE


def display_name(name):
    """The Strategy-tab label of a stored strategy name (unchanged when there is no rename)."""
    name = str(name)
    if name == LIVE + LIVE_MARK:
        return live_account_label()
    return DISPLAY_NAMES.get(name, name)


STOPS = {"pre": dict(k=3.5, arm_days=7, gap_open=True), "post": dict(k=3.0, after=10)}   # atr_stop_targets settings
FWD_BARS_START = "2026-05-01"      # ~100 sessions before the start: the 50-day volume average is full by Oct 2
_NO_SAVE = datetime(2000, 1, 1, tzinfo=be.EASTERN)   # be.keep_decision_bars(now=this) only reads Reports/decision_bars.csv

def _wide(df, col, index="Date"):
    return df.pivot(index=index, columns="Symbol", values=col).sort_index()

def _pct(w):
    return w.rank(axis=1, pct=True)

def _carry(w, days):
    """Weights that only change on `days` (carried in between)."""
    return w[days.to_numpy(bool)].reindex(w.index).ffill().fillna(0.0)

def forward_bars(fetch=True):
    """Daily bars with volume for the VWAP / volume rules from the SQLite bars_daily table (single source of truth).

    When fetch=True, incrementally refreshes tradable + SPY/QQQ into bars_daily (append-only: only dates after each
    symbol's latest stored day, with a short overlap; never rebuilds). On a download failure the existing DB rows are
    used. Returns a one-element list for bar_features (same shape as the old pickle-pair API)."""
    syms = list(be.TRADABLE) + [s for s in be.BENCHMARKS if s not in be.TRADABLE]   # + QQQ / SPY (provisional)
    if fetch:
        try:
            # today's bar from 3:05 PM CT (same as the old forward_bars.pkl refresh)
            be.refresh_daily_bars(syms, start=FWD_BARS_START, close_buffer_min=be.AFTER_CLOSE_BAR_MIN)
        except Exception as e:
            print(f"bars not refreshed ({type(e).__name__}: {e}); using bars_daily as stored")
    bars = be.apply_history_start(db.load_bars(symbols=syms))
    if not len(bars):
        return []
    # Two views of the same table, matching the old [forward_bars.pkl, bars_daily_long.pkl] pair:
    # bar_features computes rolling VWAP/ATR on each source then combine_first (recent wins on overlap).
    # A single merged frame would recompute those windows over the full history and shift backtests.
    recent = bars[bars["Date"] >= pd.Timestamp(FWD_BARS_START)].reset_index(drop=True)
    return [recent, bars]

def bar_features(sources, dates, cols):
    """Close / 20-day VWAP (the copy's daily-bar VWAP: typical price x volume), the volume jump (5-day / 50-day average
    volume), ATR(14) / close and open / close, computed inside each download so splits and dividends stay consistent; the newest download wins where its
    window is full. Decision days use their 2:30 PM bar, like signal_analysis.csv."""
    out = {k: pd.DataFrame(index=dates, columns=cols, dtype=float) for k in ("vwap_ratio", "atr_ratio", "open_ratio")}
    for b in sources:
        b = be.keep_decision_bars(b.sort_values(["Symbol", "Date"]).reset_index(drop=True), now=_NO_SAVE)
        w = {c: b.pivot_table(index="Date", columns="Symbol", values=c) for c in be.BAR_COLS}
        v = w["Volume"].replace(0, np.nan)
        vwap = ((w["High"] + w["Low"] + w["Close"]) / 3 * v).rolling(20).sum() / v.rolling(20).sum()
        pc = w["Close"].shift(1)                         # ATR: Wilder 14, as in be.calculate_technical_indicators
        tr = np.fmax(w["High"] - w["Low"], np.fmax((w["High"] - pc).abs(), (w["Low"] - pc).abs()))
        atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
        new = {"vwap_ratio": w["Close"] / vwap,
               "atr_ratio": atr / w["Close"], "open_ratio": w["Open"] / w["Close"]}
        for k in out:
            out[k] = out[k].combine_first(new[k].reindex(index=dates, columns=cols))
    return out

def quant_score(f, vwap_ratio):
    """The copy folder's Quant_Score (Stock Analysis Test Strategy/backtest_engine.quant_score), 0-100, from the saved
    signal_analysis.csv columns + the bars' VWAP: the average of price above its 5 moving averages, the moving-average
    stack, price vs the 20-day VWAP, RSI(14), the MACD histogram (point-in-time scaled), Bollinger %B (20 days) and the
    20-day slope of the 200-day average (a missing part counts as 50)."""
    c, ma = f["Close"], {n: f[f"ma_{n}"] for n in (10, 30, 50, 100, 200)}
    mid, sd = c.rolling(be.BB_WINDOW).mean(), c.rolling(be.BB_WINDOW).std()
    parts = [sum((c > m).astype(float) for m in ma.values()) / 5 * 100,
             sum((ma[a] > ma[b]).astype(float) for a, b in ((10, 30), (30, 50), (50, 100), (100, 200))) / 4 * 100,
             (50 + 2500 * (vwap_ratio - 1)).clip(0, 100),
             f["RSI"].clip(0, 100),
             (50 + (f["macd"] - f["MACD Signal"]).apply(be.pit_scale) / 2).clip(0, 100),
             ((c - (mid - 2 * sd)) / (4 * sd).replace(0, np.nan)).clip(0, 1) * 100,
             (50 + 1250 * (ma[200] / ma[200].shift(20) - 1)).clip(0, 100)]
    return sum(p.fillna(50.0) for p in parts) / len(parts)

def dip_weights(c, ma50, eligible, depth=0.08, max_hold=30, n=10):
    """test_buy_high_sell_low.ipynb as a portfolio: buy at the close 8% or more below the 50-day average, sell at the close
    back at/above it or after max_hold sessions (not bought back that day); 1/n each, at most n at once (deepest first)."""
    C, M, E = c.to_numpy(float), ma50.to_numpy(float), eligible.to_numpy(bool)
    out, held = np.zeros(C.shape), {}
    for t in range(len(C)):
        sold = set()
        for j in list(held):
            held[j] += 1
            if not C[t, j] < M[t, j] or held[j] >= max_hold:
                del held[j]
                sold.add(j)
        gap = np.nan_to_num(1 - C[t] / M[t], nan=-1.0)
        new = [j for j in np.argsort(-gap, kind="stable") if E[t, j] and gap[j] >= depth and j not in held and j not in sold]
        for j in new[:n - len(held)]:
            held[j] = 0
        out[t, list(held)] = 1 / n
    return pd.DataFrame(out, index=c.index, columns=c.columns)

def breakout200_weights(c, ma200, eligible, vol, tp, stop=None, buffer=1.0, n=10, start=None, days=3):
    """200-day breakout (Chirag, Oct 19, 2026): a stock that closed at/below its 200-day average and then closes above it
    `days` sessions in a row is bought at that close (Oct 19: N = 1-5 variants) (1/n of equity, at most n open; more signals than free slots: lowest
    63-day volatility first; cash left unused stays cash). Daily exit at the close (the forward test has closes only, not the
    2:35 PM CT price): +tp from the entry close, the close below buffer x the 200-day average, or (stop) -stop from entry.
    An exit's cash waits for the next signal. Entries only from `start` on (flat at the start)."""
    C, M, E = c.to_numpy(float), ma200.reindex_like(c).to_numpy(float), eligible.reindex_like(c).fillna(False).to_numpy(bool)
    V = vol.reindex_like(c).to_numpy(float)
    above = np.nan_to_num(C > M, nan=False) & np.isfinite(M)
    out, held = np.zeros(C.shape), {}
    t0 = int(np.searchsorted(c.index.values, np.datetime64(pd.Timestamp(start)))) if start is not None else 0
    for t in range(len(C)):
        for j in list(held):
            px, e = C[t, j], held[j]
            if px >= e * (1 + tp) or px < buffer * M[t, j] or (stop is not None and px <= e * (1 - stop)):
                del held[j]
        if t >= max(t0, days):
            sig = ~above[t - days] & E[t]
            for k in range(days):
                sig = sig & above[t - k]
            new = [j for j in np.argsort(np.nan_to_num(V[t], nan=np.inf), kind="stable") if sig[j] and j not in held]
            for j in new[:n - len(held)]:
                held[j] = C[t, j]
        out[t, list(held)] = 1 / n
    return pd.DataFrame(out, index=c.index, columns=c.columns)

def event_slot_weights(c, entry, exit_, eligible, vol, tp=None, n=10, start=None, stop=None, max_days=None):
    """Event lines (Chirag, Oct 19, 2026), sized like the 200-day breakouts: buy at the close of a day `entry` is True
    (1/n of equity, at most n open; more signals than free slots: lowest 63-day volatility first; unused cash stays cash);
    sell at a later close when `exit_` is True or (tp) the close is +tp from the entry close. Entries only from `start`."""
    C = c.to_numpy(float)
    N = entry.reindex_like(c).fillna(False).to_numpy(bool) & eligible.reindex_like(c).fillna(False).to_numpy(bool)
    X, V = exit_.reindex_like(c).fillna(False).to_numpy(bool), vol.reindex_like(c).to_numpy(float)
    out, held = np.zeros(C.shape), {}
    t0 = int(np.searchsorted(c.index.values, np.datetime64(pd.Timestamp(start)))) if start is not None else 0
    for t in range(len(C)):
        for j in list(held):
            e, t_in = held[j]
            if X[t, j] or (tp is not None and C[t, j] >= e * (1 + tp)) or (stop is not None and C[t, j] <= e * (1 - stop)) \
                    or (max_days is not None and t - t_in >= max_days):
                del held[j]
        if t >= t0:
            new = [j for j in np.argsort(np.nan_to_num(V[t], nan=np.inf), kind="stable") if N[t, j] and j not in held]
            for j in new[:n - len(held)]:
                held[j] = (C[t, j], t)
        out[t, list(held)] = 1 / n
    return pd.DataFrame(out, index=c.index, columns=c.columns)

def event_signals(inp, kind):
    """(entry, exit) Date x Symbol frames of the 5 event lines. pct = the day's percentile (0-100) of Technical_Score
    (signal_analysis combined_signal) among the eligible stocks. Crosses are fresh: below the day before the run starts."""
    m10, m30, m50, m200, eg = inp["ma10"], inp["ma30"], inp["ma50"], inp["ma200"], inp["eligible"]
    pct = inp["scores"]["tech"].where(eg).rank(axis=1, pct=True) * 100
    prev = pct.shift(1)
    two = lambda a: a & a.shift(1, fill_value=False) & ~a.shift(2, fill_value=True)   # fresh cross, 2 closes above
    if kind == "tech80":
        return (pct > 80) & (prev <= 80), pct < 60
    if kind == "tech70":
        return (pct > 70) & (prev <= 70) & (pct < 90), (pct < 60) | (pct >= 90)
    if kind == "ma10_30":
        return two(m10 > m30), m10 <= 0.98 * m30
    if kind == "golden":
        return two(m50 > m200), m10 < m50
    c = inp["close"]
    up = c > c.rolling(200).mean()                       # SMA200 from the closes (same as ma_200)
    cross = lambda a: a & ~a.shift(1, fill_value=True)   # fresh cross on this close
    if kind == "macd":
        macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
        a = macd > macd.ewm(span=9, adjust=False).mean()
        return cross(a) & up, cross(~a)
    if kind == "donchian":
        return c >= c.rolling(20).max(), c <= c.rolling(10).min()
    if kind == "bollinger":
        mid, sd = c.rolling(20).mean(), c.rolling(20).std()
        return (c < mid - 2 * sd) & up, c >= mid
    if kind == "ema":
        a = c.ewm(span=9, adjust=False).mean() > c.ewm(span=21, adjust=False).mean()
        return two(a), cross(~a)
    # Oct 19 (11:47 PM) additions. A state rule ("price > SMA50 > ..."): bought on the close it turns true (fresh).
    fresh = lambda a: a & ~a.shift(1, fill_value=True)
    ema = lambda x, n: x.ewm(span=n, adjust=False).mean()
    macd_up = lambda x: (ema(x, 12) - ema(x, 26)) > ema(ema(x, 12) - ema(x, 26), 9)
    def rsi(n):
        d = c.diff()
        g, l = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(), (-d).clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
        return 100 - 100 / (1 + g / l.replace(0, np.nan))
    s50, s150, s200 = c.rolling(50).mean(), c.rolling(150).mean(), c.rolling(200).mean()
    if kind == "ema_adx":                                # ADX(14) from closes only (no highs / lows saved): |close change|
        d = c.diff()
        pdm, mdm, tr = d.clip(lower=0), (-d).clip(lower=0), d.abs()
        sm_ = lambda x: x.ewm(alpha=1 / 14, adjust=False).mean()
        pdi, mdi = 100 * sm_(pdm) / sm_(tr), 100 * sm_(mdm) / sm_(tr)
        adx = sm_(100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan))
        a = ema(c, 9) > ema(c, 21)
        return two(a) & (adx > 25), cross(~a)
    if kind == "minervini":
        hi, lo = c.rolling(252).max(), c.rolling(252).min()
        a = (c > s50) & (s50 > s150) & (s150 > s200) & (s200 > s200.shift(21)) & (c >= 0.75 * hi) & (c > 1.3 * lo)
        return fresh(a), c < s50
    if kind == "high52":
        return fresh((c >= 0.95 * c.rolling(252).max()) & (c > s200)), c < s50
    if kind == "ma_rsi":
        r14 = rsi(14)
        return fresh((s50 > s200) & (r14 >= 50) & (r14 <= 70)), r14 < 40
    if kind == "golden_macd":
        a = macd_up(c)
        return fresh((s50 > s200) & a), ~a
    raise ValueError(kind)

def earnings_drift(c, spy, earnings, hold=60):
    """Excess return vs SPY (%) of each stock's last earnings reaction day (the report day for AM reports, else the next
    session), kept for `hold` sessions from that close; NaN otherwise."""
    out, idx = np.full(c.shape, np.nan), c.index
    pos = {s: j for j, s in enumerate(c.columns)}
    e = earnings[earnings["Symbol"].isin(pos)].sort_values("Earnings Date")
    for sym, day, when in zip(e["Symbol"], e["Earnings Date"], e.get("Time", pd.Series("", index=e.index)).astype(str)):
        k = idx.searchsorted(day, side="left" if when.strip().upper() == "AM" else "right")
        if 1 <= k < len(idx):
            j = pos[sym]
            out[k:k + hold, j] = (c.iat[k, j] / c.iat[k - 1, j] - spy.iat[k] / spy.iat[k - 1]) * 100
    return pd.DataFrame(out, index=idx, columns=c.columns)

def earnings_events(dates, cols, earnings):
    """[(column, report day, reaction-day row)] per report in `dates`: the reaction day is the report day for AM reports,
    else the next session (after-close reports)."""
    pos, ev = {s: j for j, s in enumerate(cols)}, []
    e = earnings[earnings["Symbol"].isin(pos)]
    for sym, day, when in zip(e["Symbol"], e["Earnings Date"], e.get("Time", pd.Series("", index=e.index)).astype(str)):
        r = dates.searchsorted(day, side="left" if when.strip().upper() == "AM" else "right")
        if r < len(dates):
            ev.append((pos[sym], day, r))
    return ev

def atr_stop_targets(inp, k=3.0, after=None, arm_days=None, gap_open=False, exit_to_top="winner"):
    """The Oct 2 live rules (mid-week rules pinned: MIDWEEK / EXIT_BELOW / EXIT_TO_TOP) + an ATR trailing stop around earnings. They are replayed day by day with the engine's own
    pieces, exactly as be.winner_targets does (Friday selection with the real holdings, Mon-Thu swaps and exits). Stop
    window: after = from the reaction day through `after` sessions later; arm_days = a stock kept (HOLD) at a Friday
    rebalance with earnings within the next arm_days calendar days, from that Friday through its reaction day. Inside it
    a holding whose close is at or below its highest close since it was bought - k x ATR(14) is sold in full at that close
    (gap_open: on the reaction day an open already below the stop sells at the open); its weight goes to the best stock
    the live rules would buy (same selection as WINNER: pure top-10 when sector_cap is 1.0 / max_pick_rank None),
    no buy within 5 days of earnings, and not a stock stopped out in its window. exit_to_top: on Mon-Thu, after the top-3 swaps, a holding ranked worse than the exit
    rank (30) is swapped for the best non-held stock in the top exit_to_top (same weight, earnings rule) and only sold to
    cash when none is left. Default "winner" = the pinned EXIT_TO_TOP (10); pass None for cash-until-Friday.
    Returns (raw weights, open-sale prices)."""
    W, args = be.WINNER, {**be.winner_rank_args(inp["regime"], REGIME_SCALE), **PIN, "sleeve": ()}   # pinned Oct 2 rules
    if exit_to_top == "winner":
        exit_to_top = EXIT_TO_TOP                         # pinned mid-week rules (MIDWEEK / EXIT_BELOW / EXIT_TO_TOP)
    score, elig, vol, tb = inp["scores"]["live"], inp["eligible"], inp["vol"], inp["scores"]["rs"]
    dates, cols = score.index, list(score.columns)
    arr = lambda x: x.reindex(index=dates, columns=cols).to_numpy(float)
    S, V, TB, C, A, O = arr(score), arr(vol), arr(tb), arr(inp["close"]), arr(inp["atr"]), arr(inp["open"])
    E = elig.reindex(index=dates, columns=cols).astype("boolean").fillna(False).to_numpy(bool)
    BB = arr(be.earnings_days_ahead(dates, cols, inp["earnings"], EARN_DAYS))   # not NaN = not bought
    mw, n, min_score = MIDWEEK, W["n"], W["min_score"]
    reb = inp["weekly"].reindex(dates).fillna(False).to_numpy(bool)
    chk = be.midweek_check_days(dates, mw["days"], inp["weekly"]).to_numpy(bool)
    name_pos, sectors = be._name_positions(cols), np.array([be.sector_mapping.symbol_sector.get(c, "Other") for c in cols])
    per_sector = max(1, int(np.floor(args["sector_cap"] * n)))
    win, react, reports = np.zeros((len(dates), len(cols)), bool), np.zeros((len(dates), len(cols)), bool), {}
    for j, day, r in earnings_events(dates, cols, inp["earnings"]):
        react[r, j] = True
        reports.setdefault(j, []).append((day, r))
        if after is not None:
            win[r:r + after + 1, j] = True
    out, opens = np.zeros((len(dates), len(cols))), np.full((len(dates), len(cols)), np.nan)
    cur, peak, armed = np.zeros(len(cols)), np.full(len(cols), np.nan), np.full(len(cols), -1)

    def ranked(t):
        ok = E[t] & ~np.isnan(S[t]) & ~np.isnan(V[t]) & (V[t] > 0) & (S[t] > min_score)
        return be.ranking_order(np.where(ok)[0], S[t], TB[t], name_pos)

    def stop_out(t, j):                                   # sold in full; not bought back until its window ends
        end = armed[j] + 1 if armed[j] >= t else (t + np.argmin(win[t:, j]) if not win[t:, j].all() else len(dates))
        BB[t:end, j], peak[j], armed[j], w = 0.0, np.nan, -1, cur[j]
        cur[j] = 0.0
        return w

    for t in range(len(dates)):
        freed = []
        if gap_open and t:                                # the reaction day opens below yesterday's stop: sold at the open
            inside = win[t] | (armed >= t)
            for j in np.where(react[t] & inside & (cur > 0) & (O[t] <= peak - k * A[t - 1]))[0]:
                opens[t, j] = O[t, j]
                freed.append(stop_out(t, j))
        if reb[t]:
            day, before = dates[[t]], cur.copy()
            cur = be.rank_targets(score.iloc[[t]], elig, vol, rebalance_days=pd.Series(True, index=day), tiebreak_w=tb,
                                  buy_block=pd.DataFrame(BB[[t]], index=day, columns=cols), start_holdings=cur.copy(),
                                  **args).iloc[0].to_numpy(float)
            freed = []                                    # the Friday selection already refilled
            if arm_days:                                  # kept at this rebalance, earnings within arm_days: armed
                for j in np.where((before > 0) & (cur > 0))[0]:
                    for day_, r in reports.get(j, []):
                        if dates[t] < day_ <= dates[t] + pd.Timedelta(days=arm_days):
                            armed[j] = max(armed[j], r)
        elif chk[t] and cur.sum() > 0:
            order = ranked(t)
            rank = {j: r + 1 for r, j in enumerate(order)}
            skip = {j for j in order[:mw["enter_top"]] if cur[j] == 0 and not np.isnan(BB[t, j])}
            be.midweek_swap_pairs(cur, order, rank, sectors, mw["enter_top"], mw["exit_below"],
                                  10 ** 6 if args["cap_soft"] else per_sector, skip=skip)
            skip_exit = {j for j in order[:max(exit_to_top, EXIT_BELOW)] if cur[j] == 0 and not np.isnan(BB[t, j])} if exit_to_top else set()
            be.midweek_exit_replacements(cur, order, rank, EXIT_BELOW, exit_to_top, skip=skip_exit)
            be.midweek_exit_sells(cur, rank, EXIT_BELOW)
        peak, armed = np.where(cur > 0, peak, np.nan), np.where(cur > 0, armed, -1)   # sold by the live rules: reset
        inside = ~np.isnan(peak) & (cur > 0) & (win[t] | (armed >= t))       # held before today, inside its window
        for j in np.where(inside & (C[t] <= np.fmax(peak, C[t]) - k * A[t]))[0]:
            freed.append(stop_out(t, j))
        for w in freed:                                   # refill each freed slot (its weight) like a live buy
            _pool = ranked(t) if args.get("max_pick_rank") is None else ranked(t)[:args["max_pick_rank"]]
            cands = [j for j in _pool if cur[j] == 0 and np.isnan(BB[t, j])]
            fits = [j for j in cands if sum(sectors[cur > 0] == sectors[j]) < per_sector] or (cands if args["cap_soft"] else [])
            if fits:
                cur[fits[0]] = w
        peak = np.where(cur > 0, np.fmax(peak, C[t]), np.nan)
        out[t] = cur
    return pd.DataFrame(out, index=dates, columns=cols), pd.DataFrame(opens, index=dates, columns=cols)

def atr_dip_weights(signal, priority, hold=10, n=10, room=None, taken=None, sell=None):
    """ATR dip buys: buy at the close of a signal day (1/n each, best priority first, at most `room` positions that day,
    default n), sell at the close `hold` sessions later (None = no fixed hold) or on a `sell` day. taken = stocks it may
    not hold that day (sold if held); with fewer rooms than positions the oldest are sold first."""
    S, P = signal.to_numpy(bool), np.nan_to_num(priority.reindex_like(signal).to_numpy(float), nan=-np.inf)
    room = np.full(len(S), n) if room is None else room
    tk = np.zeros(S.shape, bool) if taken is None else taken
    X = np.zeros(S.shape, bool) if sell is None else sell.reindex_like(signal).fillna(False).to_numpy(bool)
    out, held = np.zeros(S.shape), {}                     # column -> sessions held
    for t in range(len(S)):
        for j in list(held):
            held[j] += 1
            if (hold and held[j] >= hold) or tk[t, j] or X[t, j]:
                del held[j]
        while len(held) > room[t]:
            del held[max(held, key=held.get)]
        new = [j for j in np.argsort(-P[t], kind="stable") if S[t, j] and j not in held and not tk[t, j] and not X[t, j]]
        for j in new[:max(0, room[t] - len(held))]:
            held[j] = 0
        out[t, list(held)] = 1 / n
    return pd.DataFrame(out, index=signal.index, columns=signal.columns)

def strategy_inputs(sig, facts=None, earnings=None, bench=None, bars=None, sent_hist=None):
    """Everything the strategies rank on, as Date x Symbol frames, from saved data only: `sig` = signal_analysis.csv rows
    (SIG_COLS), `facts` = factor_history.csv (the daily snapshot of news sentiment and the company-report score; each day
    uses the latest snapshot on or before it), `bench` = benchmark_prices.csv (SPY, QQQ, sector ETFs), `bars` =
    forward_bars() (volume). "through" = the last day the bars cover (later days wait for the bars)."""
    sig = sig[sig["Symbol"].isin(sig.loc[sig["Strategy_Score"].notna(), "Symbol"].unique())]   # scored stocks (no QQQ)
    f = {col: _wide(sig, col) for col in SIG_COLS[2:] if col not in ("Regime_On", "final_trade")}
    dates, c, rs, tech = f["Close"].index, f["Close"], f["RS_Score"], f["Technical_Score"]
    live = (0.5 * tech + 0.5 * rs).where(f["Strategy_Score"].notna())   # the Oct 2 score (C6); live is RS only since Oct 13
    cols, eligible, earnings = c.columns, f["Strategy_Score"].notna(), be.load_earnings() if earnings is None else earnings
    snap = {}
    for col in ("SentimentScore", "Fundamental_Weight"):
        snap[col] = pd.DataFrame(index=dates, columns=cols, dtype=float)
        if facts is not None and len(facts):
            fa = facts.assign(bar_date=pd.to_datetime(facts["bar_date"])).sort_values("as_of")
            w = _wide(fa.drop_duplicates(["bar_date", "Symbol"], keep="last"), col, index="bar_date").reindex(columns=cols)
            snap[col] = w.reindex(w.index.union(dates)).ffill().reindex(dates)
    # Labeled article counts (Positive+Negative) from sentiment_history; each day uses the latest as_of on or before it.
    articles = pd.DataFrame(index=dates, columns=cols, dtype=float)
    if sent_hist is not None and len(sent_hist):
        sh = sent_hist.copy()
        sh["as_of"] = pd.to_datetime(sh["as_of"]).dt.normalize()
        sh["Articles"] = sh["Positive"].astype(float) + sh["Negative"].astype(float)
        aw = _wide(sh.drop_duplicates(["as_of", "Symbol"], keep="last"), "Articles", index="as_of").reindex(columns=cols)
        articles = aw.reindex(aw.index.union(dates)).ffill().reindex(dates)
        # Prefer sentiment_history's SentimentScore when present (same Friday run as article counts).
        sw = _wide(sh.drop_duplicates(["as_of", "Symbol"], keep="last"), "SentimentScore", index="as_of").reindex(columns=cols)
        sw = sw.reindex(sw.index.union(dates)).ffill().reindex(dates)
        snap["SentimentScore"] = sw.combine_first(snap["SentimentScore"])
    b = pd.DataFrame(index=dates) if bench is None else \
        bench.assign(Date=pd.to_datetime(bench["Date"])).set_index("Date").sort_index()
    b = b.reindex(b.index.union(dates)).ffill().reindex(dates)
    etf_of = {s: be.sector_mapping.sector_etf_for(s) for s in cols}
    by_etf = lambda x: pd.DataFrame({s: x[etf_of[s]] if etf_of[s] in x else np.nan for s in cols}, index=dates)
    bx = bar_features(forward_bars() if bars is None else bars, dates, cols)
    quant, vol, up = quant_score(f, bx["vwap_ratio"]), be.volatility(c), c > f["ma_200"]
    regime = sig.groupby("Date")["Regime_On"].first().reindex(dates).fillna(0).astype(bool)   # the paper lines' QQQ filter
    weekly = be.weekly_rebalance_days(dates, live=True)
    ret = lambda n: c / c.shift(n) - 1
    rs_w = lambda w: (be.relative_strength(pd.concat([c, b], axis=1), list(cols), eligible_w=eligible, windows=w)
                      if "SPY" in b else rs)                            # RS over other windows (the decision-day closes)
    calm = vol.le(vol.where(eligible).median(axis=1), axis=0)
    mom_12_1, etf_3m = (c.shift(21) / c.shift(252) - 1) * 100, by_etf(b / b.shift(63) - 1)
    # the dashboard's 1-year sector return (sector_table): equal-weight mean of tradable stocks, close vs the last close a year back
    sect = pd.Series({x: be.sector_mapping.symbol_sector.get(x) for x in cols})
    y1 = be.window_returns(c[[x for x in cols if x in be.sector_mapping.tradable_symbols]], pd.DateOffset(years=1))
    top2 = y1.T.groupby(sect).mean().T.rank(axis=1, ascending=False, method="first").le(2)      # Date x sector
    hot2 = top2.reindex(columns=sect.to_numpy(), fill_value=False).set_axis(cols, axis=1).astype(bool)
    ma20 = c / c.rolling(20).mean()
    stretched = ma20.gt(1.08)                   # Nov 4: close more than 8% over its 20-day average (the comparison lines)
    stretched_live20 = ma20.gt(1.15)            # pinned: Nov 4 - Nov 30, 2026 live stretch (>15% over 20-day average)
    stretched_live10 = (c / c.rolling(10).mean()).gt(1.15)  # pinned: Dec 4 - Dec 17 live stretch (>15% over 10-day average)
    # current live paper line (LIVE_CFG_DEC18): follows WINNER so stretch edits stay aligned with the account
    stretched_live = (c / c.rolling(int(be.WINNER.get("stretch_ma", 10))).mean()).gt(1 + float(be.WINNER.get("stretch_max", 0.15)))
    scores = {
        "live": live,
        # "now" stays the old pipeline low-vol score so paper lines that still read it do not jump to live RS
        # when Strategy_Score in signal_analysis.csv becomes the live short-term RS.
        "now": (1 / vol).where(up), "tech": tech, "rs": rs, "rs_short": rs_w((10, 21, 63)),
        "rs_short_63": rs_w((10, 21, 63, 63)),                        # Nov 4: 63-day weighted double (1:1:2)
        "rs_short_cool": rs_w((10, 21, 63)).where(~stretched, -1.0),   # Nov 4: skip >8% over 20d avg
        "rs_short_cold": rs_w((10, 21, 63)).where(~hot2 | c.isna(), -1.0),   # Nov 4: skip the 2 best 1-year sectors
        "rs_long": rs_w((63, 126, 252)),
        "tech30": 0.3 * tech + 0.7 * rs, "rs_calm": rs.where(calm | rs.isna(), -1.0),   # -1: not picked, sleeve kept
        "quant": quant - 50,                                  # > 0 = Quant Score above 50 (the copy's min score)
        "quant_rs": 100 * (0.5 * _pct(quant) + 0.5 * _pct(rs)),
        "sentiment": (100 * (0.8 * _pct(live) + 0.2 * _pct(snap["SentimentScore"].fillna(0.0)))).where(live > 0),
        "fundamental": snap["Fundamental_Weight"],
        "mom_6": ret(126) * 100,
        "low_vol": (1 / vol).where(up),
        "dual": (ret(252) * 100).where(regime, axis=0),
        "mom_risk": ret(126) / (c.pct_change(fill_method=None).rolling(126).std() * np.sqrt(126)),
        "high_200": c / c.rolling(200).max(),          # 1 = the close is the highest close of the last 200 sessions
        "quality_mom": (100 * (0.5 * _pct(snap["Fundamental_Weight"]) + 0.5 * _pct(mom_12_1))),
        "drift": earnings_drift(c, b["SPY"] if "SPY" in b else pd.Series(1.0, index=dates), earnings),
        "sector_rot": live.where(etf_3m.rank(axis=1, method="dense", ascending=False).le(3)),   # top 3 ETF returns
    }
    # Legacy combined_signal (Stock Analysis Legacy/main_signal_analysis.ipynb): missing news / fundamentals = that day's mean
    fill = lambda x: x.T.fillna(x.mean(axis=1)).T.fillna(0.0)
    legacy = (0.60 * tech + 0.25 * fill(snap["Fundamental_Weight"]).clip(-10, 10) * 10
              + 0.10 * (by_etf(b / b.shift(4) - 1) * 300).clip(-30, 30) / 30 * 100
              + 0.05 * fill(snap["SentimentScore"]).clip(-10, 10) * 10)
    held = legacy.gt(20).astype(float).where(legacy.gt(20) | legacy.lt(-25)).ffill().fillna(0.0).where(eligible, 0.0)
    atr = bx["atr_ratio"] * c
    after_earn = np.zeros(c.shape, bool)                  # the reaction day + 10 sessions after each report
    for j, _, r in earnings_events(dates, cols, earnings):
        after_earn[r:r + 11, j] = True
    ranked = live.where(eligible & (live > 0)).rank(axis=1, ascending=False, method="first")
    top30, top10 = ranked <= 30, ranked <= 10
    dip = c <= c.rolling(20).max() - 3 * atr                            # 3x ATR(14) below the 20-day high close
    dip_a, dip_10 = dip & top30, dip & top10                            # sell-on-signal stays top 30; the named dip buy is top 10
    dip_b = dip_a & ~after_earn
    sell_now = _wide(sig, "final_trade").reindex(index=dates, columns=cols).eq("SELL") | ~top30   # SELL or rank worse than 30
    soon = be.earnings_days_ahead(dates, list(cols), earnings, EARN_DAYS).notna()
    n = eligible.sum(axis=1)
    weights = {"atr_dip": atr_dip_weights(dip_10, live), "atr_dip_ex_earn": atr_dip_weights(dip_b, live),
               "atr_dip_signal": atr_dip_weights(dip_a, live, hold=None, sell=sell_now),"legacy": held.div(n, axis=0),
               "dip": dip_weights(c, f["ma_50"], eligible),
               "trend": _carry(((f["ma_50"] > f["ma_200"]) & eligible).astype(float).div(n, axis=0), weekly)}
    have = bx["vwap_ratio"].notna().any(axis=1)
    qqq = b["QQQ"] if "QQQ" in b else pd.Series(np.nan, index=dates)
    # bottom-45 news universe (reconstructed): same order as run_all.news_order on the live RS/score blend
    bottom45 = bottom_news_mask(live.where(eligible), n=45)
    return {"close": c.ffill(), "stretched": stretched, "stretched_live": stretched_live,
            "stretched_live10": stretched_live10, "stretched_live20": stretched_live20,
            "scores": scores, "weights": weights, "eligible": eligible, "vol": vol, "regime": regime,
            "bench": b, "up": up, "ma200": f["ma_200"], "ma10": f["ma_10"], "ma30": f["ma_30"], "ma50": f["ma_50"],
            "qqq50": (qqq > qqq.rolling(50).mean()).reindex(dates).fillna(False),
            "weekly": weekly, "live_cal": be.winner_rebalance_days(dates, live=True), "earnings": earnings, "atr": atr,
            "open": bx["open_ratio"] * c,
            "soon": soon.reindex(index=dates, columns=cols, fill_value=False),          # earnings within 5 days (E5)
            "monthly": pd.Series([be.next_sessions(d, 1)[0].month != d.month for d in dates], index=dates),
            "through": have[have].index.max() if have.any() else pd.Timestamp(0),
            "sentiment": snap["SentimentScore"], "sentiment_articles": articles, "bottom45": bottom45}

def worst_sector_weights(c, score, eligible, look, tp=0.10, stop=0.03, n=10, k=3, start=None):
    """Worst sectors (Chirag, Oct 21, 2026): each close, the k sectors with the lowest mean stock return over `look` sessions;
    free slots (1/n each, at most n) buy their best `score` stocks not held. Exit at a close +tp / -stop from the entry close;
    a stock sold that day is not bought back the same day. Entries only from `start`."""
    sect = pd.Series({x: be.sector_mapping.symbol_sector.get(x, "Other") for x in c.columns})
    ret = (c / c.shift(look) - 1).T.groupby(sect).mean().T          # Date x sector
    C, S = c.to_numpy(float), score.reindex_like(c).to_numpy(float)
    E = eligible.reindex_like(c).fillna(False).to_numpy(bool)
    out, held = np.zeros(C.shape), {}
    t0 = int(np.searchsorted(c.index.values, np.datetime64(pd.Timestamp(start)))) if start is not None else 0
    for t in range(len(C)):
        sold = set()
        for j in list(held):
            if C[t, j] >= held[j] * (1 + tp) or C[t, j] <= held[j] * (1 - stop):
                del held[j]
                sold.add(j)
        r = ret.iloc[t].dropna()
        if t >= t0 and len(held) < n and len(r):
            inside = sect.isin(r.nsmallest(k).index).to_numpy()
            ok = [j for j in np.argsort(-np.nan_to_num(S[t], nan=-np.inf), kind="stable")
                  if inside[j] and E[t, j] and np.isfinite(S[t, j]) and j not in held and j not in sold]
            for j in ok[:n - len(held)]:
                held[j] = C[t, j]
        out[t, list(held)] = 1 / n
    return pd.DataFrame(out, index=c.index, columns=c.columns)


def bottom_news_mask(score, n=45):
    """Date x Symbol True for the n worst buyable names by the same order as run_all.news_order / news_symbols bottom-45:
    positive scores first (highest first), then score <= 0 (higher first). Matches NEWS_BOTTOM=45."""
    S = score.to_numpy(float)
    out = np.zeros(S.shape, bool)
    for t in range(len(S)):
        idx = [j for j in range(S.shape[1]) if np.isfinite(S[t, j])]
        pos = sorted([j for j in idx if S[t, j] > 0], key=lambda j: -S[t, j])
        rest = sorted([j for j in idx if S[t, j] <= 0], key=lambda j: -S[t, j])
        for j in (pos + rest)[-n:]:
            out[t, j] = True
    return pd.DataFrame(out, index=score.index, columns=score.columns)

def worst_news_weights(c, sentiment, articles, bottom, eligible, weekly, n=10, min_articles=5, start=None):
    """Worst news sentiment (Chirag, Nov 5, 2026): each Friday, the n most-negative SentimentScore stocks among the
    bottom-45 news universe with at least `min_articles` labeled articles and SentimentScore < 0; 1/n each (cash if
    fewer). Holdings stay put until the next Friday. Entries only from `start`."""
    Sent = sentiment.reindex_like(c).to_numpy(float)
    Art = articles.reindex_like(c).to_numpy(float)
    Bot = bottom.reindex_like(c).fillna(False).to_numpy(bool)
    E = eligible.reindex_like(c).fillna(False).to_numpy(bool)
    reb = weekly.reindex(c.index).fillna(False).to_numpy(bool)
    out, held = np.zeros(c.shape, float), []
    t0 = int(np.searchsorted(c.index.values, np.datetime64(pd.Timestamp(start)))) if start is not None else 0
    for t in range(len(c)):
        if t >= t0 and reb[t]:
            ok = [j for j in range(c.shape[1])
                  if E[t, j] and Bot[t, j] and np.isfinite(Sent[t, j]) and np.isfinite(Art[t, j])
                  and Art[t, j] >= min_articles and Sent[t, j] < 0]
            ok.sort(key=lambda j: (Sent[t, j], j))          # most negative first
            held = ok[:n]
        if held:
            out[t, held] = 1 / n
    return pd.DataFrame(out, index=c.index, columns=c.columns)

def _mblock(inp):
    """Date x Symbol True while a live manual buy block is on (manual_trade.load_blocks: from its day until the release)."""
    import manual_trade as mt
    c = inp["close"]
    m = pd.DataFrame(False, index=c.index, columns=c.columns)
    for sym, e in mt.load_blocks().items():
        if sym in m:
            on = pd.Series(c.index >= pd.Timestamp(e["added"]).normalize(), index=c.index)
            if e.get("block_until_price") is not None:
                on &= ~(on & c[sym].le(e["block_until_price"])).cummax()
            m[sym] = on.to_numpy()
    return m

def _dnb(inp):
    """Date x Symbol True for sector_mapping.do_not_buy (skipped by every paper strategy from Oct 19, 2026)."""
    c = inp["close"]
    return pd.DataFrame(np.broadcast_to(c.columns.isin(be.sector_mapping.do_not_buy), c.shape), index=c.index, columns=c.columns)

def strategy_targets(cfg, inp):
    """Daily live target weights of one STRATEGIES entry (Date x Symbol). Ranked ones go through the engine's own selection
    code (be.winner_targets): only overrides are passed, WINNER itself is never changed. A "stop" strategy also leaves its
    open-sale prices in inp["open_sells"][name]."""
    if cfg.get("blend"):                               # two independent halves: the average of their target weights
        a, b = (strategy_targets(next(c for c in STRATEGIES if c["name"] == n), inp) for n in cfg["blend"])
        cols = a.columns.union(b.columns)
        return 0.5 * a.reindex(columns=cols, fill_value=0.0) + 0.5 * b.reindex(columns=cols, fill_value=0.0)
    if cfg.get("combo"):                               # forward_combos line: the simulated end-of-day weights
        w = combo_weights(cfg, inp)
        if cfg["name"].startswith("Live") or cfg["name"] == LIVE:      # the live account's rules: as they are
            return w
        return w.mask(_dnb(inp).reindex(index=w.index, columns=w.columns, fill_value=False), 0.0)
    if cfg.get("event"):                             # event lines (Oct 19): only their entries / exits trade
        en, ex = event_signals(inp, cfg["event"]["kind"])
        tgt = event_slot_weights(inp["close"], en, ex, inp["eligible"] & ~_dnb(inp), inp["vol"], tp=cfg["event"].get("tp"),
                                 stop=cfg["event"].get("stop"), max_days=cfg["event"].get("days"), start=be.FORWARD_START)
    elif cfg.get("worst"):                             # worst sector lines (Oct 21): only entries / exits trade
        tgt = worst_sector_weights(inp["close"], inp["scores"]["now"], inp["eligible"] & ~_dnb(inp) & ~_mblock(inp),
                                   start=be.FORWARD_START, **cfg["worst"])
    elif cfg.get("news"):                              # worst news sentiment (Nov 5): Friday-only, bottom-45 universe
        tgt = worst_news_weights(inp["close"], inp["sentiment"], inp["sentiment_articles"], inp["bottom45"],
                                 inp["eligible"] & ~_dnb(inp) & ~_mblock(inp), inp["weekly"],
                                 start=be.FORWARD_START, **cfg["news"])
    elif cfg.get("b200"):                              # 200-day breakout family (no calendar: only entries / exits trade)
        tgt = breakout200_weights(inp["close"], inp["ma200"], inp["eligible"] & ~_dnb(inp), inp["vol"], start=be.FORWARD_START, **cfg["b200"])
    elif cfg.get("weights"):
        tgt = inp["weights"][cfg["weights"]]
    elif cfg.get("stop") or cfg.get("replay"):          # the live rules replayed day by day + a stop / a mid-week change
        tgt, inp.setdefault("open_sells", {})[cfg["name"]] = atr_stop_targets(
            inp, **STOPS.get(cfg.get("stop"), {"k": np.inf}), **cfg.get("replay", {}))
    else:
        cal, tb = cfg.get("calendar", "mwf"), cfg.get("tiebreak", "rs")
        below, top = cfg.get("exit", (EXIT_BELOW, EXIT_TO_TOP))
        sleeve = list(be.sector_mapping.defensive) if cfg.get("sleeve") else ()     # C6 rules: no sleeve
        rk = cfg.get("regime", "regime")                       # None: no QQQ filter (the live line)
        reg = inp[rk] if rk else None
        tgt, _ = be.winner_targets(inp["scores"][cfg.get("score", "live")], inp["eligible"], inp["vol"],
                                   reg, inp["weekly" if cal == "mwf" else cal],
                                   tiebreak_w=inp["scores"].get(tb), midweek=cfg.get("midweek", MIDWEEK) if cal == "mwf" else False,
                                   selection={**PIN, "regime": reg, "regime_scale": REGIME_SCALE if reg is not None else None,
                                              **(cfg.get("select") or {}), "sleeve": sleeve},
                                   earnings_block_days=cfg.get("earnings", EARN_DAYS), earnings=inp["earnings"],
                                   exit_all_below=below, exit_to_top=top,
                                   never_buy=be.sector_mapping.do_not_buy if cfg.get("never_buy") else ())
    tgt = tgt.mask(_dnb(inp).reindex(index=tgt.index, columns=tgt.columns, fill_value=False), 0.0)   # its weight: cash
    w = be.live_weights(tgt).reindex(columns=inp["close"].columns).fillna(0.0)
    if cfg.get("cool_buys"):
        sel = {**PIN, **(cfg.get("select") or {})}
        soon = inp.get("soon") if cfg.get("earnings", EARN_DAYS) is not None else None
        w = cool_buys(w, inp["scores"][cfg["score"]], inp["eligible"] & ~_dnb(inp), inp[cfg.get("stretch", "stretched")], inp["weekly"],
                      held=inp.get("held"), n_picks=int(sel.get("n") or 10),
                      sector_cap=float(sel.get("sector_cap") if sel.get("sector_cap") is not None else 0.4),
                      soon=soon, close=inp.get("close"), max_rank=20)
        return score_weights(w, inp["scores"][cfg["score"]]) if cfg.get("score_weight") else w
    if not cfg.get("tpsl"):
        return w
    ref = dict(score=inp["scores"][cfg["score"]], ok=inp["eligible"] & ~_dnb(inp)) if cfg.get("refill") else {}
    return tpsl_weights(w, inp["close"], inp["weekly"], *cfg["tpsl"], **ref)

def score_weights(w, score, max_weight=None):
    """The same names and total weight per day, split in proportion to score + 101 (scores are -100..100) as of each
    change of the book (a rebalance); held unchanged in between. Each name is then capped at max_weight (live 15%);
    the excess stays cash."""
    W, S = w.to_numpy(float).copy(), score.reindex_like(w).to_numpy(float)
    cap = float(max_weight if max_weight is not None else be.MAX_WEIGHT)
    for t in range(len(W)):
        on = W[t] > 0
        if t and np.array_equal(on, W[t - 1] > 0) and np.allclose(W[t], w.iloc[t - 1].to_numpy()):
            W[t] = W[t - 1]; continue
        if on.any():
            x = np.nan_to_num(S[t, on], nan=0.0) + 101
            W[t, on] = W[t, on].sum() * x / x.sum()
        W[t] = np.minimum(W[t], cap)
    return pd.DataFrame(W, index=w.index, columns=w.columns)

def cool_buys(w, score, ok, stretched, weekly, held=None, n_picks=10, sector_cap=0.4, soon=None,
              close=None, max_rank=20, max_weight=None):
    """Rebalance days (including the first): rebuild the book with sleeves.finalize_book so the forward-test live line
    matches live sizing (rank-20 new buys, sector cap on swapped-in slots, 15% weight cap, drop unheld starting picks
    worse than rank 20). A held name (previous day's book, plus `held` on the last day — live: the ledger) is kept even
    if stretched or ranked worse than max_rank. Live then does not top up a held stretched name (half_plan / update_strategies);
    leftover target weight stays cash. Other days keep the last rebalance's book."""
    import sleeves
    W = w.to_numpy(float).copy()
    cols = list(w.columns)
    S = score.reindex_like(w).to_numpy(float)
    E = ok.reindex_like(w).fillna(False).to_numpy(bool)
    X = stretched.reindex_like(w).fillna(False).to_numpy(bool)
    reb = weekly.reindex(w.index).fillna(False).to_numpy(bool)
    soon_a = soon.reindex_like(w).fillna(False).to_numpy(bool) if soon is not None else np.zeros(W.shape, bool)
    C = close.reindex_like(w).to_numpy(float) if close is not None else np.ones(W.shape)
    for t in range(len(W)):
        if not reb[t]:
            continue
        if float(np.nansum(W[t])) <= 0 and not (t == len(W) - 1 and held):
            continue
        order = np.argsort(-np.nan_to_num(S[t], nan=-np.inf), kind="stable")
        rank_of, k = {}, 1
        for j in order:
            if S[t, j] > 0 and E[t, j]:
                rank_of[cols[j]] = k
                k += 1
        start = [cols[j] for j in np.flatnonzero(W[t] > 0)]
        prev_held = [cols[j] for j in np.flatnonzero(W[t - 1] > 0)] if t else []
        if t == len(W) - 1 and held:
            prev_held = list(set(prev_held) | set(held))
        stretched_set = {cols[j] for j in np.flatnonzero(X[t])}
        soon_set = {cols[j] for j in np.flatnonzero(soon_a[t])}
        priced = {cols[j] for j in range(len(cols)) if np.isfinite(C[t, j]) and C[t, j] > 0}
        invested = float(np.nansum(W[t]))
        book = sleeves.finalize_book(start, prev_held, rank_of, {}, stretched_set, soon_set, priced,
                                     n_picks, invested, max_rank=max_rank, sector_cap=sector_cap,
                                     max_weight=max_weight, quiet=True)
        row = np.zeros(W.shape[1])
        for s, wt in book.items():
            row[w.columns.get_loc(s)] = wt
        W[t] = row
        k = t + 1
        while k < len(W) and not reb[k]:
            W[k] = row
            k += 1
    return pd.DataFrame(W, index=w.index, columns=w.columns)

def tpsl_weights(w, c, weekly, tp, stop, score=None, ok=None):
    """A close +tp / -stop from the entry close sells the holding (closes only); it is not bought back before the next
    rebalance day (weekly). Its cash waits for that day, or (score / ok given: refill) each exit buys its own next-best
    eligible stock not held, at the sold weight, at the next close (score > 0). Entries count from be.FORWARD_START."""
    W, C = w.to_numpy(float), c.reindex_like(w).to_numpy(float)
    reb = weekly.reindex(w.index).fillna(False).to_numpy(bool)
    S = score.reindex_like(w).to_numpy(float) if score is not None else None
    E = ok.reindex_like(w).fillna(False).to_numpy(bool) if ok is not None else None
    out, entry, extra, cash = np.zeros_like(W), {}, {}, []
    sold = set()
    for t in range(int(np.searchsorted(w.index.values, np.datetime64(pd.Timestamp(be.FORWARD_START)))), len(W)):
        if reb[t]:
            sold.clear(); extra.clear(); cash = []
        pos = {j: W[t, j] for j in np.flatnonzero(W[t] > 0) if j not in sold} | extra
        if S is not None and cash:                        # refill: each of yesterday's exits -> its own next-best stock
            best = [j for j in np.argsort(-np.nan_to_num(S[t], nan=-np.inf), kind="stable")
                    if S[t, j] > 0 and E[t, j] and j not in pos and j not in sold]
            for j, x in zip(best, cash):
                pos[j] = extra[j] = x
            cash = []
        for j in list(entry):
            if j not in pos:
                del entry[j]
        for j, x in list(pos.items()):
            e = entry.setdefault(j, C[t, j])
            if C[t, j] >= e * (1 + tp) or C[t, j] <= e * (1 - stop):
                del pos[j], entry[j]; extra.pop(j, None); sold.add(j); cash.append(x)
        out[t, list(pos)] = list(pos.values())
    return pd.DataFrame(out, index=w.index, columns=w.columns)

def combo_weights(cfg, inp, through=None):
    """Date x Symbol end-of-day weights of a forward_combos line (0 before its start)."""
    import forward_combos as fc
    c = cfg["combo"]
    sim = fc.simulate(inp, tuple(c["legs"]), c.get("start") or be.FORWARD_START, through=through)
    _, h = fc.line_rows(cfg["name"], sim, c.get("which", "total"))
    w = pd.DataFrame(0.0, index=inp["close"].index, columns=inp["close"].columns)
    if h:
        hp = pd.DataFrame(h).pivot_table(index="Date", columns="Symbol", values="Weight", aggfunc="sum")
        w.loc[hp.index, hp.columns.intersection(w.columns)] = hp[hp.columns.intersection(w.columns)].fillna(0.0)
    return w

def rebalance_days(cfg, inp):
    """Days on which every holding is brought back to its target (unless within 1 point of it), like the live Friday
    rebalance: the strategy's calendar (Fridays / month ends); the trend rule on Fridays; the dip and threshold rules
    never (only the names they buy or sell trade). None when the inputs carry no calendar."""
    if cfg.get("b200") or cfg.get("event"):                # breakouts / event lines: only their entries / exits trade (10% at entry)
        return None
    if cfg.get("news"):                                    # Friday-only news sentiment book
        return inp.get("weekly")
    key = {"trend": "weekly"}.get(cfg["weights"]) if cfg.get("weights") else \
        {"mwf": "weekly"}.get(cfg.get("calendar", "mwf"), cfg.get("calendar"))
    return inp.get(key) if key else None

def update_strategies(sig=None, facts=None, earnings=None, bench=None, bars=None, path=STRATEGIES_CSV,
                      hold_path=HOLDINGS_CSV, start=None):
    """Add every trading day after each strategy's last saved day (the first one: the start close, value 1.0 after its
    buys), up to the last day the volume bars cover. Saved days are never redone. Returns the number of rows added."""
    start = be.FORWARD_START if start is None else start
    sig = _read(SIGNAL_CSV, usecols=SIG_COLS, parse_dates=["Date"]) if sig is None else sig
    facts = _read(FACTOR_CSV) if facts is None else facts
    bench = _read(BENCH_CSV) if bench is None else bench
    sent_hist = _read(SENT_HIST_CSV) if db.exists(SENT_HIST_CSV) else None
    inp = strategy_inputs(sig, facts, earnings, bench, bars, sent_hist=sent_hist)
    close = inp["close"]
    days = close.index[close.index >= pd.Timestamp(start)]
    if inp.get("through") is not None and len(days) and days[-1] > inp["through"]:
        print(f"waiting for volume bars after {inp['through']:%b %-d} (days after it are added on a later run)")
        days = days[days <= inp["through"]]
    old = _read(path, parse_dates=["Date"])
    old_h = _read(hold_path, parse_dates=["Date"])
    rows, hold = [], []
    for cfg in sorted(STRATEGIES, key=lambda c: bool(c.get("blend"))):   # blends after the lines they average
        name = cfg["name"]
        mine = old[old["Strategy"] == name] if old is not None else pd.DataFrame(columns=["Date"])
        last = mine["Date"].max() if len(mine) else None
        todo = days if last is None else days[days > last]
        if not len(todo):
            continue
        if cfg.get("blend"):                                  # 50/50 of two lines, each from its own 1.0 start
            parts = []
            for n in cfg["blend"]:
                v = pd.DataFrame([r for r in rows if r["Strategy"] == n], columns=["Date", "Strategy", "Value", "Cash"])
                if old is not None:
                    v = concat_rows([old[old["Strategy"] == n][["Date", "Strategy", "Value", "Cash"]], v])
                v = v.assign(Date=pd.to_datetime(v["Date"])).drop_duplicates("Date", keep="last").set_index("Date").sort_index()
                hh = pd.DataFrame([r for r in hold if r["Strategy"] == n], columns=["Date", "Strategy", "Symbol", "Weight", "Shares", "Price"])
                if old_h is not None:
                    hh = concat_rows([old_h[old_h["Strategy"] == n], hh])
                hh = hh.assign(Date=pd.to_datetime(hh["Date"])).drop_duplicates(["Date", "Symbol"], keep="last")
                parts.append((v.loc[v.index >= pd.Timestamp(start)], hh))
            # Equal 50/50 of two dollar accounts (each already starts at START_CASH).
            for d in todo:
                if not all(d in v.index for v, _ in parts):
                    continue
                rows.append({"Date": d, "Strategy": name,
                             "Value": sum(0.5 * float(v.at[d, "Value"]) for v, _ in parts),
                             "Cash": sum(0.5 * float(v.at[d, "Cash"]) for v, _ in parts)})
                hd = {}
                for _, hh in parts:
                    for r in hh[hh["Date"] == d].itertuples():
                        w0, s0, c0, _p = hd.get(r.Symbol, (0.0, 0.0, 0.0, r.Price))
                        cost = float(getattr(r, "Cost", r.Shares * r.Price))
                        hd[r.Symbol] = (w0 + 0.5 * r.Weight, s0 + 0.5 * r.Shares, c0 + 0.5 * cost, r.Price)
                hold += [{"Date": d, "Strategy": name, "Symbol": k, "Weight": w_, "Shares": s_, "Price": p_,
                          "Cost": c_, "PnL_$": s_ * p_ - c_}
                         for k, (w_, s_, c_, p_) in hd.items()]
            continue
        if cfg.get("combo"):                                  # forward_combos: replayed from its start, new days appended
            import forward_combos as fc
            c = cfg["combo"]
            sim = fc.simulate(inp, tuple(c["legs"]), c.get("start") or start, through=todo[-1])
            r, h_ = fc.line_rows(name, sim, c.get("which", "total"), normalize=True)  # 1.0 after first buys
            keep = set(todo)
            for x in r:
                if x["Date"] not in keep:
                    continue
                x = {**x, "Value": float(x["Value"]) * START_CASH, "Cash": float(x["Cash"]) * START_CASH}
                rows.append(x)
            for x in h_:
                if x["Date"] not in keep:
                    continue
                sh = float(x["Shares"]) * START_CASH
                px = float(x["Price"])
                hold.append({**x, "Shares": sh, "Cost": sh * px, "PnL_$": 0.0})
            continue
        h = pd.DataFrame(columns=["Symbol", "Weight", "Shares", "Price"])
        if last is not None and old_h is not None:
            h = old_h[(old_h["Strategy"] == name) & (old_h["Date"] == last)]
        h = h.set_index("Symbol")
        cols = close.columns.union(h.index)
        zero = pd.Series(0.0, index=cols)
        cash, shares, prev, last_px = START_CASH, zero, None, h["Price"].reindex(cols).astype(float)
        basis = zero.copy()                                   # dollar cost of current shares (for per-stock P&L)
        if last is not None:                                  # resume from the last saved day (no rows = all cash)
            cash = float(mine.loc[mine["Date"] == last, "Cash"].iloc[0])
            shares, prev = zero.add(h["Shares"], fill_value=0.0), zero.add(h["Weight"], fill_value=0.0)
            if "Cost" in h.columns:
                basis = zero.add(h["Cost"], fill_value=0.0)
            else:
                basis = (shares * last_px).fillna(0.0)         # legacy unit-scale rows: approximate cost at last price
        w = strategy_targets(cfg, inp).reindex(columns=cols).fillna(0.0)
        opens = inp.get("open_sells", {}).get(name, pd.DataFrame()).reindex(index=todo, columns=cols)
        full = rebalance_days(cfg, inp)
        if last is not None and last in w.index:
            # Trade only on a NEW decision: compare today's target with the target recomputed for the last saved day, not
            # with the saved one. A later pipeline run can rewrite past scores/weights (a live rule change, a data fix);
            # that must not make a strategy trade on a day with no decision of its own - the saved holdings stay until a
            # target really changes or the next rebalance (like the live account). Rules with no calendar (dip /
            # threshold) sell a saved holding they no longer target, since no rebalance would ever clear it.
            # Names whose saved holding disagrees with the recomputed target are re-decided on the next day (Oct 26,
            # 2026 fix: a rule change on Oct 21 put new names in the recomputed last-day target, so they never
            # showed as "changed" and were never bought; their cash sat idle). Applies to the rules that decide
            # names day by day (no calendar: dip / event / breakout lines; "mwf" ranked lines with Mon-Thu checks).
            # Weekly- and monthly-only lines keep their holdings until their own rebalance day, as their rule says.
            # Weekly- and monthly-only lines keep their holdings until their own rebalance day (simulations:
            # do not change their calendars for no-idle-cash; idle cash is reported on the dashboard).
            daily = full is None or (cfg.get("calendar", "mwf") == "mwf" and not cfg.get("weights"))
            missed = ((shares > 0) != (w.loc[last] > 0)) if daily else pd.Series(False, index=cols)
            prev = w.loc[last].where(~missed, np.nan)
        full = pd.Series(False, index=todo) if full is None else full.reindex(todo, fill_value=False).astype(bool)
        soon = inp.get("soon") if not cfg.get("weights") and cfg.get("earnings", "winner") is not None else None
        soon = (pd.DataFrame(False, index=todo, columns=cols) if soon is None else
                soon.reindex(index=todo, columns=cols, fill_value=False).astype(bool))   # live: held, earnings soon: not topped up
        stretch_flag = None
        if cfg.get("cool_buys"):
            sk = cfg.get("stretch", "stretched")
            if sk in inp:
                stretch_flag = inp[sk].reindex(index=todo, columns=cols, fill_value=False).fillna(False).astype(bool)
        for d in todo:
            px = close.loc[d].reindex(cols).fillna(last_px)  # a stock gone from the list keeps its last saved price
            at_open = opens.loc[d][(shares > 0) & opens.loc[d].notna()]
            cash += (shares[at_open.index] * at_open * (1 - be.COST)).sum()   # stop sales at the open (0.1% cost)
            if len(at_open):
                basis = basis.where(~basis.index.isin(at_open.index), 0.0)
            shares = shares.where(~shares.index.isin(at_open.index), 0.0)
            value = cash + (shares * px).sum()
            wd = w.loc[d]
            changed = ~np.isclose(wd, zero if prev is None else prev, rtol=0, atol=1e-12)
            if changed.any() or full[d]:   # like live: the names whose target changed (all of them on a rebalance day)
                held_w = shares * px / value if value > 0 else zero
                in_band = (wd > 0) & (shares > 0) & ((held_w - wd).abs() <= BAND)   # held and within 1 point: left alone
                no_topup = soon.loc[d] & (shares > 0) & (wd > held_w)               # earnings soon: not bought up
                if stretch_flag is not None:
                    no_topup = no_topup | (stretch_flag.loc[d] & (shares > 0) & (wd > held_w))  # held stretched: not topped up
                move = (changed | (full[d] & ((wd > 0) | (shares > 0)))) & ~in_band & ~no_topup
                for m in (move, move | (in_band & (held_w > wd))):  # no cash for the buys: band holds above target trimmed
                    cost = 0.0
                    for _ in range(6):        # 0.1% of the dollars actually traded (the buys are sized after the cost)
                        cost = be.COST * (wd * (value - cost) - shares * px).where(m, 0.0).abs().sum()
                    new = shares.where(~m, (wd * (value - cost) / px.where(px > 0)).fillna(0.0))
                    if value - cost - (new * px).sum() >= -1e-12:
                        break
                gap = value - cost - (new * px).sum()
                if gap < -1e-12:              # still short of cash: the buys shrink to fit (like live: no margin)
                    up = (new - shares).clip(lower=0)
                    new = new - up * min(1.0, -gap / ((1 + be.COST) * float((up * px).sum())))
                    cost = be.COST * float(((new - shares) * px).abs().sum())
                # Average-cost basis: buys add dollars; sells cut basis by the sold fraction.
                delta = new - shares
                buy = delta.clip(lower=0)
                sold_frac = ((-delta).clip(lower=0) / shares.where(shares > 0)).fillna(0.0).clip(upper=1.0)
                basis = basis * (1.0 - sold_frac) + buy * px
                value, shares = value - cost, new
                cash, prev = value - (shares * px).sum(), wd
            if last is None and d == todo[0]:                 # START_CASH at the start close, after its buys
                scale = START_CASH / value
                shares, cash, basis, value = shares * scale, cash * scale, basis * scale, START_CASH
            last_px = px
            rows.append({"Date": d, "Strategy": name, "Value": value, "Cash": cash})
            on = (wd > 0) | (shares > 0)
            hold += [{"Date": d, "Strategy": name, "Symbol": s, "Weight": float(wd[s]), "Shares": float(shares[s]),
                      "Price": float(px[s]), "Cost": float(basis[s]),
                      "PnL_$": float(shares[s] * px[s] - basis[s])}
                     for s in cols[on.to_numpy()]]
    if rows:
        for p, new, prior, cols_ in ((path, rows, old, ["Date", "Strategy", "Value", "Cash"]),
                                     (hold_path, hold, old_h,
                                      ["Date", "Strategy", "Symbol", "Weight", "Shares", "Price", "Cost", "PnL_$"])):
            new = pd.DataFrame(new, columns=cols_)    # all-cash days add no holdings rows: keep the columns (no KeyError)
            out = concat_rows([prior, new]) if prior is not None else new
            out = out.assign(Date=pd.to_datetime(out["Date"])).sort_values("Date", kind="stable")   # by day, registry order
            out.assign(Date=out["Date"].dt.strftime("%Y-%m-%d")).pipe(db.to_csv, p, index=False)
    return len(rows)

# ---------------------------------------------------------------------------------------------------- the live account
def _fill_rows(fills):
    """GET /account/activities FILL dicts -> DataFrame (Time in CT, naive), oldest first."""
    f = pd.DataFrame([{"Time": x.get("transaction_time"), "Symbol": x.get("symbol"), "Side": str(x.get("side", "")).lower(),
                       "Qty": float(x.get("qty") or 0), "Price": float(x.get("price") or 0)} for x in fills],
                     columns=["Time", "Symbol", "Side", "Qty", "Price"])
    f["Time"] = pd.to_datetime(f["Time"], utc=True).dt.tz_convert(CT).dt.tz_localize(None)
    return f.sort_values("Time", kind="stable").reset_index(drop=True)

def picks(fills, start=None):
    """Closed picks: a pick opens with a buy into a flat position on/after `start` and closes when the position is back to
    0; P/L = sell proceeds - buy cost. A position already held before `start` is not counted (its round trip began
    earlier)."""
    start = be.FORWARD_START if start is None else start
    f, start, out, book = _fill_rows(fills), pd.Timestamp(start), [], {}
    for r in f.itertuples():
        b = book.setdefault(r.Symbol, {"qty": 0.0, "counted": False, "entry": None, "buy": 0.0, "sell": 0.0})
        if b["qty"] <= 1e-9 and r.Side == "buy":
            b.update(counted=r.Time >= start, entry=r.Time, buy=0.0, sell=0.0)
        b["qty"] += r.Qty if r.Side == "buy" else -r.Qty
        b["buy" if r.Side == "buy" else "sell"] += r.Qty * r.Price
        if b["qty"] <= 1e-9 and r.Side != "buy":
            if b["counted"]:
                out.append({"Symbol": r.Symbol, "Entry": b["entry"], "Exit": r.Time, "P/L $": b["sell"] - b["buy"],
                            "Return %": (b["sell"] / b["buy"] - 1) * 100 if b["buy"] else np.nan})
            b.update(qty=0.0, counted=False)
    return pd.DataFrame(out, columns=["Symbol", "Entry", "Exit", "P/L $", "Return %"])

def trade_cost(fills, orders, closes, start=None):
    """($ traded, $ cost) of the fills on/after `start` vs the decision price: buys (fill - decision price) x qty, sells
    (decision price - fill) x qty, so + = it cost money. The decision price is the stock's close on the As_Of day of the
    latest live_orders_log row with the same symbol and side sent before the fill; fills with no such row are left out."""
    start = be.FORWARD_START if start is None else start
    f = _fill_rows(fills)
    f = f[f["Time"] >= pd.Timestamp(start)]
    if f.empty or orders is None or orders.empty:
        return 0.0, 0.0
    o = orders.assign(Sent=pd.to_datetime(orders["Submitted_At_CT"], errors="coerce"),
                      Side=orders["Side"].astype(str).str.lower(), As_Of=pd.to_datetime(orders["As_Of"], errors="coerce"))
    traded = cost = 0.0
    for r in f.itertuples():
        m = o[(o["Symbol"] == r.Symbol) & (o["Side"] == r.Side) & (o["Sent"] <= r.Time)]
        ref = closes.get((m["As_Of"].iloc[-1], r.Symbol)) if len(m) else None
        if ref is None or not ref == ref:
            continue
        traded += r.Qty * r.Price
        cost += (r.Price - ref) * r.Qty * (1 if r.Side == "buy" else -1)
    return traded, cost

def _read(path, **kw):
    """A saved CSV (None if missing). round_trip parsing: a rewrite keeps every saved number exactly (the default parser
    can change the last digit, so re-saving would alter old rows)."""
    return db.read_csv(path, float_precision="round_trip", **kw) if db.exists(path) else None

def record(account=None, now=None, path=DAILY_CSV):
    """Save today's row (only on an NYSE session; replaces a row already saved today). Returns the row, or None."""
    now = (now or datetime.now(CT)).astimezone(CT)
    if not be.is_session(now.date()) or now.date() < pd.Timestamp(be.FORWARD_START).date():
        print(f"idle: {now:%a %b %-d} is not a trading day on/after the forward-test start")
        return None
    import alpaca_paper as ap
    account = account or ap.PaperAccount()
    s = account.account_summary()
    at = pd.Timestamp.now(tz="UTC")             # deposits booked after this balance read are not in it yet
    fills = account.fills()
    flows = [f for f in account.cash_flows() if ap._flow_time(f) <= at]
    # A deposit booked today (Alpaca: about 4:15 PM CT, after the close) counts from the next session, so a late run's row
    # is the account after the close, before that deposit (the row's equity and net deposits both leave it out).
    late = sum(f["amount"] for f in flows if str(f["date"])[:10] == f"{now:%Y-%m-%d}")
    sig = _read(SIGNAL_CSV, usecols=["Date", "Symbol", "Close"], parse_dates=["Date"])
    closes = {} if sig is None else dict(zip(zip(sig["Date"], sig["Symbol"]), sig["Close"]))
    pk = picks(fills)
    traded, cost = trade_cost(fills, _read(ORDERS_CSV), closes)
    row = {"Date": f"{now:%Y-%m-%d}", "Time_CT": f"{now:%H:%M}", "Equity": round(s["Equity"] - late, 2),
           "Cash": round(s["Cash"] - late, 2), "Net_Deposits": round(sum(f["amount"] for f in flows) - late, 2),
           "Positions": len(__import__("holdings").held_qty(account=account)),
           "Closed_Picks": len(pk), "Winning_Picks": int((pk["P/L $"] > 0).sum()), "Traded_USD": round(traded, 2),
           "Cost_USD": round(cost, 2)}
    old = _read(path, dtype={"Date": str})
    new = pd.DataFrame([row])
    if old is not None and (old["Date"] != row["Date"]).any():
        new = concat_rows([old[old["Date"] != row["Date"]], new])
    new[DAILY_COLS].pipe(db.to_csv, path, index=False)
    return row

# ---------------------------------------------------------------------------------------------------- leaderboard
def _stats(v):
    """Total return %, max drawdown %, finished week returns % (Friday-to-Friday from the start close; week 1 first),
    and this-week-so-far % (vs the last Friday close, or vs the start close in week 1). so_far is None on a week-ending
    Friday once that week is complete. No daily/Last-EOD column — the dashboard uses live Today % instead."""
    v = v.dropna().sort_index()
    if len(v) < 1:
        return np.nan, np.nan, [], None
    fri = be.weekly_rebalance_days(v.index, live=True).to_numpy()
    ends = v[fri | (v.index == v.index[0])]
    finished = [float(x) * 100 for x in ends.pct_change().dropna()]
    if bool(fri[-1]) and finished:
        so_far = None                                    # just closed a week; Week N holds it
    else:
        base = ends.iloc[-1] if ends.index[-1] < v.index[-1] else v.iloc[0]
        so_far = float(v.iloc[-1] / base - 1) * 100
    total = float(v.iloc[-1] / v.iloc[0] - 1) * 100
    dd = float((v / v.cummax() - 1).min() * 100)
    return total, dd, finished, so_far

def leaderboard(daily=None, bench=None, values=None, start=None):
    """One row per strategy (STRATEGIES order) + the real account (time-weighted, alpaca_paper.account_twr_index:
    deposits and withdrawals are not returns) + QQQ / SPY (closes, comparison only), sorted by total return. Rank counts
    strategies only; the account and QQQ / SPY show where they would sit."""
    start = be.FORWARD_START if start is None else start
    daily = _read(DAILY_CSV, parse_dates=["Date"]) if daily is None else daily
    bench = _read(BENCH_CSV, parse_dates=["Date"]) if bench is None else bench
    values = _read(STRATEGIES_CSV, parse_dates=["Date"]) if values is None else values
    start, series = pd.Timestamp(start), []

    def since(df):
        return df.assign(Date=pd.to_datetime(df["Date"])).set_index("Date").sort_index().loc[start:]
    for cfg in STRATEGIES:
        v = since(values[values["Strategy"] == cfg["name"]])["Value"] if values is not None else pd.Series(dtype=float)
        # Paper lines keep their simulated Value. The live mark is reserved for the real account path below
        # (Chirag, Oct 29: Total for the live row = what the account actually did, not the paper RS line).
        series.append((cfg["name"], cfg.get("ranked", True), v))
    if daily is not None and len(daily):
        d = since(daily)
        if len(d):
            import alpaca_paper as ap
            twr = ap.account_twr_index(d.reset_index())
            # Marked live row = real Alpaca equity path (time-weighted). Paper RS short-term stays above without the mark.
            series.append((LIVE + LIVE_MARK, True, twr))
            series.append((ACCOUNT, False, twr * float(d["Equity"].iloc[0])))
    if bench is not None:
        b = since(bench)
        series += [(f"{s} (comparison)", False, b[s]) for s in ("QQQ", "SPY") if s in b]
    stats = [(n, r, _stats(v)) for n, r, v in series]   # (total, dd, finished_weeks, so_far|None)
    n_done = max((len(s[2]) for *_, s in stats), default=0)
    week_cols = [f"Week {k} %" for k in range(1, n_done + 1)]           # completed weeks only (no empty Week 1..12)
    show_so_far = any(s[3] is not None for *_, s in stats)
    so_far_col = ["This week (so far) %"] if show_so_far else []
    rows = []
    for n, r, (total, dd, finished, so_far) in stats:
        row = {"Strategy": n, "ranked": r, "Total return %": total, "Max drawdown %": dd}
        for i, w in enumerate(finished):
            row[f"Week {i + 1} %"] = w
        if show_so_far:
            row["This week (so far) %"] = so_far if so_far is not None else np.nan
        rows.append(row)
    cols = so_far_col + week_cols + ["Total return %", "Max drawdown %"]
    t = pd.DataFrame(rows, columns=["Strategy", "ranked"] + cols)
    t = t.sort_values(["Total return %", "Max drawdown %"], ascending=False, na_position="last", kind="stable")
    ok = t["ranked"] & t["Total return %"].notna()
    t["Rank"] = ok.cumsum().where(ok).astype("Int64")
    return t[["Rank", "Strategy"] + cols].reset_index(drop=True)

def verdict(board):
    """One plain line: too early / the winner / no winner. """
    # Prefer the marked live row (real account path); fall back to the paper LIVE line.
    names = board["Strategy"].astype(str)
    live_row = board[names.str.endswith(LIVE_MARK)]
    by = board.assign(_k=names.str.replace(LIVE_MARK, "", regex=False)).drop_duplicates("_k", keep="first").set_index("_k")
    live_stats = live_row.iloc[0] if len(live_row) else (by.loc[LIVE] if LIVE in by.index else None)
    week_cols = [c for c in board.columns if c.startswith("Week ") and "so far" not in c]
    weeks = int(live_stats[week_cols].notna().sum()) if live_stats is not None else 0
    if weeks < WEEKS_TO_WIN:
        return f"Week {weeks} of {WEEKS_TO_WIN}: too early to name a winner."
    ranked = board[board["Rank"].notna()].sort_values("Rank")
    top = str(ranked["Strategy"].iloc[0]).replace(LIVE_MARK, "")
    live_total = float(live_stats["Total return %"]) if live_stats is not None else -np.inf
    bar = max(live_total, by["Total return %"].get("QQQ (comparison)", -np.inf))
    if top == LIVE or LIVE_MARK in str(ranked["Strategy"].iloc[0]):
        return f"After {weeks} weeks the live rules rank first: keep them."
    if float(ranked["Total return %"].iloc[0]) > bar:
        return f"After {weeks} weeks the winner is {top}: it ranks first and beats {LIVE} and QQQ."
    return f"After {weeks} weeks no winner: {top} ranks first but does not beat both {LIVE} and QQQ. Keep the live rules."

def provisional(values, bench=None, hold_path=HOLDINGS_CSV, bars_path=None):
    """Display only, never saved. A trading day is saved by the daily run's after-close step (from 3:05 PM CT) once it
    has signal rows (the 2:30 PM decision run Mon-Fri, or the step's own refresh on a non-decision day, which runs first); until
    then, or when a run failed, the board would show the previous day's numbers again. This marks each strategy's saved
    holdings (shares + cash of its last saved day, no trades) to the close of every later day the saved daily bars cover
    (complete days only: a bar is taken from 3:05 PM CT), and QQQ / SPY to
    the same closes. Returns (values, bench) with those rows added; values rows carry Provisional = True.

    bars_path: None (default) reads db.bars_daily; a pickle path is still accepted for tests / fixtures."""
    if values is None or values.empty:
        return values, bench
    if bars_path is None:
        if not db.has_bars():
            return values, bench
        b = be.apply_history_start(db.load_bars())
    else:
        if not db.exists(bars_path):
            return values, bench
        b = be.apply_history_start(pd.read_pickle(bars_path))
    v = values.assign(Date=pd.to_datetime(values["Date"]))
    last = v["Date"].max()
    b = be.keep_decision_bars(b.sort_values(["Symbol", "Date"]).reset_index(drop=True), now=_NO_SAVE)
    close_all = b.pivot_table(index="Date", columns="Symbol", values="Close")
    # Complete days only (docstring): today's bar is in bars_daily from the 2:30 PM decision on, but it is not the
    # final close until 3:05 PM CT. Leave today to live_returns until then so Total/Week are not a partial bar.
    now_et = datetime.now(be.EASTERN)
    today = pd.Timestamp(now_et.date())
    close_all = close_all.copy()
    if (now_et.hour * 60 + now_et.minute) < (16 * 60 + be.AFTER_CLOSE_BAR_MIN) and today in close_all.index:
        close_all = close_all.drop(index=today)
    close = close_all[close_all.index > last]   # strategy gap fills only
    h = _read(hold_path, parse_dates=["Date"])
    rows = []
    if h is not None and not close.empty:
        h = h[h["Date"] == last]
        for name, g in v[v["Date"] == last].groupby("Strategy", sort=False):
            mine, cash = h[h["Strategy"] == name].set_index("Symbol"), float(g["Cash"].iloc[0])
            for d, px in close.iterrows():
                p = px.reindex(mine.index).fillna(mine["Price"])     # no bar that day: its last saved price
                rows.append({"Date": d, "Strategy": name, "Value": cash + float((mine["Shares"] * p).sum()), "Cash": cash,
                             "Provisional": True})
    out = concat_rows([v.assign(Provisional=False), pd.DataFrame(rows)]) if rows else v
    # Catch QQQ/SPY up from bars even when strategy values are already on the latest close (bench CSV often lags).
    if bench is not None and len(bench):
        bb = bench.assign(Date=pd.to_datetime(bench["Date"]))
        extra = close_all[[s for s in ("QQQ", "SPY") if s in close_all.columns]]
        extra = extra[extra.index > bb["Date"].max()]
        if len(extra.columns) and len(extra):
            bench = concat_rows([bb, extra.rename_axis("Date").reset_index()])
    return out, bench

def holdings(path=HOLDINGS_CSV, h=None):
    """Strategy -> 'NVDA, AAPL, ...' of its latest saved day (largest first; equal weights, so no % shown).
    h = the holdings rows already read (the dashboard passes its cached copy)."""
    h = _read(path, parse_dates=["Date"]) if h is None else h
    if h is None or h.empty:
        return {}
    h = h[h["Date"] == h.groupby("Strategy")["Date"].transform("max")]
    h = h[h["Weight"] > 0].assign(_w=lambda x: x["Weight"].round(6))     # equal weights tie on float noise: name order
    h = h.sort_values(["Strategy", "_w", "Symbol"], ascending=[True, False, True], kind="stable")
    return {s: ", ".join(r.Symbol for r in g.itertuples()) for s, g in h.groupby("Strategy")}

def consensus(board, hold, ranks=None, n_strategies=5, n_stocks=10):
    """Display only (never saved, never traded): the stocks most held by the best forward-test strategies.

    board = leaderboard() as the dashboard shows it (incl. provisional rows); hold = saved holdings rows (Date, Strategy,
    Symbol, Weight); ranks = {symbol: latest Strategy_Rank} (tie-break). The strategies are taken in the leaderboard's
    own order (Chirag, Oct 21; was the latest week's return): its Rank (total return since the start, smaller drawdown
    breaks ties), unranked rows after, so the Top 5 are the table's Rank 1-5.  Twins (same stocks at the same target weights on the holdings day) count once: the
    better-placed one stays. Each strategy's holdings = its latest saved day (what the board's values come from; a
    provisional close keeps them, so nothing past the shown day is used). Stocks: held (target weight > 0) by the most of those strategies; ties -> larger summed weight, then the
    better latest rank. Returns dict(day, by, strategies=[(name, [twins])], stocks=DataFrame(Symbol, Count, Weight,
    Rank), by = the column used); None when there is nothing to show."""
    if board is None or board.empty or hold is None or hold.empty:
        return None
    names = {c["name"] for c in STRATEGIES}
    b = board.assign(Strategy=board["Strategy"].str.replace(LIVE_MARK, "", regex=False))
    b = b[b["Strategy"].isin(names)]
    by = "Total return %"
    rk = pd.to_numeric(b["Rank"], errors="coerce").astype(float) if "Rank" in b else pd.Series(np.nan, index=b.index)
    b = b.assign(_rk=rk.fillna(np.inf)).sort_values(["_rk", by, "Max drawdown %"], ascending=[True, False, False],
                                                   na_position="last", kind="stable")
    h = hold.assign(Date=pd.to_datetime(hold["Date"]))
    h = h[h["Strategy"].isin(names)]
    if h.empty:
        return None
    h = h[h["Date"] == h.groupby("Strategy")["Date"].transform("max")]
    day = h["Date"].max()
    pos = {s: g.loc[g["Weight"] > 0].set_index("Symbol")["Weight"] for s, g in h.groupby("Strategy")}
    picked, seen = [], {}
    for name in b["Strategy"]:
        w = pos.get(name, pd.Series(dtype=float))
        key = tuple(sorted((s, round(float(x), 4)) for s, x in w.items()))
        if key in seen:                                   # a twin of a better-placed strategy
            seen[key][1].append(name)
            continue
        if len(picked) == n_strategies:
            continue
        seen[key] = [name, []]
        picked.append(seen[key])
    rows = {}
    for name, _ in picked:
        for s, x in pos.get(name, pd.Series(dtype=float)).items():
            c, sw = rows.get(s, (0, 0.0))
            rows[s] = (c + 1, sw + float(x))
    ranks = ranks or {}
    st = pd.DataFrame([{"Symbol": s, "Count": c, "Weight": sw, "Rank": ranks.get(s, np.nan)} for s, (c, sw) in rows.items()],
                      columns=["Symbol", "Count", "Weight", "Rank"])
    st = st.assign(_r=st["Rank"].fillna(1e9)).sort_values(["Count", "Weight", "_r", "Symbol"], ascending=[False, False, True, True])
    return {"day": day, "by": by, "strategies": [(nm, tw) for nm, tw in picked],
            "stocks": st.drop(columns="_r").head(n_stocks).reset_index(drop=True)}

def _log_problem(message, error):
    """A failed forward-test update -> one Reports/run_log.csv row (the dashboard's run log), so it is not only in the
    launchd log. Never raises."""
    print(f"{message} ({type(error).__name__}: {error})")
    try:
        import run_all
        run_all.log_event("Forward test", "failed", "no", message, f"{type(error).__name__}: {error}")
    except Exception as e:
        print(f"run log not written ({e})")

def write_strategy_catalog(path=None):
    """Write docs/FORWARD_STRATEGIES.md from STRATEGIES / DISPLAY_NAMES. `python forward_test.py --write-catalog`."""
    out = path or os.path.join(ROOT, "docs", "FORWARD_STRATEGIES.md")

    def _calendar(c):
        if c.get("calendar"):
            return str(c["calendar"])
        w = c.get("weights")
        if w == "trend":
            return "weekly"
        if w == "dip":
            return "daily"
        if c.get("news"):
            return "weekly"
        if c.get("event") or c.get("b200") or c.get("worst"):
            return "event"
        return "mwf"

    def _score(c):
        if c.get("score"):
            return str(c["score"])
        if c.get("weights"):
            return str(c["weights"])
        kind = (c.get("event") or {}).get("kind")
        return str(kind) if kind else "—"

    def _stretch(c):
        if c.get("score") == "rs_short_cool":
            return "score-gated (rs_short_cool)"
        if c.get("stretch"):
            return str(c["stretch"])
        if c.get("cool_buys"):
            return "stretched (default 8%/20d)"
        return "—"

    lines = [
        "# Forward strategies catalog",
        "",
        "Generated from `forward_test.STRATEGIES`. Do not hand-edit; run `python forward_test.py --write-catalog`.",
        "",
        f"Live comparison line (`LIVE`): **{LIVE}** → display `{display_name(LIVE)}`",
        "",
        f"Total strategies: **{len(STRATEGIES)}**",
        "",
        f"`PIN` default = n={PIN['n']}, sector_cap={PIN['sector_cap']} (none if >=1). "
        f"`PLAIN`/`EQ` = sector_cap={PLAIN['sector_cap']} (max 4/10).",
        "",
        "| Stored name | Display | Group | n | Sector cap | Score/weights | Calendar | Stretch |",
        "|---|---|---|---:|---:|---|---|---|",
    ]
    for c in STRATEGIES:
        name = c["name"]
        sel = {**PIN, **(c.get("select") or {})}
        cap = float(sel.get("sector_cap", 1.0))
        cap_s = "none" if cap >= 1.0 - 1e-12 else f"{cap:g}"
        lines.append(
            f"| {name} | {display_name(name)} | {c.get('group', '')} | {sel.get('n', 10)} | {cap_s} | "
            f"{_score(c)} | {_calendar(c)} | {_stretch(c)} |"
        )
    lines += [
        "",
        "## Helpers not in the catalog",
        "",
        "`atr_stop_targets` / `STOPS` support optional `stop` / `replay` keys (no current `STRATEGIES` entry uses them).",
        "",
        "Removed Dec 18, 2026 (must stay out of `STRATEGIES`): "
        "`Short-term relative strength, take 5% profit / 1% stop`, `EMA cross in a strong trend`.",
        "",
    ]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote {out} ({len(STRATEGIES)} strategies)")
    return out


def main(argv=None):
    """Update the paper strategies (and with --record save today's account row), then print the leaderboard. Returns the
    exit code: 1 when a part failed (each failure is one run-log row; a saved day is never redone or lost)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--record", action="store_true", help="also save today's account row (reads the live account, GET only)")
    p.add_argument("--write-catalog", action="store_true",
                   help="write docs/FORWARD_STRATEGIES.md from STRATEGIES and exit")
    a = p.parse_args(argv)
    if a.write_catalog:
        write_strategy_catalog()
        return 0
    rc = 0
    try:
        print(f"strategies: {update_strategies()} new row(s) -> {os.path.relpath(STRATEGIES_CSV, ROOT)}")
    except Exception as e:  # never stops the account row
        _log_problem("The paper strategies were not updated today; the next run adds the missing days.", e)
        rc = 1
    if a.record:
        try:
            row = record()
        except Exception as e:  # Alpaca down / keys missing: the next trading day's run still adds its own row
            _log_problem("Today's account row for the forward test was not saved (the Alpaca account read failed). "
                         "No money moved.", e)
            row, rc = None, 1
        if row:
            print("saved", {k: row[k] for k in ("Date", "Time_CT", "Positions", "Closed_Picks")}, "->",
                  os.path.relpath(DAILY_CSV, ROOT))
    values, bench = provisional(_read(STRATEGIES_CSV, parse_dates=["Date"]), _read(BENCH_CSV, parse_dates=["Date"]))
    board = leaderboard(bench=bench, values=values)
    if values is not None and "Provisional" in values and values["Provisional"].fillna(False).astype(bool).any():
        print(f"latest day {values['Date'].max():%a %b %-d}: saved holdings marked to the close (provisional, not saved)")
    print(board.round(2).to_string(index=False))
    print(verdict(board))
    return rc

if __name__ == "__main__":
    sys.exit(main())

"""ONE command for the whole pipeline:   python run_all.py   (mode chosen by the US Central clock)

FULL  on a decision day (sleeves.STRATEGY: from Nov 9, 2026 only the Friday rebalance - Thursday if Friday is a holiday;
      Mon-Thu are not decision days, so their 2:30 PM runs idle and sell nothing; backtest_engine.next_decision) after its decision slot
      (2:30 PM CT normally, 11:00 AM CT on early-close days),
      once a day: main (main_signal_analysis.ipynb: Alpaca bars, ranks, live picks) -> validate (the report
      files), reading the latest supporting tables.
SUPPORT (--support, launchd com.stockanalysis.support, Mon 1:00 PM CT +7 min each weekday): fundamentals
      (company_report_autofetch.py, Alpha Vantage, max 24 calls, once a day) -> processing (company_report_processing.ipynb)
      -> sentiment (sentiment_analysis.ipynb: NewsAPI + Finnhub, never twice in 24 h) -> earnings (earnings_date.ipynb:
      Finnhub + yfinance). A failure only warns: the 2:30 PM run reuses the last good tables.
QUICK any other time: main + validate (no quota APIs).

    python run_all.py --full | --quick | --dry-run | --list | --only STEP | --from STEP | --keep-going
    python run_all.py --support [--force-news]   # the supporting data refresh (quota APIs) alone
    python run_all.py --trade [--scheduled]  # trade the due decision on the LIVE account (REAL MONEY), see below
    python run_all.py --fill-check [--scheduled]   # send Reports/live_pending_orders.json (regular hours, 9 AM CT on)

--trade: a decision is due at its slot on its day (2:30 PM CT normally, 11:00 AM CT on early-close days) and runs once (run_state last_decision, Reports/.trade.lock). In
market hours: regular-hours orders at once (sells first, buys from the buying power after the sells); later that day
(until 7 PM CT): whole-share extended-hours DAY limits, the rest at the 9 AM fill check; missed (Mac asleep): caught up at
the next regular session with that decision's picks; superseded once the next decision slot arrives (one run-log row).
The account trades exactly like the forward-test line (sleeves.plan via paper_trade.plan_sleeve_orders: the names whose
target changed, every name on Fridays; 1-point no-trade band, 99% invested; blocked picks replaced down to rank 20;
stretch leftover / unfilled slots stay cash). --scheduled (launchd): idle starts print one
"idle:" line; a failed decision is retried at most 3 times, 60+ min apart.
Schedule (launchd/install_schedule.sh): evening job Mon-Fri 11:00 AM (early-close) + 2:30 + 3:05 PM CT (+ login, wake, every 30 min) = --trade
--scheduled, then from 3:05 PM CT once per trading day the after-close step (daily_step: signal refresh on non-decision
days + forward_test.py --record; never 4:05-4:30 PM CT); morning-buy 8:35 AM CT = --trade --scheduled (Mon pipeline + buys);
morning 9:00 AM CT = --fill-check --scheduled.
State: Reports/run_state.json (last_full_date/at, last_news_at, last_fundamentals_date, last_decision,
buys_pending_for, buys_done_for, decision_attempts, last_superseded, fill_problem_logged_on, last_daily_date, last_trade_at, last_fill_check_at,
last_run_at/last_mode). Logs: Reports/logs/run_*.log (last 30) + launchd_*.log; events: Reports/run_log.csv.
Keys (ALPACA_LIVE_KEY_ID / ALPACA_LIVE_SECRET_KEY in .env) are used only by --trade and --fill-check.
"""
import argparse
import db  # noqa: E402  tables live in SQLite (db.py), not CSV files
import contextlib
import glob
import json
import logging
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.abspath(__file__))
REPORTS = os.path.join(ROOT, "Reports")
LOG_DIR = os.path.join(REPORTS, "logs")
STATE_FILE = os.path.join(REPORTS, "run_state.json")
CHECKPOINT_FILE = os.path.join(REPORTS, ".pipeline_checkpoint.json")   # watchdog resume point (see pipeline_watchdog.py)
CT, ET = ZoneInfo("America/Chicago"), ZoneInfo("America/New_York")

NEWS_MIN_GAP_H = 24                    # NewsAPI free tier: 100 requests/day, one run = len(news_symbols()) (N_CALLS)
BAR_FINAL_ET = (16, 30)                # the pipeline treats the daily bar as final after 4:30 PM ET (3:30 PM CT)
REFRESH_BAR_ET = (16, 5)               # the after-close step takes today's bar from 4:05 PM ET (3:05 PM CT), see
                                       # backtest_engine.AFTER_CLOSE_BAR_MIN
DEPOSIT_QUIET_CT = ((16, 5), (16, 30)) # 4:05-4:30 PM CT: Alpaca books deposits about 4:15 PM CT; the after-close step
                                       # does not start then (it starts at 3:05 PM CT, or after 4:30 on a late wake)
NB_TIMEOUT = 3600
KEEP_LOGS = 30

# (name, kind, target, when): when = "full" (full mode only), "always", or an opt-in flag name. The supporting data steps
# (quota APIs) run only in the separate --support job (launchd com.stockanalysis.support, Mon 1:00 PM CT, +7 min each
# weekday to Fri 1:28 PM, so NewsAPI is always more than 24 h after its last run); the 2:30 PM run reads their last files.
SUPPORT_WINDOW = ((12, 30), (14, 0))   # --support --scheduled starts only in this CT window (a late wake: next day)
SUPPORT_LOCK = os.path.join(REPORTS, ".support.lock")
STEPS = [
    ("fundamentals", "script", "company_report_autofetch.py", "support"),   # "support": only the --support job (1 PM CT)
    ("processing", "notebook", "company_report_processing.ipynb", "support"),
    ("sentiment", "notebook", "sentiment_analysis.ipynb", "support"),
    ("earnings", "notebook", "earnings_date.ipynb", "support"),
    ("main", "notebook", "main_signal_analysis.ipynb", "always"),
    ("validate", "check", None, "always"),
]
import sector_mapping  # noqa: E402  the stock list (single source of truth) -> the per-run API call counts

NEWS_TOP, NEWS_BOTTOM, NEWS_CAP = 45, 45, 99   # Chirag, Nov 5, 2026: NewsAPI free tier is 100 calls/day
LEDGER_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Reports", "sleeve_ledger.json")


def saved_holdings(path=None):
    """Symbols held per the last saved sleeve ledger (written by each trade run). The support job never reads the
    brokerage; a missing / unreadable ledger = no holdings (the top/bottom ranks still cover most of them)."""
    try:
        with open(path or LEDGER_JSON) as f:
            led = json.load(f)
        return sorted({str(s).upper() for h in (led.get("halves") or {}).values()
                       for s, q in (h.get("shares") or {}).items() if float(q or 0) > 0})
    except Exception:
        return []


def news_blocked():
    """Symbols that cannot be bought = paper_trade.manual_list("buy"): sector_mapping.do_not_buy + the manual sell blocks
    in Reports/manual_block.json. Dec 11, 2026 (Chirag): these get no news, to save NewsAPI calls."""
    blocked = {str(x).upper() for x in sector_mapping.do_not_buy}
    try:
        import manual_trade
        blocked |= {str(x).upper() for x in manual_trade.blocked_notes()}
    except Exception as e:
        print(f"news_blocked: manual blocks unreadable ({type(e).__name__}: {e}) - using do_not_buy only")
    return blocked


def news_order(scores=None):
    """Buyable stocks (tradable minus do_not_buy) best first by the live RS score: ranked first (sleeves.ranking),
    then unranked / score <= 0 by score (no score last). scores: optional {symbol: score} (tests). None when
    ranks cannot be read."""
    buy = [x for x in sector_mapping.tradable_symbols if x not in news_blocked()]
    try:
        if scores is None:
            import sleeves
            inp = sleeves.inputs()
            d = inp["close"].index[-1]
            ranked = list(sleeves.ranking(sleeves.HALVES[0], d, inp).index)
            sc = inp["scores"][sleeves._cfg(sleeves.HALVES[0]).get("score", "live")]
            row = sc.loc[sc.index[sc.index <= d][-1]]
            scores = {s: float(row[s]) for s in buy if s in row.index and row[s] == row[s]}
        else:
            ranked = sorted([s for s in buy if scores.get(s, 0) > 0], key=lambda s: -scores[s])
        rest = [s for s in buy if s not in set(ranked)]
        rest.sort(key=lambda s: (s not in scores, -scores.get(s, 0)))
        return [s for s in ranked if s in set(buy)] + rest
    except Exception as e:
        print(f"news_order: live ranks unavailable ({type(e).__name__}: {e}) - fixed cap of {NEWS_CAP}")
        return None


def news_symbols(held=None, scores=None, use_ranks=True):
    """Symbols the sentiment step queries (NewsAPI + Finnhub), in priority order (a rate limit skips the tail).

    Holdings + QQQ (always kept), then the top NEWS_TOP and bottom NEWS_BOTTOM buyable stocks by live RS rank,
    deduped and capped at NEWS_CAP (the bottom-end names drop first). held: symbols held; None = the saved sleeve
    ledger. No ranks -> holdings + QQQ + buyable stocks in list order, capped at NEWS_CAP.
    Dec 11, 2026 (Chirag): do-not-buy / manual-block stocks (news_blocked) are dropped BEFORE the cap, held ones too,
    and slots left free under NEWS_CAP go to the next buyable stocks in news_order (the middle ranks first).
    """
    blocked = news_blocked()
    held = [str(s).upper() for s in (saved_holdings() if held is None else held) if str(s).upper() not in blocked]
    qqq = ["QQQ"] if "QQQ" in sector_mapping.stock_symbols else []
    order = news_order(scores) if use_ranks else None
    if order is None:
        body, tail = [s for s in sector_mapping.tradable_symbols if s not in blocked], []
    else:
        body, tail = order[:NEWS_TOP], order[NEWS_TOP:][-NEWS_BOTTOM:][::-1]   # tail: worst first
    out = []
    for s in held + qqq + body + tail:
        if s not in out:
            out.append(s)
    keep = set(held) | set(qqq)
    while len(out) > NEWS_CAP:   # drop from the end (bottom-45 best-of-the-worst first, then the lower top names)
        k = max(i for i, s in enumerate(out) if s not in keep) if any(s not in keep for s in out) else len(out) - 1
        out.pop(k)
    if order is not None:        # freed slots (e.g. held do-not-buy stocks dropped) -> next buyable stocks, best first
        for s in order:
            if len(out) >= NEWS_CAP:
                break
            if s not in out:
                out.append(s)
    return out

N_CALLS = NEWS_CAP                            # NewsAPI + Finnhub per run: news_symbols() is capped at NEWS_CAP
NEWS_DAILY_LIMIT = 100                        # NewsAPI free tier
EXPECTED_CALLS = {"fundamentals": "Alpha Vantage <= 24", "sentiment": f"NewsAPI {N_CALLS} + Finnhub {N_CALLS}",
                  "earnings": f"Finnhub {len(sector_mapping.tradable_symbols)}"}   # earnings: tradable stocks (no QQQ)
if N_CALLS > NEWS_DAILY_LIMIT:
    print(f"WARNING: news_symbols() has {N_CALLS} symbols - one news run needs {N_CALLS} NewsAPI calls, "
          f"over the free limit of {NEWS_DAILY_LIMIT}/day; the last ones will fail")

# Steps whose failure must NOT stop the pipeline or block the 2:30 PM trade. Their
# outputs degrade gracefully: main_signal_analysis.ipynb reuses the last good
# upstream tables (weighted_sentiment.csv, balance_sheet_weights.csv,
# earnings_date.csv), which are informational inputs to scoring, not load-bearing.
OPTIONAL_STEPS = frozenset({"fundamentals", "processing", "sentiment", "earnings"})

def _stop_on_failure(name, keep_going):
    """True when a failed step must stop the pipeline right away.

    Optional steps never stop it; --keep-going never stops it; anything else
    (main, validate) stops it so broken picks can't reach the trade.
    """
    return name not in OPTIONAL_STEPS and not keep_going

def _critical_failures(failures):
    """Failures that block the trade and set a nonzero exit code.

    Optional-step failures degrade gracefully (the main signal notebook reuses
    the last good tables), so they do not block trading.
    """
    return [f for f in failures if f not in OPTIONAL_STEPS]

def _trade_decision(failures):
    """Trade guard: (proceed, reason).

    Only critical failures block trading. Optional-step failures degrade gracefully - the main signals are fresh,
    so the trade proceeds.
    """
    crit = _critical_failures(failures)
    if crit:
        return False, "critical pipeline failures (%s) - no orders sent" % ", ".join(crit)
    if failures:
        return True, "proceeding despite non-critical failures (%s) - signals are fresh" % ", ".join(failures)
    return True, ""

# Files the app / downstream steps read, with the columns they rely on
REQUIRED = {
    "signal_analysis.csv": ["Date", "Symbol", "Close", "ma_10", "ma_30", "ma_50", "ma_100", "ma_200", "RSI", "macd", "MACD Signal",
                            "Technical_Score", "SentimentScore", "Fundamental_Weight", "combined_signal", "final_trade",
                            "is_earnings_date", "RS_Score", "Strategy_Score",
                            "Strategy_Rank", "Strategy_Weight", "Provisional_Weight", "Regime_On", "Rebalance_Day"],
    "strategy_picks.csv": ["As_Of", "Last_Rebalance", "Strategy", "Symbol", "Strategy_Weight", "Provisional_Weight", "Close"],
    "strategy_changes.csv": ["Date", "Symbol", "Status", "Reason", "Rank", "Score", "Sector", "Old_Weight", "New_Weight", "View"],
    "strategy_decisions.csv": ["Date", "Symbol", "Status", "Reason", "Rank", "Score", "Old_Weight", "New_Weight", "Regime_On"],
    "strategy_midweek_check.csv": ["As_Of", "Event", "Event_Date", "Applies_To_Open", "Action", "Sell", "Buy", "Message",
                                   "Next_Message", "Rules"],
    "benchmark_prices.csv": ["Date", "SPY", "QQQ"],
    "weighted_sentiment.csv": ["Symbol", "SentimentScore"],
    "news_cleaned_df.csv": ["symbol", "date", "headline", "summary", "source", "sentiment_label"],
    "earnings_date.csv": ["Symbol", "Earnings Date", "Time"],
    "balance_sheet_weights.csv": ["Symbol", "Fundamental_Weight"],
}
XLSX_COLUMNS = ["Symbol", "Sector", "CurrentPrice", "FairValue_Composite", "PE_Ratio", "PB_Ratio", "RevenueGrowth_YoY",
                "TTM_ROE", "TTM_NetProfitMargin", "Debt_to_Equity"]

# ----------------------------------------------------------------------------- run log (Reports/run_log.csv)
RUN_LOG = os.environ.get("STOCK_ANALYSIS_RUN_LOG") or os.path.join(REPORTS, "run_log.csv")   # the tests point it elsewhere
RUN_LOG_COLUMNS = ["time_ct", "run", "status", "money_moved", "message", "details"]
RUN_LOG_KEEP = 1000                          # newest rows kept

def _clip(text, limit):
    """Collapse whitespace and cut to `limit` characters (ending in an ellipsis). Pure."""
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "\u2026"

def log_event(run, status, money_moved, message, details=""):
    """One plain-language row in Reports/run_log.csv for every real run event (finished, failed, orders sent, fill-check
    actions; idle checks write nothing). status: ok / warning / failed. money_moved: yes / no / unknown. Also printed to
    the run log. Keeps the newest RUN_LOG_KEEP rows. Never raises: a full disk must not stop a trade."""
    row = [datetime.now(CT).strftime("%Y-%m-%d %H:%M:%S"), run, status, money_moved,
           " ".join(str(message).split()), " ".join(str(details or "").split())]
    (logging.info if logging.getLogger().handlers else print)(
        f"RUN LOG: {run} | {status} | money moved: {money_moved} | {row[4]}" + (f" | {row[5]}" if row[5] else ""))
    try:
        db.append_rows(RUN_LOG, [row], RUN_LOG_COLUMNS)    # one SQLite transaction: safe when two jobs write at once
        rows = db.read_csv(RUN_LOG, dtype=str, keep_default_na=False)
        if len(rows) > RUN_LOG_KEEP + 100:                  # trim now and then, not on every write
            rows.tail(RUN_LOG_KEEP).pipe(db.to_csv, RUN_LOG, index=False)
    except Exception as e:
        print(f"  run log not written ({e})", flush=True)

def _notebook_error_summary(output, notebook):
    """One line describing a failed nbconvert run: 'main_signal_analysis.ipynb failed at
    cell 12, line 5: NameError: name 'x' is not defined'. Falls back to the last
    nbconvert ERROR line, then to a pointer at the run log. Pure: safe to unit-test."""
    text = output or ""
    cell = re.search(r"Cell In\[(\d+)\], line (\d+)", text)
    err = None
    for line in reversed(text.splitlines()):
        s = line.strip().lstrip(">").strip()
        if ":" in s and re.match(r"^[\w.]+(Error|Exception|Warning):", s):
            err = s[:200]
            break
    if err is None:
        for line in reversed(text.splitlines()):
            if "ERROR |" in line:
                err = line.split("ERROR |", 1)[1].strip()[:200]
                break
    where = f"cell {cell.group(1)}, line {cell.group(2)}" if cell else "unknown location"
    return f"{notebook} failed at {where}: {err or 'see the run log for the traceback'}"

# ----------------------------------------------------------------------------- state + mode (pure logic, unit-tested)
def load_state(path=None):
    """The runner's memory. First run: seeded from the evidence on disk (sentiment_history.csv is written only by online
    NewsAPI runs; fetch_run_log.csv logs every Alpha Vantage attempt) so a same-day repeat is still refused."""
    try:
        with open(path or STATE_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        pass
    state = {}
    hist = os.path.join(REPORTS, "sentiment_history.csv")
    if db.exists(hist):
        state["last_news_at"] = datetime.fromtimestamp(db.mtime(hist), CT).isoformat(timespec="seconds")
    runlog = os.path.join(REPORTS, "fetch_run_log.csv")
    if db.exists(runlog):
        log = db.read_csv(runlog, dtype=str, keep_default_na=False)
        dates = [d for d in log.iloc[:, 1].tolist() if d] if log.shape[1] >= 4 else []
        if dates:
            state["last_fundamentals_date"] = max(dates)[:10]
    return state

def save_state(state, path=None):
    """Write run_state.json atomically (temp file + rename)."""
    path = path or STATE_FILE
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1, sort_keys=True)
    os.replace(tmp, path)

def update_state(path=None, **changes):
    """Merge `changes` into run_state.json under a file lock (re-read first), so the evening and morning jobs never
    overwrite each other's keys. Returns the merged state."""
    import fcntl
    path = path or STATE_FILE
    with open(os.path.join(os.path.dirname(path), ".run_state.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = load_state(path)
        state.update(changes)
        save_state(state, path)
    return state

def write_checkpoint(run_id, argv, mode, steps_done, failed_step=None, phase="steps", path=CHECKPOINT_FILE):
    """Record pipeline progress for pipeline_watchdog.py: which steps finished and where it stopped.

    Written after every step and before the trade/fill-check phases; cleared on a clean run.
    Best effort - never raises, so a checkpoint failure can never break the pipeline itself. """
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"run_id": run_id, "argv": list(argv), "mode": mode, "phase": phase,
                       "steps_done": list(steps_done), "failed_step": failed_step,
                       "updated_at": datetime.now(CT).isoformat(timespec="seconds")}, f)
        os.replace(tmp, path)
    except OSError:
        pass

def read_checkpoint(path=CHECKPOINT_FILE):
    """The last checkpoint dict, or {} when there is none (or it is corrupt)."""
    try:
        with open(path) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}

def clear_checkpoint(path=CHECKPOINT_FILE):
    """Remove the checkpoint after a clean run (exit 0). Best effort - never raises."""
    try:
        os.remove(path)
    except OSError:
        pass

def is_trading_day(d):
    """NYSE session (full-day holidays excluded), same calendar as the strategy."""
    import backtest_engine as be
    return be.is_session(d)

def decision_day(d):
    """'full rebalance' when date d is a strategy decision session, else None.

    Same calendar as the strategy (backtest_engine.next_decision): the week's last session (Thursday when Friday is a
    holiday). No Mon-Thu decisions since Nov 9, 2026 (WINNER['midweek_swap'] None): those days only get the after-close
    signal refresh."""
    import backtest_engine as be
    return be.decision_kind(d)

def full_window(now_ct):
    """(True, why) when the automatic full update / trade is due by the clock: a decision day after its decision slot
    (2:30 PM CT normally, 11:00 AM CT on early-close days)."""
    import backtest_engine as be
    if not is_trading_day(now_ct.date()):
        return False, f"{now_ct:%a %b %d} is not a trading day"
    kind = decision_day(now_ct.date())
    if not kind:
        return False, f"{now_ct:%a %b %d} is not a decision day (no rebalance)"
    slot = be.decision_slot(now_ct.date())
    label = be.slot_text(now_ct.date())
    if now_ct < slot:
        return False, f"before {label}"
    return True, f"{now_ct:%a} {kind} after {label}"

def choose_mode(now_ct, state, force_full=False, force_quick=False, decision=None):
    """'full' or 'quick' plus a plain reason. decision = a missed decision being caught up now (see decision_gate):
    full when no full update ran since that decision's 2:30 PM slot."""
    if force_quick:
        return "quick", "--quick"
    if force_full:
        return "full", "--full"
    due, why = full_window(now_ct)
    if decision is not None and not due:
        import backtest_engine as be
        label = f"catch-up of the {decision:%a %b %d} {be.decision_kind(decision)}"
        last = _parse_ct(state.get("last_full_at"))
        if last is not None and last >= be.decision_slot(decision):
            return "quick", f"{label}; the full update already ran {last:%a %I:%M %p}"
        return "full", label
    if not due:
        return "quick", why
    if state.get("last_full_date") == now_ct.date().isoformat():
        return "quick", f"the full update already ran today ({state.get('last_full_at', '')})"
    return "full", why

def support_idle(now_ct, real=True):
    """None when the scheduled --support job may run now, else the plain reason it waits for its next slot: trading days
    only, inside SUPPORT_WINDOW (never near the 2:30 PM run), and never while a trade run holds its lock."""
    if not is_trading_day(now_ct.date()):
        return f"{now_ct:%a %b %d} is not a trading day"
    lo, hi = SUPPORT_WINDOW
    if not lo <= (now_ct.hour, now_ct.minute) < hi:
        fmt = lambda h, m: f"{(h - 1) % 12 + 1}:{m:02d}"   # 24 h -> 12 h (noon is 12, not 0)
        return f"outside the support window ({fmt(*lo)}-{fmt(*hi)} PM CT) - next scheduled slot"
    if real:
        free, held_by = acquire_trade_lock()
        if not free:
            return f"a trade run is in progress ({held_by})"
        release_trade_lock()
    return None

def news_allowed(now_ct, state, force_news=False):
    """(allowed, reason). NewsAPI runs at most once per NEWS_MIN_GAP_H hours unless forced."""
    last = state.get("last_news_at")
    if force_news or not last:
        return True, "--force-news" if (force_news and last) else "ok"
    last_dt = _parse_ct(last)
    if last_dt is None:            # corrupt stamp: allow (a bad clock must not wedge the pipeline)
        return True, "ok"
    gap_h = (now_ct - last_dt).total_seconds() / 3600
    if gap_h < NEWS_MIN_GAP_H:
        return False, (f"NewsAPI already ran {gap_h:.1f} h ago ({last[:16]}); the free limit is 100 calls/day and one run "
                       f"uses {N_CALLS} - skipped (use --force-news to override)")
    return True, "ok"

def fundamentals_allowed(now_ct, state, force=False):
    """(allowed, reason): the Alpha Vantage rotation runs at most once per day."""
    last = state.get("last_fundamentals_date")
    if force or last != now_ct.date().isoformat():
        return True, "ok"
    return False, "the Alpha Vantage rotation already ran today (free limit 25 calls/day) - skipped (use --force-fundamentals to override)"

# ----------------------------------------------------------------------------- decisions: run once, catch up if missed
SESSION_FROM = (8, 30)           # regular-hours window from the open (8:30 AM CT); deferred buys fire at 8:35 ...
SESSION_STOP_MIN = 15            # ... until 15 min before the close (2:45 PM CT; 11:45 AM on early-close days)
DECISION_STOP_MIN = 5            # the day's own decision (2:30 PM run) still trades in regular hours until 5 min before the close
MAX_DECISION_ATTEMPTS = 3        # launchd retries a decision whose run failed at most 3 times ...
RETRY_GAP_MIN = 60               # ... at least 60 min apart
EXIT_REPORTED = 3                # a trade / fill-check failure already in the run log in plain words: the watchdog stays quiet

def _parse_ct(text):
    """ISO text -> tz-aware datetime (CT when it has no zone); None when missing or invalid."""
    try:
        t = datetime.fromisoformat(str(text))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo else t.replace(tzinfo=CT)

def in_session(now_ct, stop_min=SESSION_STOP_MIN):
    """True in the regular-hours window for limit orders: a trading day from SESSION_FROM (8:30 AM CT open) until `stop_min` min before the close."""
    import backtest_engine as be
    d = now_ct.date()
    if not is_trading_day(d):
        return False
    close = datetime(d.year, d.month, d.day, 12 if be.is_early_close(d) else 15, 0, tzinfo=CT)
    start = datetime(d.year, d.month, d.day, *SESSION_FROM, tzinfo=CT)
    return start <= now_ct < close - timedelta(minutes=stop_min)

def trade_how(D, now_ct):
    """How the day's own decision D trades at now_ct: 'session' (regular hours: limit orders now, sells first) until
    5 min before the close, then 'evening' (extended-hours limit orders, completed by the 9 AM check). Checked again
    right before the trade, as the pipeline takes ~13 min."""
    return "session" if in_session(now_ct, DECISION_STOP_MIN) else "evening"

def next_session_start(now_ct):
    """The next SESSION_FROM (8:30 AM CT open) on a trading day at or after now_ct (today's if it is still ahead)."""
    d = now_ct.date()
    while True:
        start = datetime(d.year, d.month, d.day, *SESSION_FROM, tzinfo=CT)
        if is_trading_day(d) and start >= now_ct:
            return start
        d += timedelta(days=1)

def buy_after_gate(now_ct, state, scheduled=False):
    """(D, how, why) for deferred Monday buys after a Friday sell-only decision.

    When WINNER['buy_after'] is set, Friday stages no BUY list: run_state buys_pending_for marks the decision.
    At the next session's buy_after time this returns how='buy' so --trade re-runs the pipeline (fresh ranks)
    then buys against live cash/holdings (weekend/manual buys included). how='wait' before that slot.
    """
    import pandas as pd
    import paper_trade as pt
    import backtest_engine as be
    pending = str(state.get("buys_pending_for") or "").strip()
    if not pending:
        return None, None, "no deferred Monday buys pending"
    if pt.buy_after_hm() is None:
        return None, None, "buy_after not configured"
    if str(state.get("buys_done_for") or "") >= pending:
        return None, None, f"deferred buys for {pending} already done"
    D = pd.Timestamp(pending)
    open_at = pt.next_buy_open(D.date())
    if open_at is None:
        return None, None, "no buy_after open after the decision"
    label = f"deferred buys for the {D:%a %b %d} decision"
    if now_ct < open_at:
        return D, "wait", f"{label} wait until {open_at:%a %b %d} {open_at.strftime('%-I:%M %p')} CT (pipeline + buy)"
    until = be.next_decision_slot(now_ct)
    if until is not None and now_ct >= until:
        return None, None, f"{label} superseded by the next decision"
    if not in_session(now_ct):
        return D, "wait", f"{label}: market closed - pipeline + buy when the session is open"
    return D, "buy", f"{label}: full pipeline then buy (live cash / weekend-manual)"

def decision_gate(now_ct, state, scheduled=False):
    """(D, how, why): what a --trade run does now. Also shown by --dry-run, so the schedule can be tested safely.

    D = the latest decision (Timestamp) whose decision slot has passed (2:30 PM CT, or 11:00 AM CT on early-close days); None when it already ran (run_state
    'last_decision' - a decision never runs twice) or, for launchd runs, when its retries are used up or too recent.
    how = 'session': D is today and the market is open (until 5 min before the close; the normal 2:30 PM run), or D
                     was missed (Mac asleep/off) and the market is open -> pipeline, then regular-hours limit orders
                     in 2-decimal shares now (sells first, buys sized from the buying power after the sells), from
                     D's picks (its point-in-time ranks) sized at current prices.
          'evening': D is today, past that window and extended hours are still open -> pipeline, then whole-share
                     extended-hours limit orders; the 9 AM check completes the fractional rest.
          'wait':    D was missed and the market is closed (evening, night, weekend, holiday) -> nothing now; it runs at
                     the next session open (SESSION_FROM), unless the next decision slot comes first (then it is superseded).
    """
    import trading_pause
    paused = trading_pause.paused_reason()        # Chirag, Dec 17, 2026: kill switch
    if paused:
        return None, None, paused
    import backtest_engine as be
    import paper_trade
    D = be.last_decision_date(now_ct)
    if D is None:
        return None, None, "no decision found in the last 15 days"
    label = f"{D:%a %b %d} {be.decision_kind(D)}"
    hold = str(state.get("hold_until") or "")      # Chirag, Oct 27: first RS short-term rebalance postponed (Fed week)
    # Once the hold day itself is due (D >= hold) or already traded, the hold has expired.
    # Clear a stale hold_until so later decisions are not blocked forever after a missed clear.
    # Keep last_cleared_hold_until so superseded/missed notices for days under that hold still cite it.
    if hold and D.date().isoformat() >= hold:
        try:
            state.update(update_state(hold_until="", last_cleared_hold_until=hold))
        except Exception as e:
            logging.warning("could not clear the stale hold_until %s (%s: %s)", hold, type(e).__name__, e)
        hold = ""
    if hold and D.date().isoformat() < hold:
        return None, None, f"live trading on hold until the {hold} {be.slot_text(hold)} decision (run_state hold_until)"
    done = str(state.get("last_decision") or "")
    if done >= D.date().isoformat():
        return None, None, f"the {label} already ran (last_decision {done})"
    att = state.get("decision_attempts") or {}
    if scheduled and att.get("decision") == D.date().isoformat():
        last = _parse_ct(att.get("at"))
        if int(att.get("n", 0)) >= MAX_DECISION_ATTEMPTS:
            return None, None, (f"the {label} failed {att.get('n')} times - no more automatic retries "
                                f"(run `python run_all.py --trade` by hand once fixed)")
        if last is not None and now_ct < last + timedelta(minutes=RETRY_GAP_MIN):
            return None, None, f"the {label} failed at {last:%I:%M %p}; next retry after {last + timedelta(minutes=RETRY_GAP_MIN):%I:%M %p} CT"
    until = be.next_decision_slot(now_ct)
    sup = f"superseded at {until:%a %b %d %I:%M %p} CT" if until else ""
    if now_ct.date() == D.date() and trade_how(D, now_ct) == "session":
        return D, "session", f"{label} after {be.slot_text(D)}, regular-hours orders"
    # After a prior *session-window* failure for today's decision, do NOT auto-retry into
    # after-hours (Oct 30: main failed at 2:30, then a later retry slipped the trade to ~3:18 AH).
    # A failure that was already in the evening window may still retry evening. Manual
    # `python run_all.py --trade` (scheduled=False) is never deferred.
    prior_n = int(att.get("n", 0)) if att.get("decision") == D.date().isoformat() else 0
    prior_at = _parse_ct(att.get("at")) if prior_n >= 1 else None
    defer_evening = (scheduled and prior_at is not None and trade_how(D, prior_at) == "session")
    if now_ct.date() == D.date() and not paper_trade._past_evening_cutoff(now_ct):
        if defer_evening:
            start = next_session_start(now_ct)
            return D, "wait", (f"{label} prior session attempt failed - evening auto-retry deferred; "
                               f"runs {start:%a %b %d} {start.strftime('%-I:%M %p')} CT ({sup} if not run)")
        return D, "evening", f"{label} after {be.slot_text(D)}, extended-hours orders"
    if in_session(now_ct):
        return D, "session", f"catch-up of the missed {label} now, regular-hours limit orders ({sup} if not run)"
    start = next_session_start(now_ct)
    if until and start >= until:
        return None, None, f"missed {label}: no session before the next decision ({sup})"
    return D, "wait", (f"missed {label}: waiting for the market - "
                       f"runs {start:%a %b %d} {start.strftime('%-I:%M %p')} CT ({sup} if not run)")

def superseded_decision(now_ct, state):
    """The latest decision whose catch-up window closed without a run and was not reported yet (a Timestamp), else None.

    A decision may be caught up until the next decision slot; after that the newer decision replaces it."""
    import backtest_engine as be
    D = be.last_decision_date(now_ct)
    if D is None:
        return None
    prev = be.last_decision_date(be.decision_slot(D) - timedelta(minutes=1))
    if prev is None:
        return None
    p = prev.date().isoformat()
    if str(state.get("last_decision") or "") >= p or str(state.get("last_superseded") or "") >= p:
        return None
    return prev

TRADE_LOCK = os.path.join(REPORTS, ".trade.lock")
FILL_LOCK = os.path.join(REPORTS, ".fill_check.lock")
TRADE_LOCK_STALE_S = 6 * 3600              # a lock of a dead process, or older than this, is taken over (crashed run)

def acquire_trade_lock(path=None):
    """(True, None) when this process now owns the --trade lock; (False, reason) when another
    live --trade run holds it. The lock serializes overlapping --trade processes so two of them
    can never submit duplicate orders. A stale lock (dead PID or older than TRADE_LOCK_STALE_S)
    is taken over with a warning instead of blocking forever."""
    import errno
    path = path or TRADE_LOCK
    payload = json.dumps({"pid": os.getpid(), "at": datetime.now(CT).isoformat(timespec="seconds")})
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w") as f:
            f.write(payload)
        return True, None
    except OSError as e:
        if e.errno != errno.EEXIST:
            raise
    try:
        with open(path) as f:
            old = json.load(f)
        pid, at = int(old.get("pid", 0)), old.get("at", "")
        t = datetime.fromisoformat(at) if at else None
        if t is not None and t.tzinfo is None:
            t = t.replace(tzinfo=CT)
        age = (datetime.now(CT) - t).total_seconds() if t else float("inf")
        alive = False
        if pid > 0:
            try:
                os.kill(pid, 0)
                alive = True
            except (OSError, ProcessLookupError):
                alive = False
        if alive and age < TRADE_LOCK_STALE_S:
            return False, f"locked by live process {pid} since {at}"
        logging.warning("TRADE LOCK: taking over stale lock (pid %s, at %s)", pid, at or "?")
    except (OSError, ValueError):
        logging.warning("TRADE LOCK: taking over unreadable lock file")
    try:
        os.remove(path)
    except OSError:
        pass
    return acquire_trade_lock(path)

def release_trade_lock(path=None):
    """Release the --trade lock (best effort), but only when this process owns it: an owner finishing after a stale
    takeover must not delete its successor's live lock."""
    path = path or TRADE_LOCK
    try:
        with open(path) as f:
            if int(json.load(f).get("pid", 0)) != os.getpid():
                return                                # another run's lock (or a takeover's): leave it alone
    except (OSError, ValueError):
        return                                        # missing or unreadable: nothing verifiable to release
    try:
        os.remove(path)
    except OSError:
        pass

FILL_CHECK_AFTER = (8, 35)               # next-day fill check opens here CT (matches WINNER buy_after; was 9:00)

def next_trading_day_after(d):
    """Next NYSE trading day strictly after date d."""
    n = d + timedelta(days=1)
    while not is_trading_day(n):
        n += timedelta(days=1)
    return n

def fill_check_allowed(now_ct, pending_path=None):
    """(allowed, reason, needs_investigation): may the fill check send its limit orders now?

    A send_now file (decision-day / Monday orders staged in regular hours, daytime catch-up) at once; an evening run's
    leftovers at FILL_CHECK_AFTER on the next trading day. Only in regular hours (in_session: open to 15 min before the
    close). Superseded rows are dropped first by paper_trade.drop_superseded_orders.
    needs_investigation is True when a human must look before re-running (corrupt file, invalid date) - the caller
    must warn, write a run-log row, and exit nonzero. It is an explicit flag, not a substring of the reason, so rewording a message
    cannot silently downgrade the safety behavior."""
    import trading_pause
    paused = trading_pause.paused_reason()        # Chirag, Dec 17, 2026: kill switch
    if paused:
        return False, paused, False
    import paper_trade
    path = pending_path or paper_trade.PENDING_ORDERS_JSON
    # A corrupt backup from an earlier run must keep being reported until it is investigated and removed: the first run moved it
    # aside and exited nonzero, but without this check the next run would see "no pending file" and exit 0, silently
    # orphaning the evening's orders.
    leftovers = sorted(glob.glob(path + ".corrupt_*"))
    if leftovers:
        return False, (f"uninvestigated corrupt pending file(s) from an earlier run: "
                       f"{', '.join(leftovers)} - investigate before re-running; "
                       f"the evening's orders were NOT completed"), True
    try:
        with open(path) as f:
            pend = json.load(f)
    except OSError:
        return False, "no pending fill check (no orders awaiting completion)", False
    except ValueError:
        # A corrupt pending file must never be silently treated as "no pending orders" - back it up loudly and stop.
        bad = path + f".corrupt_{datetime.now(CT):%Y%m%d_%H%M%S}"
        try:
            os.replace(path, bad)
        except OSError:
            bad = path
        return False, (f"the pending fill-check file is corrupt (moved to {bad}) - investigate it "
                       f"before re-running; the evening's orders were NOT completed"), True
    if not isinstance(pend, dict) or not pend.get("orders"):
        return False, "no pending fill check (order list is empty)", False
    try:
        evening = datetime.fromisoformat(pend["evening_date"]).date()
    except (KeyError, ValueError, TypeError):
        return False, ("the pending fill-check file has no valid evening_date - investigate "
                       "Reports/live_pending_orders.json before re-running"), True
    if not pend.get("send_now"):
        d = next_trading_day_after(evening)
        earliest = datetime(d.year, d.month, d.day, FILL_CHECK_AFTER[0], FILL_CHECK_AFTER[1], tzinfo=CT)
        if now_ct < earliest:
            return False, (f"fill check for the {evening:%a %b %d} run opens "
                           f"{earliest:%a %b %d %-I:%M %p} CT"), False
    if not in_session(now_ct):
        return False, (f"{now_ct:%a %b %d %I:%M %p} CT is outside regular hours (open to 15 min before the close) "
                       f"- the orders wait for the next session"), False
    return True, "ok", False

def refresh_idle(now_ct):
    """Why the signal refresh (run_all.py --quick --scheduled, started by daily_step; never --trade) does nothing now,
    else None. It refreshes only a trading day that is not a decision day (the 2:30 PM decision run refreshes those) and
    only once the day's bar is final for it (after 4:05 PM ET = 3:05 PM CT), so it never overlaps a decision run."""
    if not is_trading_day(now_ct.date()):
        return "market closed today (weekend or holiday) - nothing to refresh"
    if decision_day(now_ct.date()):
        import backtest_engine as be
        return f"decision day - the {be.slot_text(now_ct.date())} decision run refreshes the dashboard"
    if (now_ct.astimezone(ET).hour, now_ct.astimezone(ET).minute) < REFRESH_BAR_ET:
        return "today's daily bar is not final yet (after 4:05 PM ET = 3:05 PM CT)"
    return None

DAILY_LOCK = os.path.join(REPORTS, ".daily_step.lock")

def daily_idle(now_ct, state):
    """Why the after-close step (daily_step) does nothing now, else None: it runs once per trading day, from 3:05 PM CT
    (today's bar final for it, 4:05 PM ET), never 4:05-4:30 PM CT (Alpaca books deposits about 4:15 PM CT)."""
    if not is_trading_day(now_ct.date()):
        return "market closed today - no after-close step"
    if str(state.get("last_daily_date") or "") >= now_ct.date().isoformat():
        return "the after-close step (refresh + forward test) already ran today"
    et, hm = now_ct.astimezone(ET), (now_ct.hour, now_ct.minute)
    if (et.hour, et.minute) < REFRESH_BAR_ET:
        return "the after-close step starts at 3:05 PM CT (today's final bar)"
    if DEPOSIT_QUIET_CT[0] <= hm < DEPOSIT_QUIET_CT[1]:
        return "4:05-4:30 PM CT: Alpaca books deposits about 4:15 PM CT - the after-close step waits until 4:30"
    return None

def daily_step(now_ct, run=subprocess.run):
    """The after-close part of the one daily run (the evening job: Mon-Fri 3:05 PM CT, plus its wake / 30-min starts):
      1. the signal refresh, run_all.py --quick --scheduled: main_signal_analysis.ipynb with today's final bar on a
         trading day that is not a decision day (Mon-Thu since Nov 9, 2026; no paid APIs, never orders). On a decision day the
         2:30 PM run already wrote the day's rows, so it idles;
      2. the forward test, forward_test.py --record: the paper strategies' day + the account row (read-only GETs, never
         orders), after the refresh, so both read the same Reports/signal_analysis.csv;
      3. manual_trade.py update-blocks: today's close becomes each new manual buy block's reference close, and a block
         whose price reached block_until_price is removed (Reports/manual_block.json; never orders).
    Each part writes its own run-log row on a problem; the day is marked done (run_state last_daily_date) once both
    ran, so a failure waits for the next trading day (the forward test catches up missed strategy days). Returns 0."""
    locked, why = acquire_trade_lock(DAILY_LOCK)
    if not locked:
        print(f"idle: {now_ct:%a %b %d %I:%M %p} CT - the after-close step is already running ({why})", flush=True)
        return 0
    try:
        print(f"after-close step {now_ct:%a %b %d %I:%M %p} CT: signal refresh (non-decision days), then forward test",
              flush=True)
        refresh = run([sys.executable, os.path.join(ROOT, "run_all.py"), "--quick", "--scheduled"], cwd=ROOT)
        forward = run([sys.executable, os.path.join(ROOT, "forward_test.py"), "--record"], cwd=ROOT)
        run([sys.executable, os.path.join(ROOT, "manual_trade.py"), "update-blocks"], cwd=ROOT)   # never orders
        update_state(last_daily_date=now_ct.date().isoformat())
        print(f"after-close step done (refresh exit {refresh.returncode}, forward test exit {forward.returncode})",
              flush=True)
    finally:
        release_trade_lock(DAILY_LOCK)
    return 0

def fill_check_idle(now_ct):
    """Plain reason when a scheduled fill check has nothing to do now (then it writes no log and no run-log row),
    else None (orders to send, superseded rows to drop, or a problem to report)."""
    import paper_trade
    if paper_trade.superseded_orders(now_ct):
        return None
    ok, reason, needs_investigation = fill_check_allowed(now_ct)
    return None if ok or needs_investigation else reason

def next_full_update(now_ct, state):
    """Plain text: when `python run_all.py` will next do the full online update by itself."""
    import backtest_engine as be
    for k in range(0, 14):
        day = (now_ct + timedelta(days=k)).date()
        if not decision_day(day):
            continue
        d = be.decision_slot(day)
        if d < now_ct:
            continue
        if day.isoformat() == state.get("last_full_date"):
            continue
        when = "today" if day == now_ct.date() else f"{d:%a %b} {d.day}"
        return f"{when} after {be.slot_text(day)}"
    return "the next decision day after its decision slot"

# ----------------------------------------------------------------------------- execution
def setup_logging():
    """Log to the console and to Reports/logs/run_<time>.log (keeps the newest KEEP_LOGS logs; other logs over 5 MB
    are cut to their last 1 MB)."""
    os.makedirs(LOG_DIR, exist_ok=True)
    with contextlib.suppress(FileNotFoundError):        # the morning and evening jobs can start (and prune) together
        for old in sorted(glob.glob(os.path.join(LOG_DIR, "run_*.log")))[:-KEEP_LOGS + 1]:
            os.remove(old)
        for big in glob.glob(os.path.join(LOG_DIR, "*.log")) + glob.glob(os.path.join(LOG_DIR, "*.err")):
            if os.path.getsize(big) > 5_000_000:        # launchd/dashboard logs only grow: keep their last 1 MB
                with open(big, "rb") as f:
                    f.seek(-1_000_000, 2)
                    tail = f.read()
                with open(big, "wb") as f:              # launchd appends (O_APPEND), so it keeps writing at the end
                    f.write(tail)
    path = os.path.join(LOG_DIR, f"run_{datetime.now():%Y%m%d_%H%M%S}.log")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", force=True,
                        handlers=[logging.FileHandler(path), logging.StreamHandler(sys.stdout)])
    return path

def run_cmd(cmd, env):
    """Run a subprocess, stream its output into the log. Returns (exit code, captured output text)."""
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in proc.stdout:
        lines.append(line)
        if line.strip():
            logging.info("    %s", line.rstrip())
    return proc.wait(), "".join(lines)

def run_notebook(path, env):
    """Execute a notebook in place with nbconvert."""
    return run_cmd([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    f"--ExecutePreprocessor.timeout={NB_TIMEOUT}", path], env)

def read_calls(path):
    """Sum the API request counts the steps appended to `path` (one JSON dict per line).

    A corrupt line (e.g. a notebook killed mid-write) is skipped, never fatal: this runs in the
    final summary, after the trade, so it must not turn a good run into a reported failure."""
    calls = {}
    if db.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    items = json.loads(line).items()
                except ValueError:
                    continue
                for k, v in items:
                    try:
                        calls[k] = calls.get(k, 0) + int(v)
                    except (TypeError, ValueError):
                        continue
        os.remove(path)
    return calls

def validate():
    """Every report the app reads exists and has its columns. Returns a list of problems."""
    import pandas as pd
    problems = []
    for name, cols in REQUIRED.items():
        path = os.path.join(REPORTS, name)
        if not db.exists(path):
            problems.append(f"{name}: missing")
            continue
        df = db.read_csv(path, nrows=200)
        missing = [c for c in cols if c not in df.columns]
        if missing:
            problems.append(f"{name}: missing columns {missing}")
        elif df.empty and name != "news_cleaned_df.csv":
            problems.append(f"{name}: no rows")
    xlsx = os.path.join(REPORTS, "complete_company_analysis.xlsx")
    if not db.exists(xlsx):
        problems.append("complete_company_analysis.xlsx: missing")
    else:
        latest = pd.read_excel(xlsx, sheet_name="2_Latest_Quarter_Complete", nrows=5)
        missing = [c for c in XLSX_COLUMNS if c not in latest.columns]
        if missing:
            problems.append(f"complete_company_analysis.xlsx: missing columns {missing}")
    sig_path = os.path.join(REPORTS, "signal_analysis.csv")
    if db.exists(sig_path):
        sig = db.read_csv(sig_path, usecols=["Date", "Symbol"])
        if sig.duplicated(["Date", "Symbol"]).any():
            problems.append("signal_analysis.csv: duplicate (Date, Symbol) rows")
    logging.info("  %d report files checked, %d problem(s)", len(REQUIRED) + 1, len(problems))
    return problems

def wait_for_final_bar(mode):
    """Full mode on a decision day: wait for today's completed daily bar (final after 4:30 PM ET) when it is under
    20 min away. Longer waits are skipped on purpose: the scheduled 2:30 PM CT run trades off the 2:30 PM decision
    bar (Reports/decision_bars.csv), so only late full runs sit out the last minutes."""
    now = datetime.now(ET)
    ready = now.replace(hour=BAR_FINAL_ET[0], minute=BAR_FINAL_ET[1] + 1, second=0, microsecond=0)
    if mode != "full" or now >= ready or not is_trading_day(now.date()):
        return
    wait = (ready - now).total_seconds()
    if wait > 20 * 60:
        return
    logging.info("  waiting %.0f min for today's final daily bar (after 4:30 PM ET = 3:30 PM CT) ...", wait / 60)
    time.sleep(wait)

def data_summary():
    """(data date, decision lines, next-decision line) from the pipeline outputs."""
    out = {"data_date": None, "decisions": [], "next": None, "rules": None}
    path = os.path.join(REPORTS, "strategy_midweek_check.csv")
    if db.exists(path):
        m = db.read_csv(path)
        if len(m):
            # A malformed report must degrade the summary, never crash the pipeline (validate already flags it).
            get = lambda c: m[c].iloc[0] if c in m.columns else None
            as_of = get("As_Of")
            out.update(data_date=str(as_of)[:10] if as_of is not None else None,
                       next=get("Next_Message"), rules=get("Rules"))
            if "Message" in m.columns:
                tag = "Action" if "Action" in m.columns else ("Status" if "Status" in m.columns else None)
                out["decisions"] = [
                    f"{'>> ' if getattr(r, 'Is_Latest', False) else '   '}{getattr(r, 'Message', '')}"
                    + (f" [{getattr(r, tag)}]" if tag and getattr(r, tag, None) is not None else "")
                    for r in m.itertuples()]
    return out

def plan_steps(a, mode):
    """The steps to run for this mode and the command-line filters (--only / --from / opt-in flags)."""
    names = [s[0] for s in STEPS]
    sel = []
    for i, step in enumerate(STEPS):
        name, _, _, when = step
        if a.only:
            if name == a.only:
                sel.append(step)
            continue
        if a.start and i < names.index(a.start):
            continue
        if getattr(a, "support", False) != (when == "support"):
            continue                                        # --support runs only its steps; other runs never do
        if when == "full" and mode != "full":
            continue
        if when not in ("full", "always") and not getattr(a, when):
            continue
        sel.append(step)
    return sel

def _hold_sleep_assertion():
    """Keep the Mac awake for the whole pipeline run (best-effort).

    A system sleep pauses the pipeline mid-step: on 2026-09-28 the sentiment
    step took 7415 s instead of the usual ~192 s, almost all of it frozen.
    `caffeinate -i` blocks idle system sleep, `-s` keeps the system awake on AC
    power (the display may still sleep), `-t 7200` caps the assertion at 2 h so
    an orphaned process can never hold the Mac awake forever. Released via atexit.
    """
    if sys.platform != "darwin":
        return
    try:
        import atexit
        p = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-s", "-t", "7200"])
        atexit.register(p.terminate)
        logging.info("  sleep assertion held (caffeinate pid %d, 2 h cap)", p.pid)
    except Exception as e:
        logging.info("  sleep assertion unavailable (%s) - keep the Mac awake manually", e)

def main(argv=None):
    """Command-line entry point: pick the mode, run the steps, validate the outputs, write the summary."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--full", action="store_true", help="force the full online update now")
    p.add_argument("--quick", action="store_true", help="force quick mode (main signal analysis only, no quota APIs)")
    p.add_argument("--force-news", action="store_true", help="allow NewsAPI even if it ran within the last 24 h")
    p.add_argument("--force-fundamentals", action="store_true", help="allow a second Alpha Vantage rotation the same day")
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit (nothing runs, nothing is written)")
    p.add_argument("--only", choices=[s[0] for s in STEPS], help="run just this step")
    p.add_argument("--from", dest="start", choices=[s[0] for s in STEPS], help="start at this step (mode rules still apply)")
    p.add_argument("--keep-going", action="store_true", help="continue after a failed step (still exits 1)")
    p.add_argument("--list", action="store_true", help="list the steps and exit")
    p.add_argument("--trade", action="store_true",
                   help="after the pipeline, auto-trade the Alpaca LIVE account (REAL MONEY) from the fresh signals "
                        "(pulls live positions + equity, submits extended-hours DAY limit orders; LIVE only)")
    p.add_argument("--fill-check", action="store_true",
                   help="morning fill check: complete the previous evening's unfilled extended-hours orders "
                        "with regular-hours limit orders (no notebooks run; LIVE - real money)")
    p.add_argument("--scheduled", action="store_true",
                   help="launchd runs: nothing due -> one 'idle:' line (no log); --trade retries a failed decision <= 3 times "
                        "and from 3:05 PM CT runs the after-close step (refresh + forward test) once a day; alone (with "
                        "--quick) = that step's signal refresh on non-decision days")
    p.add_argument("--support", action="store_true",
                   help="only the supporting data refresh (fundamentals, processing, sentiment, earnings; quota APIs with "
                        "their guards); the launchd com.stockanalysis.support job. Never trades")
    p.add_argument("--now", help=argparse.SUPPRESS)          # tests: pretend it is this CT time ("2026-09-28 15:40")
    p.add_argument("--no-resume", action="store_true", help="do not resume from a previous failed run's checkpoint")
    a = p.parse_args(argv)
    if a.full and a.quick:
        p.error("--full and --quick exclude each other")
    if a.trade and a.fill_check:
        p.error("--trade and --fill-check exclude each other")
    if a.support and (a.trade or a.fill_check or a.quick or a.only or a.start):
        p.error("--support runs the supporting data steps alone (no --trade / --fill-check / --quick / --only / --from)")
    if a.list:
        for name, kind, target, when in STEPS:
            print(f"{name:14s} {kind:9s} {target or 'report checks':40s} {when if when in ('full', 'always') else '--' + when}")
        return 0

    now = datetime.fromisoformat(a.now).replace(tzinfo=CT) if a.now else datetime.now(CT)
    t_wall = time.time()
    run_id = f"{now:%Y%m%d_%H%M%S}_{os.getpid()}"        # identifies this run in the watchdog checkpoint
    saved_argv = list(argv) if argv is not None else list(sys.argv[1:])
    _ckpt_on = a.now is None               # --now is the tests' fake clock: test runs never touch the real checkpoint

    def ckpt_write(*a_, **k_):
        if _ckpt_on:
            write_checkpoint(*a_, **k_)

    def ckpt_clear():
        if _ckpt_on:
            clear_checkpoint()

    def clock():
        """The run's clock as ISO text (= real time unless --now is given)."""
        return (now + timedelta(seconds=time.time() - t_wall)).isoformat(timespec="seconds")
    state = load_state()
    D, how, gate_why, gone = None, None, "", None
    if a.trade:
        D, how, gate_why = decision_gate(now, state, scheduled=a.scheduled and not a.start)
        if how not in ("evening", "session"):
            bD, bhow, bwhy = buy_after_gate(now, state, scheduled=a.scheduled and not a.start)
            if bhow in ("buy", "wait"):
                D, how, gate_why = bD, bhow, bwhy
        import trading_pause
        gone = None if trading_pause.is_paused() else superseded_decision(now, state)   # paused: no missed-decision rows
        if gone is not None and not a.dry_run:
            logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)   # before the run log
            state.update(report_superseded(gone, now))
        if a.scheduled and how in (None, "wait") and not a.dry_run:
            # Missed-decision waits get one run-log row; deferred-buy waits stay quiet until buy_after.
            if how == "wait" and D is not None and "deferred buys" not in str(gate_why):
                state.update(report_waiting(D, gate_why, state))
            print(f"idle: {now:%a %b %d %I:%M %p} CT - {gate_why}", flush=True)   # launchd wake/interval run: no log
            if a.now is None and not a.start and daily_idle(now, state) is None:   # the after-close step (real clock)
                return daily_step(now)
            return 0
    if a.support and a.scheduled and not a.dry_run:
        idle = support_idle(now, a.now is None)
        if idle:
            print(f"idle: {now:%a %b %d %I:%M %p} CT - {idle}", flush=True)
            return 0
    if a.scheduled and not a.trade and not a.fill_check and not a.support:   # the signal refresh (daily_step): no orders
        idle = refresh_idle(now)
        if idle is None:                                       # the notebook takes today's bar from 4:05 PM ET
            import backtest_engine as be
            os.environ[be.BAR_FINAL_ENV] = str(be.AFTER_CLOSE_BAR_MIN)
        if idle is None and _ckpt_on and not a.dry_run:        # a trade run holds the lock: never run beside it
            free, held_by = acquire_trade_lock()
            if free:
                release_trade_lock()
            else:
                idle = f"a trade run is in progress ({held_by})"
        if idle:
            print(f"idle: {now:%a %b %d %I:%M %p} CT - {idle}", flush=True)
            return 0
    if a.fill_check and a.scheduled and not a.dry_run:
        idle = fill_check_idle(now)
        if idle:
            print(f"idle: {now:%a %b %d %I:%M %p} CT - {idle}", flush=True)
            return 0
    if how == "buy":
        mode, why = "full", f"deferred Monday buys for {D:%a %b %d}: full pipeline then buy"
    else:
        mode, why = choose_mode(now, state, a.full, a.quick, decision=D if how == "session" else None)
    if a.support:
        mode, why = "full", "--support: supporting data refresh"
    if a.only in {"fundamentals", "sentiment", "earnings"}:
        if a.quick:
            p.error(f"--only {a.only} needs quota APIs, which --quick forbids - drop --quick or pick a non-quota step")
        mode, why = "full", f"--only {a.only}"
    steps = plan_steps(a, mode)
    skip = {}
    if any(s[0] == "sentiment" for s in steps):
        ok, reason = news_allowed(now, state, a.force_news)
        if not ok:
            skip["sentiment"] = reason
    if any(s[0] == "fundamentals" for s in steps):
        ok, reason = fundamentals_allowed(now, state, a.force_fundamentals)
        if not ok:
            skip["fundamentals"] = reason

    # Resume from checkpoint: if a previous run failed today at a critical step,
    # skip the steps that already succeeded and restart from the failed step.
    # This avoids re-running (and re-paying for) quota APIs after a transient failure.
    # Never resumes from a trade-phase failure (money-adjacent); the watchdog handles those.
    if _ckpt_on and not a.no_resume:
        ckpt = read_checkpoint()
        ckpt_failed = ckpt.get("failed_step")
        if ckpt_failed and ckpt.get("phase") == "steps":
            try:
                ckpt_time = datetime.fromisoformat(ckpt.get("updated_at", ""))
                ckpt_today = ckpt_time.date() == now.date()
            except (ValueError, TypeError):
                ckpt_today = False
            ckpt_mode = ckpt.get("mode")
            # Only resume same-day, same-mode checkpoints with no decision slot (2:30 PM CT) since them - a newer
            # decision needs fresh signals; stale or mismatched ones are ignored
            # (the plan printout below lists each resumed step as "SKIP - resumed ...")
            import backtest_engine as be
            if ckpt_today and ckpt_mode == mode and (be.next_decision_slot(ckpt_time) or now) >= now:
                for done_name in ckpt.get("steps_done", []):
                    if done_name not in skip:
                        skip[done_name] = f"resumed - already completed in failed {ckpt_time:%I:%M %p} run"

    if a.dry_run:
        logging.basicConfig(level=logging.INFO, format="%(message)s", force=True, stream=sys.stdout)
        log_path = None
    else:
        log_path = setup_logging()
    logging.info("run_all | %s CT | mode %s (%s)%s", f"{now:%a %b %d %I:%M %p}", mode.upper(), why,
                 " | DRY RUN - nothing runs" if a.dry_run else "")
    for name, kind, target, _ in ([] if a.fill_check else steps):     # a fill check runs no notebooks
        extra = f"  [{EXPECTED_CALLS[name]} calls]" if name in EXPECTED_CALLS and name not in skip else ""
        logging.info("  %-13s %s%s", name, f"SKIP - {skip[name]}" if name in skip else (target or "report checks"), extra)
    if a.trade:
        logging.info("  %-13s %s", "trade", "paper_trade.auto_trade  [Alpaca LIVE (REAL MONEY): reads positions+equity, " + (
            "sends regular-hours limit orders now, 2-decimal shares]" if how == "session" else
            "submits whole-share extended-hours DAY limit orders; the 9 AM check sends the fractional rest]"))
    if a.fill_check:
        logging.info("  %-13s %s", "fill-check", "paper_trade.complete_unfilled_orders  [Alpaca LIVE (REAL MONEY): completes unfilled evening orders]")
    if a.trade:
        if gone is not None:
            logging.info("SUPERSEDED: the %s decision never ran and its window closed - skipped (run-log row)", gone.date())
        logging.info("TRADE: %s%s", {"evening": "due - ", "session": "due now - ", "buy": "due - "}.get(how, "nothing to do - "), gate_why)
        if how not in ("evening", "session", "buy"):
            return 0
    if a.dry_run:
        return 0

    if a.trade:
        locked, lock_reason = acquire_trade_lock()
        if not locked:
            logging.info("TRADE LOCK: %s - another --trade run is already in progress; exiting.", lock_reason)
            logging.info("Nothing ran - the other --trade run owns this window.")
            return 0
        state = load_state()                               # re-read under the lock: never run a decision twice
        if how == "buy":
            pending = str(state.get("buys_pending_for") or "")
            if pending != D.date().isoformat() or str(state.get("buys_done_for") or "") >= pending:
                release_trade_lock()
                logging.info("TRADE: deferred buys for %s not pending (already done or cleared) - nothing to do", D.date())
                return 0
        elif str(state.get("last_decision") or "") >= D.date().isoformat():
            release_trade_lock()
            logging.info("TRADE: the %s decision already ran (another run finished it) - nothing to do", D.date())
            return 0
        if a.scheduled and not a.start and how != "buy":   # launchd attempts count toward MAX_DECISION_ATTEMPTS
            att = state.get("decision_attempts") or {}
            n = int(att.get("n", 0)) + 1 if att.get("decision") == D.date().isoformat() else 1
            state.update(update_state(decision_attempts={"decision": D.date().isoformat(), "n": n, "at": clock()}))

    if a.fill_check:
        locked, lock_reason = acquire_trade_lock(FILL_LOCK)
        if not locked:
            logging.info("FILL CHECK LOCK: %s - another fill check is running; exiting.", lock_reason)
            return 0
        try:
            return _fill_check(now, run_id, saved_argv, mode, state, ckpt_write, ckpt_clear, clock, a.scheduled)
        finally:
            release_trade_lock(FILL_LOCK)

    if a.support:
        if not acquire_trade_lock(SUPPORT_LOCK)[0]:
            logging.info("SUPPORT LOCK: another --support run is in progress; exiting.")
            return 0
        try:
            return _pipeline(a, now, run_id, saved_argv, mode, why, steps, skip, state, log_path, ckpt_write, ckpt_clear,
                             clock, D, how)
        finally:
            release_trade_lock(SUPPORT_LOCK)
    rc = _pipeline(a, now, run_id, saved_argv, mode, why, steps, skip, state, log_path, ckpt_write, ckpt_clear, clock,
                   D, how)
    if a.trade and a.scheduled and a.now is None and not a.start:   # a decision run that ends after 3:05 PM CT
        later = datetime.now(CT)
        if daily_idle(later, load_state()) is None:
            daily_step(later)
    return rc

def _miss_reason(state, D, why=""):
    """Plain cause for a decision that did not trade. Prefer hold_until over the old 'asleep' guess —
    launchd idle lines already prove the Mac was awake when hold_until blocked Wed/Thu Oct 28-29.
    After hold_until is auto-cleared, last_cleared_hold_until still explains superseded days under that hold."""
    import backtest_engine as be
    hold = str(state.get("hold_until") or "")
    cleared = str(state.get("last_cleared_hold_until") or "")
    effective = hold or cleared
    if effective and D.date().isoformat() < effective:
        return (f"live trading was on hold until the {effective} {be.slot_text(effective)} decision "
                f"(run_state hold_until)")
    why = str(why or "")
    if "hold_until" in why or "on hold until" in why:
        return why.split(": ", 1)[-1] if ": " in why else why
    return "the scheduled run did not place that decision (check launchd_evening.log / hold_until / failures)"

def report_waiting(D, why, state):
    """Log once (run log row) that decision D missed its 2:30 PM CT slot and waits for the next session. Returns the
    state changes ({} when already reported)."""
    import backtest_engine as be
    if str(state.get("last_missed_notice") or "") >= D.date().isoformat():
        return {}
    rest = why.split(": ", 1)[-1]
    cause = _miss_reason(state, D, why)
    log_event("Missed decision", "warning", "no", f"The {D:%a %b %d} {be.decision_kind(D)} did not run at its "
              f"{be.slot_text(D)} slot ({cause}). {rest[:1].upper() + rest[1:]}. No money moved yet.")
    return update_state(last_missed_notice=D.date().isoformat())

def report_superseded(prev, now_ct, state=None):
    """Log once (run log row) that decision `prev` never ran and is now replaced by the newer one. Returns the new state."""
    import backtest_engine as be
    D = be.last_decision_date(now_ct)
    state = state if state is not None else load_state()
    cause = _miss_reason(state, prev)
    msg = (f"The {prev:%a %b %d} {be.decision_kind(prev)} never ran ({cause}). It was skipped at "
           f"{be.decision_slot(D):%a %I:%M %p} CT, when the {D:%a %b %d} {be.decision_kind(D)} replaced it. No money moved.")
    log_event("Missed decision", "warning", "no", msg)
    return update_state(last_superseded=prev.date().isoformat())

def _fill_check(now, run_id, saved_argv, mode, state, ckpt_write, ckpt_clear, clock, scheduled=False):
    """The --fill-check phase (under the fill-check lock). Returns the exit code."""
    import paper_trade
    paper_trade.drop_superseded_orders(now)               # a newer decision replaced them: never sent (run-log row)
    ok, reason, needs_investigation = fill_check_allowed(now)
    if not ok and needs_investigation:
        logging.warning("FILL CHECK: %s", reason)
        if scheduled and state.get("fill_problem_logged_on") == now.date().isoformat():
            return EXIT_REPORTED                          # already logged today (launchd runs every 30 min)
        log_event("Fill check", "failed", "no", "The pending order list is damaged, so nothing was sent (no money "
                  "moved). Check Alpaca, then clear the live_pending_orders files in Reports. Log: Reports/logs", reason)
        state.update(update_state(fill_problem_logged_on=now.date().isoformat()))
        return EXIT_REPORTED
    if not ok:
        logging.info("FILL CHECK: %s - nothing to do", reason)
        return 0
    logging.info("=== fill-check (paper_trade.complete_unfilled_orders, LIVE - real money)")
    ckpt_write(run_id, saved_argv, mode, [], phase="fill-check")
    try:
        results = paper_trade.complete_unfilled_orders()
        if results.empty:
            logging.info("  fill check: no pending orders")
        else:
            for r in results.itertuples():
                logging.info("  %s %-6s %s shares -> %s", r.Side, r.Symbol, r.Shares, r.Status)
        state.update(update_state(last_fill_check_at=clock()))
    except Exception as e:                                # Alpaca/network down: the pending list is kept, nothing duplicated
        logging.warning("  fill check failed: %s", e)
        if state.get("fill_problem_logged_on") != now.date().isoformat():
            log_event("Fill check", "failed", "no", "Couldn't reach Alpaca to finish the pending orders. Orders already "
                      "sent are saved and never sent twice; the rest waits. It tries again every 30 min in market hours - "
                      "nothing to do unless this keeps coming back. Log: Reports/logs", str(e))
            state.update(update_state(fill_problem_logged_on=now.date().isoformat()))
        ckpt_clear()
        return EXIT_REPORTED
    ckpt_clear()                                          # clean fill check - nothing to resume
    return 0

def _trade(D, how, failures, state, clock, ckpt):
    """The --trade phase for decision D (under the trade lock). how = 'evening' (extended-hours limit orders, completed
    by the 9 AM check), 'session' (regular-hours: orders staged then sent at once), or 'buy' (Monday after
    buy_after: pipeline already refreshed ranks; cancel the unfilled Friday limit buys, finish leftover SELLs, then
    BUYs only with the cash on hand). With buy_after the decision day sends SELLs, then the BUYs as GTC limits below
    the live price (_friday_limit_buys).
    D is marked done (run_state last_decision) only when the sleeve ledger saved (if any) and no SELL submit FAILED;
    with buy_after, Friday also sets buys_pending_for and Monday clears it via buys_done_for.
    Returns (results, meta)."""
    proceed, reason = _trade_decision(failures)
    if not proceed:
        logging.warning("=== trade skipped: %s", reason)
        failures.append("trade_skipped")
        return None, None
    ckpt()
    if reason:
        logging.warning("=== trade %s", reason)
    now_ct = datetime.fromisoformat(clock())
    if D.date() == now_ct.date() and how in ("session", "evening"):
        how = trade_how(D, now_ct)                         # the pipeline took a while: check the window again
    session = how in ("session", "buy")
    buy_session = how == "buy"
    logging.info("=== trade %s (paper_trade.auto_trade, LIVE - real money)",
                 (f"Mon buys for {D:%a %b %d} (fresh pipeline)" if buy_session else
                  (f"{D:%a %b %d} decision, regular hours" if D.date() == now_ct.date() else
                   f"catch-up of the {D:%a %b %d} decision") if how == "session" else f"{D:%a %b %d} evening"))
    import paper_trade
    if session and not _wait_for_lock(FILL_LOCK):
        logging.warning("  a fill check has held its lock for 10 min - trade not started (retried by the next run)")
        failures.append("trade")
        return None, None
    try:
        if buy_session:
            logging.info("=== cancel the unfilled Friday limit buys (cancel_ah_buys) before Monday buys")
            import cancel_ah_buys
            try:
                canceled, still_open = cancel_ah_buys.cancel_due()
            except Exception as e:
                canceled, still_open = [], [f"error: {e}"]
            for r in canceled:
                logging.info("  %-6s %s", r["symbol"], r["status"])
            if still_open:
                logging.warning("  cancel not confirmed (%s) - Monday buys wait for the next run", ", ".join(still_open))
                failures.append("trade")
                return None, None
            logging.info("=== finish any leftover Friday SELLs before Monday buys")
            try:
                left = paper_trade.complete_unfilled_orders()
                if left is not None and not left.empty:
                    for r in left.itertuples():
                        logging.info("  %s %-6s %s shares -> %s", r.Side, r.Symbol, r.Shares, r.Status)
            except Exception as e:
                logging.warning("  leftover fill before buys failed: %s - continuing to plan buys", e)
        try:
            sells_only = (not buy_session) and paper_trade.buy_after_hm() is not None
            _orders, meta, results = paper_trade.auto_trade(
                target="auto", decision=D, session=session, sells_only=sells_only,
                buys_only=buy_session, defer_buys=False if buy_session else None)
        except Exception as e:
            logging.warning("  trade failed: %s", e)
            failures.append("trade")
            return None, {"error": str(e)}
        st_, side = results["Status"].astype(str), results["Side"]
        n_fail = int(st_.str.startswith("FAILED").sum())
        n_fail_sell = int(((st_.str.startswith("FAILED")) & (side.astype(str).str.upper() == "SELL")).sum())
        n_sent = int((~st_.str.startswith(("SKIP", "FAILED", "WAITING"))).sum())
        ledger_ok = bool(meta.get("ledger_saved", True))
        logging.info("  trade: %d buys, %d sells, %d skipped, %d failed, %d submitted/staged (target=%s, as_of=%s, "
                     "ledger_saved=%s) -> Reports/live_orders_log.csv",
                     int((side == "BUY").sum()), int((side == "SELL").sum()),
                     int(st_.str.startswith("SKIP").sum()), n_fail, n_sent, meta["source"], meta["as_of"], ledger_ok)
        # Mark decision done only when the sleeve ledger saved (if any) and no critical SELL failed.
        # FAILED rows are staged for the 9 AM fill-check; a missing ledger must not look "done".
        if buy_session:
            if not ledger_ok:
                logging.warning("  Monday buys for %s NOT marked done - sleeve ledger save failed", D.date())
                failures.append("trade")
            elif n_fail_sell:
                logging.warning("  Monday buys for %s NOT marked done - %d SELL submit(s) FAILED", D.date(), n_fail_sell)
                failures.append("trade_partial")
            else:
                state.update(update_state(buys_pending_for="", buys_done_for=D.date().isoformat(),
                                          **({"last_trade_at": clock()} if n_sent else {})))
                logging.info("  Monday buys for %s done (buys_done_for) - pipeline list sent", D.date())
                if n_fail:
                    failures.append("trade_partial")
        elif not ledger_ok:
            logging.warning("  decision %s NOT marked done - sleeve ledger save failed", D.date())
            failures.append("trade")
        elif n_fail_sell:
            logging.warning("  decision %s NOT marked done - %d SELL submit(s) FAILED (staged for fill-check)",
                            D.date(), n_fail_sell)
            failures.append("trade_partial")
            if n_sent:
                state.update(update_state(last_trade_at=clock()))
        else:
            done = {"last_decision": D.date().isoformat()}
            if n_sent:
                done["last_trade_at"] = clock()
            if paper_trade.buy_after_hm() is not None:
                done["buys_pending_for"] = D.date().isoformat()
                logging.info("  decision %s sells done - buys wait for Mon pipeline (buys_pending_for)", D.date())
            else:
                logging.info("  decision %s done (run_state last_decision) - it never runs again", D.date())
            state.update(update_state(**done))
            if n_fail:
                failures.append("trade_partial")
        if session and n_sent:
            logging.info("=== send now (paper_trade.complete_unfilled_orders: regular-hours limit orders at the live quote, 2 decimals)")
            try:
                meta["sent_now"] = paper_trade.complete_unfilled_orders()
                for r in meta["sent_now"].itertuples():
                    logging.info("  %s %-6s %s shares -> %s", r.Side, r.Symbol, r.Shares, r.Status)
                state.update(update_state(last_fill_check_at=clock()))
            except Exception as e:                          # still pending (send_now): the fill-check job retries
                logging.warning("  sending failed: %s - the orders stay in Reports/live_pending_orders.json", e)
                failures.append("send_now")
        if meta.get("deferred_buys") and D.date() == now_ct.date():
            _friday_limit_buys(D, meta, failures)
        return results, meta
    finally:
        if session:
            release_trade_lock(FILL_LOCK)

def _friday_limit_buys(D, meta, failures):
    """Decision day with buy_after: once the SELLs settle (bounded wait), every planned BUY as a GTC + extended-hours
    limit WINNER['buy_limit_discount'] below the live price, sized on the freed cash; unfilled ones are canceled at the
    next session's 8:30 AM CT (cancel_ah_buys), 5 min before the Monday buys."""
    import backtest_engine as be
    import paper_trade
    import place_ah_buys
    from alpaca.trading.enums import OrderSide, QueryOrderStatus
    from alpaca.trading.requests import GetOrdersRequest
    rows, disc = meta["deferred_buys"], be.WINNER["buy_limit_discount"]
    cancel_at = paper_trade.next_buy_open(D.date()) - timedelta(minutes=5)
    logging.info("=== %d limit buys %.1f%% below the live price (GTC + extended hours, canceled %s CT if unfilled)",
                 len(rows), disc * 100, cancel_at.strftime("%a %b %d %-I:%M %p"))
    try:
        client = paper_trade.paper_trading_client()
        sells = client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, side=OrderSide.SELL))
        paper_trade._wait_for_terminal_all(client, [str(o.id) for o in sells])
        live = paper_trade.current_prices([r["symbol"] for r in rows])
        meta["friday_buys"] = place_ah_buys.place_limit_buys(
            client, [{**r, "ref": live.get(r["symbol"]) or r["price"]} for r in rows], disc, cancel_at, "live-gtc")
    except Exception as e:
        logging.warning("  Friday limit buys failed: %s - Monday 8:35 buys the list with the cash on hand", e)
        failures.append("friday_buys")
        return
    for r in meta["friday_buys"]:
        logging.info("  BUY %-6s %s @ $%.2f -> %s", r["symbol"], r["qty"], r["limit"], r["status"])
    if any(r["status"].startswith("FAILED") for r in meta["friday_buys"]):
        failures.append("friday_buys")

def _wait_for_lock(path, minutes=10):
    """Take the lock at `path`, waiting up to `minutes` for a running holder (e.g. a fill check) to finish."""
    for _ in range(minutes * 6):
        if acquire_trade_lock(path)[0]:
            return True
        time.sleep(10)
    return False

def _pipeline(a, now, run_id, saved_argv, mode, why, steps, skip, state, log_path, ckpt_write, ckpt_clear, clock,
              D=None, how=None):
    """The notebook steps, the optional live sync and the --trade phase, then the summary. Returns the exit code."""
    label, errors = ("Support data refresh" if getattr(a, "support", False) else run_label(D, how, now)), []
    if a.now is None:  # real runs only - the tests' fake clock never holds a sleep assertion
        _hold_sleep_assertion()
    env = dict(os.environ)
    env["PIPELINE_SENTIMENT_MODE"] = "online" if mode == "full" else "offline"
    env["PIPELINE_EARNINGS_MODE"] = "online" if mode == "full" else "offline"
    env["PIPELINE_NEWS_APPROVED"] = "1"                     # the runner's 24 h guard has been applied
    env.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")
    env["PIPELINE_CALLS_FILE"] = calls_file = os.path.join(LOG_DIR, f"api_calls_{os.getpid()}.jsonl")
    ran, failures, t_start = [], [], time.time()
    for name, kind, target, _ in steps:
        if name in skip:
            logging.info("=== %s: skipped (%s)", name, skip[name])
            continue
        if name == "main" and how not in ("session", "buy"):  # catch-up / Mon buys use the last complete bar
            wait_for_final_bar("full" if how == "evening" else mode)
        if name == "fundamentals":
            state.update(update_state(last_fundamentals_date=now.date().isoformat()))
        t0, started = time.time(), clock()
        logging.info("=== %s (%s)", name, target or "report checks")
        out, problems = "", []
        try:
            if kind == "script":
                rc, out = run_cmd([sys.executable, target], env)
            elif kind == "notebook":
                rc, out = run_notebook(target, env)
            else:
                problems = validate()
                for prob in problems:
                    logging.error("  %s", prob)
                rc = 1 if problems else 0
        except Exception as e:                              # e.g. jupyter missing
            logging.exception("step %s crashed: %s", name, e)
            rc = 1
        ran.append((name, rc == 0, time.time() - t0))
        ckpt_write(run_id, saved_argv, mode, [n for n, ok, _ in ran if ok],
                   failed_step=name if rc != 0 else None, phase="steps")
        if name == "sentiment" and (rc == 0 or read_calls(calls_file).get("newsapi", 0) > 0):
            # (Nov 4, 2026) a failed run that already spent NewsAPI calls is stamped too, so no same-day retry re-spends them
            # Stamp the NewsAPI 24 h guard on success. The notebook only stamps when run by hand
            # (PIPELINE_NEWS_APPROVED=1 under the pipeline, so it never stamps there) - without this,
            # last_news_at goes stale and the guard can't skip a same-day retry, burning 97 NewsAPI calls.
            # The step's START time: the daily support slots are 24 h 07 min apart, so tomorrow's guard sees > 24 h.
            state.update(update_state(last_news_at=started))
        logging.info("--- %s %s (%.0fs)", name, "OK" if rc == 0 else f"FAILED (exit {rc})", time.time() - t0)
        if rc != 0:
            failures.append(name)
            errors.append(_notebook_error_summary(out, target) if kind == "notebook" else
                          f"{name}: {'; '.join(problems) if problems else f'exit code {rc}'}")
            if _stop_on_failure(name, a.keep_going):
                break
            elif name in OPTIONAL_STEPS:
                logging.warning("=== %s failed but is optional - continuing with the last good tables", name)
    # A full update counts when its critical steps (main/validate) succeeded, even if
    # optional upstream steps failed - the main signals are fresh.
    done = {"last_run_at": clock(), "last_mode": mode}
    if mode == "full" and not _critical_failures(failures) and not a.only and not a.start and not getattr(a, "support", False):
        done.update(last_full_date=now.date().isoformat(), last_full_at=clock())
    state.update(update_state(**done))

    trade_results, trade_meta = None, None
    if a.trade:
        try:
            trade_results, trade_meta = _trade(D, how, failures, state, clock, lambda: ckpt_write(
                run_id, saved_argv, mode, [n for n, ok, _ in ran if ok], phase="trade"))
        finally:
            release_trade_lock()

    # ------------------------------------------------------------------ summary
    info, calls = data_summary(), read_calls(calls_file)
    crit = _critical_failures(failures)
    logging.info("")
    logging.info("=" * 78)
    logging.info("SUMMARY  %s mode (%s), %.0f s%s", mode.upper(), why, time.time() - t_start,
                 f"  |  FAILED at: {', '.join(crit)}" if crit
                 else (f"  |  warnings: {', '.join(failures)}" if failures else ""))
    logging.info("  Ran:     %s", ", ".join(f"{n} {'ok' if ok else 'FAILED'}" for n, ok, _ in ran) or "nothing")
    if skip:
        logging.info("  Skipped: %s", "; ".join(f"{k} ({v.split(' - ')[0]})" for k, v in skip.items()))
    quota = {k: v for k, v in calls.items() if k in ("newsapi", "finnhub", "alphavantage")}
    logging.info("  API calls used: %s", ", ".join(f"{k} {v}" for k, v in quota.items()) if quota
                 else "none (Alpaca market-data bars only)")
    if trade_results is not None and not trade_results.empty:
        logging.info("  %s", trade_summary(trade_results, (trade_meta or {}).get("sent_now")))
    if info["data_date"]:
        logging.info("  Data through %s  |  rules %s", info["data_date"], info["rules"])
        for line in info["decisions"][-3:]:
            logging.info("  %s", line)
    if info["next"]:
        logging.info("  %s", info["next"])
    logging.info("  Next full online update: %s  |  log %s", next_full_update(now, state), os.path.relpath(log_path, ROOT))
    logging.info("=" * 78)
    end, why_failed = datetime.fromisoformat(clock()), "; ".join(errors)
    if crit and a.trade:
        log_event(label, "failed", *trade_failure_text(D, crit, (trade_meta or {}).get("error"), state, a.scheduled),
                  why_failed)
    elif crit:
        log_event(label, "failed", "no", f"{label} stopped at {_hm(end)}: the {', '.join(crit)} step failed. No trades "
                  f"ran, no money moved. Log: Reports/logs", why_failed)
    else:
        log_event(label, "warning" if failures else "ok",
                  *finished_text(label, end, ran, failures, a.trade, how, trade_results, (trade_meta or {}).get("sent_now")),
                  why_failed)
    if not crit:
        ckpt_clear()            # clean run (warnings ok) - the watchdog has nothing to resume
    if a.trade and any(f in crit for f in ("trade", "trade_partial", "send_now")):
        ckpt_clear()            # in the run log above in plain words; the scheduled job decides any retry
        return EXIT_REPORTED
    return 1 if crit else 0

def trade_summary(trades, sent_now=None):
    """The SUMMARY's trade line: what was sent after hours, sent at once in regular hours (2:30 PM run / catch-up: staged,
    then sent by complete_unfilled_orders right away), queued for the 9 AM fill check, and skipped/failed. Pure."""
    st_ = [str(x) for x in trades["Status"]]
    sent = [str(x) for x in sent_now["Status"]] if sent_now is not None and not sent_now.empty else []
    now = sum(x.startswith("STAGED") and "limit orders now" in x for x in st_)
    n = {"after": sum(x.startswith("submitted") for x in st_), "later": sum(x.startswith("STAGED") for x in st_) - now,
         "bad": sum(x.startswith(("SKIP", "FAILED")) for x in st_)}
    parts = [f"{n['after']} submitted after hours" if n["after"] else "",
             f"{now} sent at once as regular-hours limit orders "
             f"({sum(bool(re.search('COMPLETED|FILLED', x)) for x in sent)} completed)" if now else "",
             f"{n['later']} queued for the 9 AM fill check" if n["later"] else "", f"{n['bad']} skipped/failed"]
    return "Trade: " + ", ".join(x for x in parts if x) + " (see Reports/live_orders_log.csv)"

def _hm(t):
    """'3:16 PM' (no leading zero)."""
    return f"{t:%I:%M %p}".lstrip("0")

def run_label(D, how, now_ct=None):
    """Plain name of the run for the run log: 'Wed check', 'Fri rebalance', 'Catch-up: Fri Oct 2 rebalance', 'Data refresh'."""
    if how == "buy" and D is not None:
        return f"Mon buys: {D:%a %b} {D.day} rebalance"
    if D is None or how not in ("evening", "session"):
        return "Data refresh"
    import backtest_engine as be
    kind = "rebalance" if be.decision_kind(D) == "full rebalance" else "check"
    today = D.date() == (now_ct or datetime.now(CT)).date()
    return f"{D:%a} {kind}" if how == "evening" or today else f"Catch-up: {D:%a %b} {D.day} {kind}"

def _count_sides(df, pattern):
    """'2 sells, 3 buys' for the rows whose Status matches `pattern` ('' when none)."""
    if df is None or df.empty:
        return ""
    hit = df[df["Status"].astype(str).str.contains(pattern, case=False, na=False)]
    n = {s: int((hit["Side"] == s).sum()) for s in ("SELL", "BUY")}
    return ", ".join(f"{k} {w}{'s' if k != 1 else ''}" for w, k in (("sell", n["SELL"]), ("buy", n["BUY"])) if k)

def finished_text(label, end, ran, failures, trade_run, how, trades, sent_now=None):
    """(money_moved, message) when a run ends without a critical failure: what ran, whether money moved, what's next,
    whether to act. Pure (except the decision calendar)."""
    import backtest_engine as be
    bad = [n for n, ok, _ in ran if not ok]
    names = ", ".join(failures) if len(", ".join(failures)) <= 25 else f"{len(failures)} optional steps"
    steps = (f"All {len(ran)} steps OK." if not failures else
             f"{len(ran) - len(bad)} of {len(ran)} steps OK ({names} failed - last good data used).")
    moved = "yes"
    if not trade_run:
        moved, money = "no", "Data refresh only - no trades, no money moved."
    elif how in ("session", "buy") and _count_sides(sent_now, "^COMPLETED"):
        money = (f"{'Monday buy orders' if how == 'buy' or label.startswith('Mon buys') else ('Catch-up orders' if label.startswith('Catch-up') else 'Orders')} "
                 f"sent as limit orders at the live bid/ask (sells first): "
                 f"{_count_sides(sent_now, '^COMPLETED')} - money moves as they fill; any rest goes out at 9 AM CT.")
    elif _count_sides(trades, "^submitted"):
        money = (f"Orders sent: {_count_sides(trades, '^(submitted|STAGED)')} - money moves as they fill; small "
                 f"remainders go out at 9 AM.")
    elif _count_sides(trades, "^STAGED"):
        moved, money = "no", f"Orders queued for 9 AM: {_count_sides(trades, '^STAGED')} - no money moved yet."
    else:
        moved, money = "no", "No trades needed - no orders, no money moved."
    nxt = be.next_decision_slot(end)
    kind = {"full rebalance": "rebalance", "mid-week check": "check"}.get(be.decision_kind(nxt) if nxt else None)
    next_up = f"Next: {nxt:%a %b} {nxt.day} {kind} at {_hm(nxt)}." if kind else ""
    return moved, " ".join(f"{label} done {_hm(end)}. {steps} {money} {next_up} Nothing to do.".split())

def trade_failure_text(D, crit, error, state, scheduled):
    """(money_moved, message) for a --trade run that did not finish cleanly: what happened, whether money moved, what
    to do."""
    import paper_trade
    att = state.get("decision_attempts") or {}
    n = int(att.get("n", 0)) if att.get("decision") == D.date().isoformat() else 0
    again = (f"It tries again automatically in about an hour, or at the next market open (try {n + 1} of "
             f"{MAX_DECISION_ATTEMPTS})." if scheduled and n < MAX_DECISION_ATTEMPTS else
             "No more automatic tries: once fixed, run python run_all.py --trade (the next decision replaces it otherwise).")
    if "trade_skipped" in crit:
        broke = ", ".join(f for f in crit if f != "trade_skipped")
        return "no", f"The {D:%a %b %d} trade was not placed: the data update failed ({broke}). No money moved. {again}"
    if "trade" in crit:
        sent = len(paper_trade._todays_recorded_orders())
        moved = ("No orders went out, no money moved." if not sent else
                 f"{sent} order(s) were sent or queued today before the error; they are saved and never sent twice - check Alpaca.")
        return ("yes" if sent else "no"), f"The {D:%a %b %d} trade stopped: {_clip(error or 'see the log', 90)}. {moved} {again}"
    if "send_now" in crit:
        return ("no", "The orders are saved; the fill check sends them in market hours (within 30 min, or 9 AM CT the "
                "next trading day). No money moved yet. Nothing to do unless this repeats.")
    return ("yes", "Some orders were not sent - see the Trade row. The rest went out. The failed ones are not "
            "retried; place them by hand if you still want them.")

if __name__ == "__main__":
    sys.exit(main())

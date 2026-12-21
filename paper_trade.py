"""Orders that move the LIVE Alpaca account (REAL MONEY) to the strategy's targets. Default = dry run (prints, sends nothing).

    python paper_trade.py --account-size 25000 [--positions my.csv]   # dry run (CSV: Symbol,Shares)
    python paper_trade.py --target provisional|current|hold           # pick the target weights
    python paper_trade.py --from-account                               # dry run with the live account (read only)
    python paper_trade.py --submit                                      # manual: DAY market orders, sells first

Live rules (backtest_engine.WINNER / sleeves.py; current from Fri Dec 18, 2026): planned by sleeves.py
(plan_sleeve_orders) — 100% forward_test's live line (sleeves.STRATEGY = skip stretched buys; Friday rebalance only
from Nov 4, 2026; equal 10/21/63 + no sector cap from Dec 18). do_not_buy, manual sell blocks (manual_trade.py) and
earnings-day stop sales (earnings_stop.py) are never bought; do_not_sell is never sold. Without sleeves
(WINNER['sleeves'] None) plan_orders brings the account to one target list: current = Strategy_Weight,
provisional = Provisional_Weight, auto = provisional on a rebalance day, else hold.
auto_trade() (run_all.py --trade): on the Friday decision, SELLs go out at the decision slot, then every planned BUY
as a GTC + extended-hours limit WINNER['buy_limit_discount'] below the live price (place_ah_buys; canceled at 8:30 AM
CT next session). At WINNER['buy_after'] (8:35 AM CT) run_all re-runs the pipeline, re-ranks on the live prices and buys
that top 10 with the cash left (buys only, live bid/ask); each retry re-checks the live top 10 ('rerank' rows). Fractional rests and past-7 PM CT leftovers go to
Reports/live_pending_orders.json; complete_unfilled_orders() (run_all.py --fill-check) sends what is ready.
Sends are idempotent (client order ids + the pending file). Every event is a Reports/run_log.csv row.
"""
import argparse
import json
import math
import os
import re
import sys

import pandas as pd
import db  # noqa: E402  tables live in SQLite (db.py), not CSV files
from frames import concat_rows  # noqa: E402  pd.concat with today's dtypes and no FutureWarning
from numutil import _num as _float_or_nan   # one float parser for every account view (_safe_number adapts it)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
PICKS_CSV = os.path.join(PROJECT_ROOT, "Reports", "strategy_picks.csv")
SIGNAL_CSV = os.path.join(PROJECT_ROOT, "Reports", "signal_analysis.csv")
CHANGES_CSV = os.path.join(PROJECT_ROOT, "Reports", "strategy_changes.csv")
ORDER_LOG_CSV = os.path.join(PROJECT_ROOT, "Reports", "live_orders_log.csv")
PENDING_ORDERS_JSON = os.path.join(PROJECT_ROOT, "Reports", "live_pending_orders.json")
EARNINGS_STOP_STATE = (os.environ.get("STOCK_ANALYSIS_EARNINGS_STOP_STATE")      # the earnings-day stop's sales (earnings_stop.py);
                       or os.path.join(PROJECT_ROOT, "Reports", "earnings_stop_state.json"))   # the tests point it elsewhere
# LIVE account (real money): the paper_* names are historical (ALPACA_LIVE_* keys, live- order ids, live_* ledgers).
ORDER_COLUMNS = ["Symbol", "Side", "Shares", "Price", "Est_Value", "Current_Shares", "Target_Shares",
                 "Target_Weight_%", "Target_Value"]
NO_TRADE_BAND = 0.01   # Friday rebalance: a target holding within 1 percentage point of its weight is not traded
MAX_ORDER_PCT = 0.15   # BUY refuse-if-over-cap backstop (matches backtest_engine.MAX_WEIGHT). A BUY over 15% of
                       # equity is refused and not staged; a buy of exactly 15% is allowed (value <= limit).
MAX_FILL_TRIES = 3     # a pending row that keeps failing is dropped after this many fill checks (then: by hand)
INVESTED_CAP = 0.99   # a rebalance with new buys ends at <= 99% invested (== backtest_engine.LIVE_INVESTED; a cap, not a scale-down)
CASH_CUSHION = 0.01    # buys are capped at free cash / (1 + 1%) so market fills a bit above the estimate still fit.
# Friday replacement: a new pick blocked by earnings / an earnings-day stop sale gives its
# weight to the next best-ranked eligible stock not already picked, never worse than this rank (else that weight is cash).
FRIDAY_SUB_MAX_RANK = 20
# LIVE order pricing (auto_trade and the 9 AM fill check): every order is a LIMIT priced from the latest quote, never a
# market order. Only the manual `paper_trade.py --submit` CLI sends DAY market orders, without the quote freshness / spread checks.
LIMIT_OFFSET = 0.0005      # buy limit = ask + 0.05%, sell limit = bid - 0.05%
MAX_SPREAD = 0.005         # a quote with a spread over 0.5% of the mid price is not traded (skipped, see below)
QUOTE_MAX_AGE_SECS = 60    # a quote older than 60 seconds is stale (not traded)
QUOTE_TRIES = 3            # a missing / stale / wide quote is asked again twice, 2 seconds apart ...
QUOTE_RETRY_SECS = 2       # ... then the order is skipped and carried to the next business day's 9 AM CT fill check
QUOTE_SAME_DAY_UNTIL = (14, 0)  # before 2 PM CT a bad quote instead waits for the next 30-min fill check today (open spreads)
LIMIT_WAIT_SECS = 20       # market hours: a limit not filled after 20 s is canceled and replaced ONCE at a fresh quote
LIMIT_POLL_SECS = 2        # how often the order status is read while waiting

# ----------------------------------------------------------------------------- run log, terminal formatting, data freshness
from run_all import log_event                # noqa: E402  one plain row per event in Reports/run_log.csv


def buy_after_hm():
    """(hour, minute) CT when deferred decision BUYs may send, from WINNER['buy_after']; None = no deferral."""
    import backtest_engine as be
    ba = be.WINNER.get("buy_after")
    if not ba or len(ba) != 2:
        return None
    return int(ba[0]), int(ba[1])


def next_buy_open(after_date, tz=None):
    """Next trading day's buy_after slot (tz-aware CT) strictly after calendar date `after_date`, or None if buys are not deferred."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    import backtest_engine as be
    hm = buy_after_hm()
    if hm is None:
        return None
    tz = tz or ZoneInfo("America/Chicago")
    d = be.next_sessions(pd.Timestamp(after_date).normalize(), 1)[0]
    return datetime(d.year, d.month, d.day, hm[0], hm[1], tzinfo=tz)


def _fmt_shares(q):
    """'4', '0.82', '1.05' - share counts for the run log (2 decimals max). Pure."""
    try:
        v = float(q)
    except (TypeError, ValueError):
        return "?"
    return f"{round(v, 2):g}" if math.isfinite(v) else "?"

def _list_syms(pairs, limit=10):
    """'ENPH 4, FIG 6, HIMS 15 +3 more' from (symbol, shares) pairs. Pure."""
    pairs = list(pairs)
    txt = ", ".join(f"{s} {_fmt_shares(q)}" for s, q in pairs[:limit])
    return txt + (f" +{len(pairs) - limit} more" if len(pairs) > limit else "")

def _trade_notice(results, prices=None):
    """(money_moved, message, details) for the trade row of the run log, from a results DataFrame
    (columns Symbol, Side, Shares, Status). prices: optional {symbol: price} for the dollar estimate. Pure."""
    prices = prices or {}
    ok = results["Status"].str.contains("submitted|STAGED", case=False, na=False)
    staged = ok & results["Status"].str.contains("STAGED", na=False)
    sent = ok & ~staged

    def _pairs(side):
        return [(r.Symbol, r.Shares) for r in results[ok & (results["Side"] == side)].itertuples()]

    def _usd(pairs):
        tot = 0.0
        for sym, q in pairs:
            try:
                v = float(q) * float(prices.get(sym) or 0)
            except (TypeError, ValueError):
                continue
            tot += v if math.isfinite(v) else 0.0
        return f" (~${tot:,.0f})" if tot > 0 else ""

    sells, buys = _pairs("SELL"), _pairs("BUY")
    if sent.any():
        head, moved = f"Trades sent: {len(sells)} sell, {len(buys)} buy", "yes"
        tail = ("Money moves as they fill; small leftovers finish at 9 AM. Nothing to do."
                if not staged.any() else
                f"{int(staged.sum())} small order(s) go out at 9 AM. Nothing to do.")
    elif results.loc[staged, "Status"].str.contains("orders now", na=False).all():
        catch = results.loc[staged, "Status"].str.contains("catch-up", na=False).any()
        head, moved = f"{'Catch-up trades' if catch else 'Trades'}: {len(sells)} sell, {len(buys)} buy", "no"
        tail = (("A missed decision, sent" if catch else "Sent") + " now as limit orders at the live bid/ask: sells first, then buys "
                "sized from the cash free after the sells; any rest goes out at 9 AM CT. Nothing to do.")
    else:
        head, moved = f"Trades queued: {len(sells)} sell, {len(buys)} buy", "no"
        tail = "Not sent yet, no money moved. They go out at the 9 AM check. Nothing to do."
    parts = ([f"Sell {_list_syms(sells, 10)}{_usd(sells)}"] if sells else []) + \
            ([f"Buy {_list_syms(buys, 10)}{_usd(buys)}"] if buys else [])
    details = "; ".join(f"{r.Side} {r.Symbol} {r.Shares} [{r.Status}]" for r in results[ok].itertuples())
    return moved, f"{head}. {'; '.join(parts)}. {tail} Log: Reports/live_orders_log.csv", details

def _print_header(title):
    """A clear section header so launchd/terminal logs are easy to scan."""
    print(f"\n{'=' * 70}\n  {title}\n{'=' * 70}", flush=True)

def _print_section(title):
    print(f"\n  --- {title} ---", flush=True)

def check_signal_freshness(picks_csv=PICKS_CSV, changes_csv=CHANGES_CSV, decision=None, now=None):
    """Verify the signal CSVs are fresh before any trading.

    Without `decision`: both files must be as of today (CT). With `decision` (the decision date being traded, e.g. a
    missed Friday caught up on Monday morning): the files must be as of the latest complete session at `now` (today
    after 4:30 PM ET, else the previous session) and not older than the decision - so a catch-up accepts the
    decision's own files but never older ones.
    Fail-closed: raises ValueError when the data is stale or missing, so auto_trade never trades on old signals after
    a partial pipeline failure. Returns the As_Of date string when fresh.
    """
    from datetime import datetime
    from zoneinfo import ZoneInfo

    now = now or datetime.now(ZoneInfo("America/Chicago"))
    today = now.date().isoformat()
    if decision is not None:
        import backtest_engine as be
        today = be.last_complete_session(now).date().isoformat()   # the date the files must carry
        if today < pd.Timestamp(decision).date().isoformat():
            raise ValueError(f"STALE DATA: the {pd.Timestamp(decision):%Y-%m-%d} decision's close is not final yet")
    for path, label in [(picks_csv, "strategy_picks.csv"), (changes_csv, "strategy_changes.csv")]:
        if not db.exists(path):
            raise ValueError(f"STALE DATA: {label} not found - run the pipeline before trading")
    picks = db.read_csv(picks_csv)
    if picks.empty or "As_Of" not in picks.columns:
        raise ValueError("STALE DATA: strategy_picks.csv has no usable As_Of - run the pipeline before trading")
    as_of = str(picks["As_Of"].iloc[0])[:10]
    if as_of != today:
        raise ValueError(
            f"STALE DATA: strategy_picks.csv is as of {as_of}, but it should be {today} (CT) - "
            "the pipeline did not produce fresh signals; refusing to trade")
    # Every consumed input must be fresh: the buy/hold signal statuses come from
    # strategy_changes.csv. A stale changes file would silently turn every target
    # into HOLD (fail closed but no trading) or, worse, let a manual run trade on
    # yesterday's statuses - so its decision date is verified too.
    changes = db.read_csv(changes_csv)
    if changes.empty or "Date" not in changes.columns:
        raise ValueError("STALE DATA: strategy_changes.csv has no usable Date column - run the pipeline before trading")
    changes_date = str(changes["Date"].astype(str).str[:10].max())
    if changes_date != today:
        raise ValueError(
            f"STALE DATA: strategy_changes.csv is as of {changes_date}, but it should be {today} (CT) - "
            "the pipeline did not produce fresh signal statuses; refusing to trade")
    return as_of

# ----------------------------------------------------------------------------- target weights and prices (from the Reports CSVs)
def load_targets(source="auto", picks_csv=PICKS_CSV, decision=None):
    """(targets DataFrame[Symbol, Weight, Price], meta dict). Weights are fractions of the account (rest = cash).
    auto = provisional on the rebalance day, else hold (no Mon-Thu trading). decision (a date): trade that decision - a
    missed one caught up later - instead of the latest bar's (its rebalance weights, only while the data is as of it)."""
    picks = db.read_csv(picks_csv)
    if picks.empty:
        raise ValueError(f"{picks_csv} is empty - run main_signal_analysis.ipynb first")
    as_of, last_reb = str(picks["As_Of"].iloc[0]), str(picks["Last_Rebalance"].iloc[0])
    last_dec = str(picks["Last_Decision"].iloc[0]) if "Last_Decision" in picks.columns else last_reb
    day = pd.Timestamp(decision).date().isoformat() if decision is not None else as_of
    if source == "auto" and day == last_reb and as_of != day:
        raise ValueError(f"the {day} rebalance weights are gone (data now as of {as_of}) - cannot trade that decision")
    if source == "auto" and day != as_of and day < last_reb:
        raise ValueError(f"the {day} decision is older than the {last_reb} rebalance - superseded, not traded")
    if source == "auto":
        source = "provisional" if day == last_reb else "hold"
    meta = {"as_of": as_of, "last_rebalance": last_reb, "last_decision": last_dec, "source": source,
            "strategy": str(picks["Strategy"].iloc[0]), "invested": None}
    if source == "hold":
        return pd.DataFrame(columns=["Symbol", "Weight", "Price"]), meta
    col = {"current": "Strategy_Weight", "provisional": "Provisional_Weight"}[source]
    t = picks.loc[picks[col].fillna(0) > 0, ["Symbol", col, "Close"]].rename(columns={col: "Weight", "Close": "Price"})
    return t.reset_index(drop=True), {**meta, "invested": float(t["Weight"].sum())}

def latest_prices(symbols, signal_csv=SIGNAL_CSV):
    """Latest close per symbol from signal_analysis.csv (used to price positions that are not in the targets)."""
    if not symbols:
        return {}
    df = db.read_csv(signal_csv, usecols=["Date", "Symbol", "Close"], parse_dates=["Date"])
    df = df[df["Symbol"].isin(symbols)].sort_values("Date").drop_duplicates("Symbol", keep="last")
    return dict(zip(df["Symbol"], df["Close"]))

def current_prices(symbols):
    """{symbol: latest trade price} from Alpaca market data (read-only, no account calls).

    Share counts are sized at the decision-bar close; these quotes are a fallback for a name
    with no decision bar, and a buying-power cap so a later run-up cannot overspend. {} when
    unavailable; the plan then uses the decision's closes only.
    """
    try:
        from alpaca.data.requests import StockLatestTradeRequest

        import backtest_engine as be
        trades = be.market_data_client().get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=sorted(symbols)))
        return {str(s): float(t.price) for s, t in trades.items() if t is not None and t.price}
    except Exception as e:
        print(f"  current prices unavailable ({e}) - sizing from the decision's closes")
        return {}

def latest_signal_status(changes_csv=CHANGES_CSV, as_of=None):
    """{SYMBOL: 'add'|'hold'|'drop'|...} from the latest decision rows of strategy_changes.csv.

    Used by build_orders(): 'add' and 'hold' picks are both brought to their target weight;
    any other/unknown status is left as is. Returns {} when the file is missing/unreadable -
    callers then treat every target as HOLD (fail closed: no buys without a confirmed signal)."""
    try:
        ch = db.read_csv(changes_csv)
    except (FileNotFoundError, pd.errors.EmptyDataError, ValueError):
        return {}
    if ch.empty or "Symbol" not in ch.columns or "Status" not in ch.columns:
        return {}
    dates = ch["Date"].astype(str) if "Date" in ch.columns else None
    if dates is not None:
        want = str(as_of) if as_of else dates.max()
        ch = ch[dates == want]
        if ch.empty:
            return {}
    return dict(zip(ch["Symbol"].astype(str).str.upper().str.strip(),
                    ch["Status"].astype(str).str.lower().str.strip()))

def _is_buy_signal(status):
    """True only for a confirmed buy-signal status ('add'/'buy'/'bullish').

    None/unknown is NOT a buy signal (fail closed): a symbol whose signal status cannot be
    confirmed - strategy_changes.csv missing, unreadable, or simply no row for it - is
    never bought. build_orders() emits a HOLD row for it instead."""
    if status is None:
        return False
    return str(status).strip().lower() in ("add", "buy", "bullish")

def _is_hold_signal(status):
    """True for a confirmed 'hold' status (the strategy keeps the pick). Unknown is False."""
    return status is not None and str(status).strip().lower() == "hold"

def _safe_number(x, default=0.0):
    """Return float(x), or `default` when x is None/NaN/inf/non-numeric.

    NaN is truthy in Python so `x or 0` does NOT catch it - math.floor(nan) raises
    ValueError, and NaN silently poisons downstream arithmetic. Use this everywhere a
    broker- or CSV-supplied number feeds quantity math."""
    v = _float_or_nan(x)
    return default if v != v else v

def _floor2(x):
    """Round DOWN to 2 decimals (500 / 139.66 = 3.580... -> 3.58; 3.5799 -> 3.57).
    Float noise (3.58 stored as 3.57999...) is absorbed before flooring."""
    return math.floor(round(_safe_number(x) * 100, 6)) / 100

def _clean_positions(positions):
    """Normalize a {symbol: shares} map: drop zero/NaN/inf/negative holdings.

    A NaN share count would otherwise flow into build_orders() and produce NaN order
    quantities, which crash math.floor() at submit time. Negative quantities are
    impossible in a long-only account, so they are dropped too."""
    out = {}
    for k, v in (positions or {}).items():
        try:
            shares = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(shares) and shares > 0:
            out[str(k).upper()] = shares
    return out

def earnings_blocked(symbols, as_of, earnings_csv=None):
    """{SYMBOL: 'earnings Wed Sep 30, in 2 days'} for `symbols` whose next earnings report E is within
    the strategy's earnings rule window (as_of < E <= as_of + N days, N = WINNER['earnings_block_days'], i.e. E5;
    also E = as_of for a report after the close - see backtest_engine.earnings_days_ahead). Used so a pick is not newly bought, and an owned one not
    topped up, right before earnings. {} when the rule is off; an unreadable earnings file
    prints a warning and blocks nothing (same as a stock with no date on file)."""
    try:
        import backtest_engine as be
        n = be.WINNER.get("earnings_block_days")
        if not n or not symbols:
            return {}
        d = pd.Timestamp(str(as_of)).normalize()
        days = be.earnings_days_ahead([d], list(symbols), be.load_earnings(earnings_csv), n).iloc[0]
    except Exception as e:
        print(f"WARNING: earnings rule not checked for live buys ({e}) - no buy was blocked")
        return {}
    return {s: f"earnings {d + pd.Timedelta(days=int(v)):%a %b %d}, "
               + ("today after the close" if int(v) == 0 else f"in {int(v)} day{'' if int(v) == 1 else 's'}")
            for s, v in days.items() if pd.notna(v)}

def earnings_stop_blocked(as_of, state_json=None):
    """{SYMBOL: note} for stocks the live earnings-day stop sold (earnings_stop.py, Reports/earnings_stop_state.json) whose
    last earnings-day session is on or after `as_of`: not bought back by any live run until after that day (the forward
    test's no-buy-back rule). {} when no stop has fired; an unreadable file prints a warning and blocks nothing."""
    try:
        with open(state_json or EARNINGS_STOP_STATE) as f:
            sold = json.load(f).get("sold", {})
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, AttributeError) as e:
        print(f"WARNING: earnings-day stop sales not read ({e}) - no buy-back was blocked")
        return {}
    d = str(pd.Timestamp(str(as_of)).date())
    return {str(k).split("|")[0].upper(): f"sold by the earnings-day stop, no buy back until after {pd.Timestamp(v['react']):%a %b %d}"
            for k, v in sold.items() if isinstance(v, dict) and v.get("react") and d <= str(v["react"])}

def manual_list(kind):
    """{SYMBOL: note} for sector_mapping.do_not_buy / do_not_sell (kind 'buy' / 'sell'): Chirag's manual overrides for the
    Mon-Fri runs and the 9 AM fill check."""
    import sector_mapping as sm
    out = {str(s).upper(): f"on your do-not-{kind} list" for s in getattr(sm, f"do_not_{kind}")}
    if kind == "buy":                        # + the manual sells' buy blocks (manual_trade.py, Reports/manual_block.json)
        try:
            import manual_trade
            out.update(manual_trade.blocked_notes())
        except Exception as e:
            print(f"  Manual blocks unreadable ({type(e).__name__}: {e}) - check Reports/manual_block.json")
    return out

def build_orders(targets, account_size, positions=None, prices=None, min_value=1.0, fractional=False,
               statuses=None, band=NO_TRADE_BAND, blocked=None, keep=None):
    """Orders (sells first) to move `positions` {symbol: shares} toward target weights of `account_size` dollars.

    Every target pick ('add' or 'hold') is brought to Weight x account_size: an underweight
    holding is bought up, an overweight one is trimmed (whole shares, or 2-decimal shares with
    fractional=True, always rounded down - a buy never exceeds its weight).
    No-trade band: a target holding whose value is within `band` x account_size of its target
    (1 percentage point by default) is left alone.
    `blocked` {SYMBOL: note}: picks with earnings soon, or a held stretched name (sleeves.half_plan):
    not newly bought (SKIP row) and, if owned, not topped up (HOLD instead of BUY); a trim SELL still goes through.
    Leftover target weight stays cash (not redistributed).
    Positions not in the targets (sell signals, or a stock removed from sector_mapping) are sold completely (no band).
    Trim fix (2026-10-01): when there are new buys and the plan would end above INVESTED_CAP (99%) of `account_size`, or
    the buys would not fit the cash (account_size - held value + planned sells, less the 1% CASH_CUSHION), band-held
    picks ABOVE their target are trimmed (SELL rows) toward - never below - their target, pro rata to their excess, so
    each new pick gets (close to) its full target weight. Otherwise the 1-point band is unchanged.
    Trades worth less than `min_value` are skipped. `statuses` maps SYMBOL -> status string from
    strategy_changes.csv; a missing/unknown status is treated as HOLD (fail closed), never traded.
    `keep` {SYMBOL: note} (the do-not-sell list): never sold or trimmed (SKIP row); the trim fix counts no cash from them.
    """
    if not account_size or account_size <= 0 or not math.isfinite(account_size):
        raise ValueError("account_size must be a positive number")
    positions = _clean_positions(positions)
    px = dict(zip(targets["Symbol"], targets["Price"]))
    px.update({k: v for k, v in (prices or {}).items() if k not in px})
    rows = []
    # Duplicate symbols are ambiguous (which weight wins?) - fail closed and abort
    # instead of silently letting one row overwrite the other in the dict below.
    if len(targets) != targets["Symbol"].nunique():
        raise ValueError("duplicate symbols in targets - refusing to size orders on ambiguous data")
    # The portfolio cannot allocate more than 100%: an over-100% total means the
    # signal output is corrupt - fail closed and abort. (Per-symbol bad weights are
    # still handled as SKIP rows below; only finite weights count toward the total.)
    total_weight = 0.0
    for w in targets["Weight"]:
        try:
            f = float(w)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            total_weight += f
    if total_weight > 1 + 1e-6:
        raise ValueError(f"target weights sum to {total_weight:.4f} (>100%) - refusing to trade on corrupt targets")
    wanted = dict(zip(targets["Symbol"], targets["Weight"]))
    statuses = statuses or {}
    for sym in sorted(set(wanted) | set(positions)):
        # Normalize the price: None/NaN/inf/non-numeric all mean "no usable price"
        # (fail closed -> SKIP). +inf must be rejected explicitly: `inf > 0` is True,
        # so a naive positivity check would let it through, and the submit would then
        # crash on round(inf) (OverflowError) or size nonsense orders.
        price = _safe_number(px.get(sym), default=None)
        cur = positions.get(sym, 0.0)
        # Validate the target weight: NaN/inf/negative/>100% weights are corrupt data -
        # fail closed with SKIP rather than crashing math.floor() or trading on garbage.
        # (A legitimate 0 weight means "sell all" and flows through normally.)
        raw_weight = wanted.get(sym, 0.0)
        try:
            raw_weight_f = float(raw_weight)
        except (TypeError, ValueError):
            raw_weight_f = float("nan")
        if not math.isfinite(raw_weight_f) or raw_weight_f < 0 or raw_weight_f > 1:
            rows.append({"Symbol": sym, "Side": "SKIP (bad weight)", "Shares": 0,
                         "Price": float(price) if price else price, "Est_Value": 0.0,
                         "Current_Shares": cur, "Target_Shares": None,
                         "Target_Weight_%": 0.0, "Target_Value": 0.0})
            continue
        weight = raw_weight_f
        status = statuses.get(sym)
        if sym in wanted and not (_is_buy_signal(status) or _is_hold_signal(status)):
            # Unknown status: fail closed - kept as is, never bought or trimmed.
            rows.append({"Symbol": sym, "Side": "HOLD", "Shares": 0,
                         "Price": float(price) if price else price, "Est_Value": 0.0,
                         "Current_Shares": cur, "Target_Shares": None,
                         "Target_Weight_%": round(weight * 100, 2), "Target_Value": round(weight * account_size, 2)})
            continue
        if sym in wanted and cur <= 0 and sym in (blocked or {}):
            # Earnings rule: a pick the account does not own is not newly bought before earnings.
            rows.append({"Symbol": sym, "Side": f"SKIP ({blocked[sym]})", "Shares": 0,
                         "Price": float(price) if price else price, "Est_Value": 0.0,
                         "Current_Shares": cur, "Target_Shares": None,
                         "Target_Weight_%": round(weight * 100, 2), "Target_Value": round(weight * account_size, 2)})
            continue
        if price is None or not (price > 0):
            rows.append({"Symbol": sym, "Side": "SKIP (no price)", "Shares": 0, "Price": price, "Est_Value": 0.0,
                         "Current_Shares": cur, "Target_Shares": None, "Target_Weight_%": weight * 100, "Target_Value": weight * account_size})
            continue
        target_value = weight * account_size
        if sym in wanted and abs(cur * price - target_value) <= band * account_size + 1e-9:
            # No-trade band: close enough to target (within 1 percentage point) - not traded.
            rows.append({"Symbol": sym, "Side": "HOLD", "Shares": 0, "Price": float(price), "Est_Value": 0.0,
                         "Current_Shares": cur, "Target_Shares": cur, "Target_Weight_%": round(weight * 100, 2),
                         "Target_Value": round(target_value, 2), "_band": True})
            continue
        if fractional:
            # 2-decimal shares, rounded DOWN (buys and trims); a full exit (target 0)
            # sells the exact held quantity, fraction included.
            tgt = _floor2(target_value / price)
            delta = -cur if tgt == 0 else math.copysign(_floor2(abs(tgt - cur)), tgt - cur)
        else:
            tgt = math.floor(target_value / price)
            delta = round(tgt - cur, 4)
        if delta == 0 or abs(delta) * price < min_value:
            side = "HOLD"
        else:
            side = "BUY" if delta > 0 else "SELL"
        if side == "BUY" and sym in (blocked or {}):
            side, tgt = "HOLD", cur  # earnings soon / do-not-buy: an owned pick is not bought more
        rows.append({"Symbol": sym, "Side": side, "Shares": abs(delta) if side != "HOLD" else 0, "Price": float(price),
                     "Est_Value": round(abs(delta) * price, 2) if side != "HOLD" else 0.0, "Current_Shares": cur,
                     "Target_Shares": tgt, "Target_Weight_%": round(weight * 100, 2), "Target_Value": round(target_value, 2)})
    keep = keep or {}
    for r in rows:
        if r["Side"] == "SELL" and r["Symbol"] in keep:
            r.update(Side=f"SKIP ({keep[r['Symbol']]})", Shares=0, Est_Value=0.0, Target_Shares=r["Current_Shares"])
    _trim_band_holds(rows, account_size, positions, px, fractional, min_value, total_weight, keep=keep)
    orders = pd.DataFrame(rows, columns=ORDER_COLUMNS)
    order = {"SELL": 0, "BUY": 1, "HOLD": 2}
    return orders.sort_values(["Side", "Symbol"], key=lambda s: s.map(order).fillna(3) if s.name == "Side" else s).reset_index(drop=True)

def _ceil2(x):
    """Round UP to 2 decimals (a trim sells at least the dollars it needs)."""
    return math.ceil(round(x * 100, 6)) / 100

def _trim_band_holds(rows, account_size, positions, px, fractional, min_value, total_weight, cushion=CASH_CUSHION, keep=()):
    """Trim fix, in place on build_orders' rows: when new BUYs exist and the plan would end above the cap
    (max(total target weight, INVESTED_CAP), at most 100%) or the buys would not fit the cash, the band-held picks
    above their target (HOLD rows marked _band) are turned into SELL rows that trim them toward their target, pro rata to
    their excess, never below it (`keep`: the do-not-sell list, never trimmed). Mirrors backtest_engine.simulate(band=...)."""
    buys = sum(r["Est_Value"] for r in rows if r["Side"] == "BUY")
    if buys <= 0:
        return
    over = []
    for r in rows:
        p = _safe_number(r["Price"], default=None)
        if r.get("_band") and r["Symbol"] not in keep and p and p > 0 and r["Current_Shares"] * p > r["Target_Value"] + 0.005:
            over.append((r, p, r["Current_Shares"] * p - r["Target_Value"]))
    if not over:
        return
    sells = sum(r["Est_Value"] for r in rows if r["Side"] == "SELL")
    held = 0.0
    for s, q in positions.items():
        p = _safe_number(px.get(s), default=None)
        if p and p > 0:
            held += q * p
    end_value = held - sells + buys
    cap = min(1.0, max(total_weight, INVESTED_CAP))
    need = max(end_value - cap * account_size,                              # end state above 99%
               buys * (1 + cushion) - (account_size - held + sells))       # buys do not fit cash + sells (1% cushion)
    if need <= 0.005:
        return
    excess = sum(e for _, _, e in over)
    f = min(1.0, need / excess)
    for r, p, e in over:
        cur = r["Current_Shares"]
        if fractional:
            q = min(_ceil2(e * f / p), _floor2(cur - r["Target_Value"] / p))
        else:
            q = min(math.ceil(e * f / p - 1e-9), int(math.floor(cur - r["Target_Value"] / p)))
        if q <= 0 or q * p < min_value:
            continue
        r.update(Side="SELL", Shares=q, Est_Value=round(q * p, 2), Target_Shares=round(cur - q, 4))

def invested_after(orders):
    """Dollars held after the plan at the plan prices: Target_Shares x Price, and for rows without a Target_Shares (a
    fail-closed HOLD or a SKIP - nothing is traded) the shares already held. Display only (dry-run summary)."""
    shares = pd.to_numeric(orders["Target_Shares"], errors="coerce").fillna(pd.to_numeric(orders["Current_Shares"], errors="coerce"))
    return float((shares.fillna(0) * pd.to_numeric(orders["Price"], errors="coerce").fillna(0)).sum())

def build_hold_orders(positions, prices=None):
    """HOLD rows for every current position: a session that is no decision trades nothing (nothing is submitted)."""
    positions = _clean_positions(positions)
    prices = prices or {}
    rows = []
    for sym in sorted(positions):
        px = _safe_number(prices.get(sym), default=None)
        rows.append({"Symbol": sym, "Side": "HOLD", "Shares": 0, "Price": px, "Est_Value": 0.0,
                     "Current_Shares": positions[sym], "Target_Shares": positions[sym],
                     "Target_Weight_%": None,
                     "Target_Value": round(positions[sym] * px, 2) if px else None})
    return pd.DataFrame(rows, columns=ORDER_COLUMNS)

def latest_ranking(as_of, signal_csv=SIGNAL_CSV):
    """The ranking of session `as_of` from signal_analysis.csv: Symbol, Rank, Score, Provisional_Weight, Close, Regime_On -
    only stocks with a rank and a score above WINNER['min_score'] (default 0), best first. Empty if none."""
    cols = ["Date", "Symbol", "Strategy_Rank", "Strategy_Score", "Provisional_Weight", "Close", "Regime_On"]
    df = db.read_csv(signal_csv, usecols=lambda c: c in cols)
    day = df[df["Date"].astype(str).str[:10] == str(as_of)[:10]].copy()
    try:
        import backtest_engine as be
        min_score = float(be.WINNER.get("min_score", 0.0))
    except Exception:
        min_score = 0.0
    day = day[day["Strategy_Rank"].notna() & (pd.to_numeric(day["Strategy_Score"], errors="coerce") > min_score)]
    day = day.rename(columns={"Strategy_Rank": "Rank", "Strategy_Score": "Score"}).sort_values("Rank", kind="stable")
    for c in ("Provisional_Weight", "Regime_On"):
        if c not in day.columns:
            day[c] = 0
    return day.reset_index(drop=True)

def plan_orders(source, account_size, positions=None, picks_csv=PICKS_CSV, signal_csv=SIGNAL_CSV,
                min_value=1.0, fractional=False, decision=None, live_prices=None, live_rank=False):
    """(orders, meta, targets) for any target source; used by the CLI and the live trade step. No broker calls.
    With WINNER['sleeves'] (live) 'auto' / 'provisional' go to plan_sleeve_orders. decision: see load_targets.
    live_prices {symbol: price}: size with these (a daytime catch-up) instead of the closes. 'hold' (a session that is no
    decision) keeps every position unchanged. live_rank: rank and size on today's live prices (Monday buys)."""
    import backtest_engine as be
    if be.WINNER.get("sleeves") and source in ("auto", "provisional"):
        # The live sleeve (sleeves.py; Friday rebalance only since Nov 4, 2026); replaces everything below.
        return plan_sleeve_orders(source, account_size, positions, picks_csv, signal_csv, decision,
                                  live_prices, min_value, fractional, live_rank)
    targets, meta = load_targets(source, picks_csv, decision=decision)
    no_buy, no_sell = manual_list("buy"), manual_list("sell")
    positions = positions or {}
    live_prices = live_prices or {}
    targets = targets.assign(Price=targets["Symbol"].map(live_prices).fillna(targets["Price"]))
    if meta["source"] == "hold":
        px = {**latest_prices(sorted(positions), signal_csv), **live_prices}
        return build_hold_orders(positions, px), meta, targets
    others = [s for s in positions if s not in set(targets["Symbol"])]
    prices = {**latest_prices(others, signal_csv), **live_prices}
    unpriced = sorted(s for s in others if _safe_number(prices.get(s), default=None) is None)
    if unpriced:
        # e.g. a held stock removed from sector_mapping.py: it has no rows in signal_analysis.csv any more, so it is
        # priced from Alpaca market data (read-only) and sold completely like any non-pick.
        print(f"  held but not in the stock list / signals: {', '.join(unpriced)} - pricing from market data to sell")
        prices.update(current_prices(unpriced))
    # 'add' and 'hold' statuses come from the latest decision in strategy_changes.csv: both are
    # brought to target (1-point no-trade band); unknown statuses are left as they are.
    statuses = latest_signal_status(as_of=meta["as_of"])
    blocked = {**earnings_blocked(sorted(set(targets["Symbol"].astype(str))), meta["as_of"]),
               **earnings_stop_blocked(meta["as_of"]), **no_buy}
    # Held do-not-sell stocks outside the targets stay invested: the targets share what is left of the invested level
    # (e.g. 99% invested, SNOW kept at 10% -> the picks are scaled to 89%).
    w = pd.to_numeric(targets["Weight"], errors="coerce").fillna(0.0)
    px = {**dict(zip(targets["Symbol"].astype(str), targets["Price"])), **prices}
    kept = {s: q * _safe_number(px.get(s), default=0.0) for s, q in _clean_positions(positions).items()
            if s in no_sell and s not in set(targets.loc[w > 0, "Symbol"].astype(str))}
    scale = max(0.0, 1 - sum(kept.values()) / max(account_size * w.sum(), 1e-9))
    targets = targets.assign(Weight=w * scale)
    meta["kept_outside"] = {s: v / account_size for s, v in kept.items()}
    if kept:
        meta["source"] += "+kept"
        meta["invested"] = float(targets["Weight"].sum())
    return build_orders(targets, account_size, positions, prices, min_value=min_value, fractional=fractional,
                        statuses=statuses, blocked=blocked, keep=no_sell), meta, targets

def plan_sleeve_orders(source, account_size, positions=None, picks_csv=PICKS_CSV, signal_csv=SIGNAL_CSV,
                       decision=None, live_prices=None, min_value=1.0, fractional=False, live_rank=False):
    """plan_orders with WINNER['sleeves'] (RS short-term / skip stretched; current rules from Fri Dec 18, 2026): sleeves.py trades
    exactly as its forward-test line on this session. live_rank: today as a rebalance on the live prices
    (sleeves.live_inputs) - the Monday 8:35 AM CT buys pick the top 10 of the market now, not of Friday's bar.
    Returns (orders, meta, targets) like plan_orders; meta['sleeves'] = sleeves.plan info, meta['sleeve_ledger'] = the
    ledger auto_trade saves after sending the orders;
    targets = the account-level weights after the plan (display)."""
    import backtest_engine as be
    import sleeves
    picks = db.read_csv(picks_csv)
    if picks.empty:
        raise ValueError(f"{picks_csv} is empty - run main_signal_analysis.ipynb first")
    as_of, last_reb = str(picks["As_Of"].iloc[0])[:10], str(picks["Last_Rebalance"].iloc[0])[:10]
    day = pd.Timestamp(decision).date().isoformat() if decision is not None else as_of
    positions = _clean_positions(positions or {})
    live_prices = live_prices or {}
    meta = {"as_of": as_of, "last_rebalance": last_reb, "last_decision": str(picks.get("Last_Decision", picks["Last_Rebalance"]).iloc[0]),
            "strategy": be.WINNER.get("name", str(picks["Strategy"].iloc[0])), "invested": None}
    syms = sorted(set(positions) | set(picks["Symbol"].astype(str)))
    px = {**latest_prices(syms, signal_csv), **dict(zip(picks["Symbol"].astype(str), picks["Close"])), **live_prices}
    unpriced = sorted(s for s in positions if _safe_number(px.get(s), default=None) is None)
    if unpriced:
        print(f"  held but not in the stock list / signals: {', '.join(unpriced)} - pricing from market data")
        px.update(current_prices(unpriced))
    inp = None
    if live_rank:
        d, inp, live = sleeves.live_inputs()
        day = d.date().isoformat()
        px.update(live)
        meta.update(as_of=day, last_decision=day)
        print(f"  Re-ranked on the live prices of {day} ({len(live)} quotes)")
    elif source == "auto" and not be.decision_kind(day):
        return build_hold_orders(positions, px), {**meta, "source": "hold"}, pd.DataFrame(columns=["Symbol", "Weight", "Price"])
    # The live sleeve (sleeves.py; Friday rebalance only since Nov 4, 2026): targets from
    # forward_test.strategy_targets.
    no_buy = {**manual_list("buy"), **earnings_stop_blocked(as_of)}
    led = sleeves.load_ledger()
    orders, info = sleeves.plan(day, positions, account_size, px, no_buy=no_buy, no_sell=manual_list("sell"),
                                fractional=fractional, min_value=min_value, ledger=led, inp=inp, rebalance=live_rank)
    orders = orders[ORDER_COLUMNS]
    meta.update(source="sleeve", sleeves=info, sleeve_ledger=info["ledger"])
    tab = sleeves.plan_table(info)
    tab = tab[pd.to_numeric(tab.get("Target_Shares"), errors="coerce").fillna(0) > 0] if len(tab) else tab
    targets = pd.DataFrame({"Symbol": tab.get("Symbol", []), "Weight": tab.get("Target_of_account_%", pd.Series(dtype=float)) / 100,
                            "Price": tab.get("Price", []), "Half": tab.get("Half", [])}).reset_index(drop=True)
    meta["invested"] = float(targets["Weight"].sum())
    return orders, meta, targets

def kept_text(kept):
    """meta['kept_outside'] {SYMBOL: fraction of equity} as e.g. 'SNOW 10.0%, NVDA 4.2% (14.2% of the account)'."""
    return ", ".join(f"{s} {f:.1%}" for s, f in kept.items()) + f" ({sum(kept.values()):.1%} of the account)"

def _set_cell(df, i, col, value):
    """df.at[i, col] = value. A fractional value into a whole-number column makes that column float - pandas does this today
    but warns that it will raise; casting first keeps the same dtype and values, with no warning."""
    if df[col].dtype.kind in "iu" and isinstance(value, float) and not value.is_integer():
        df[col] = df[col].astype(float)
    df.at[i, col] = value

def apply_buying_power_guard(orders, buying_power, fractional=False, cushion=CASH_CUSHION):
    """Cap total BUY spending at the account's BUYING POWER.

    Weights are fractions of the whole portfolio, so targets are still computed on equity;
    this guard only ensures the plan never tries to spend more than Alpaca will let the
    account spend (an over-sized buy would otherwise be rejected by the broker). Buying
    power is read from the Alpaca account itself. Margin is disabled on this account, so
    buying power equals cash in practice. Buys are scaled down proportionally when their
    total exceeds buying power; a buy scaled to zero shares becomes a
    SKIP (no buying power) row and is never submitted. Dollar values stay at cent precision.
    fractional=True scales to 2-decimal shares (rounded down) instead of whole shares.
    A `cushion` (1%) is kept back: buys may spend at most buying_power / (1 + cushion).
    An unknown/invalid buying-power value fails closed: BUY rows become
    SKIP (no buying power) and are never submitted, instead of going out uncapped.
    Returns the adjusted orders DataFrame.
    """
    orders = orders.copy()
    buys = orders["Side"] == "BUY"
    if not buys.any():
        return orders
    try:
        available = float(buying_power) / (1 + cushion)
    except (TypeError, ValueError):
        available = float("nan")
    if not math.isfinite(available) or available < 0:
        # Fail closed: without a usable buying-power number the buys cannot be capped,
        # so they are skipped instead of submitted uncapped (an uncapped buy could be
        # rejected by the broker).
        for i in orders.index[buys]:
            orders.at[i, "Side"] = "SKIP (no buying power)"
            orders.at[i, "Shares"] = 0
            orders.at[i, "Est_Value"] = 0.0
        return orders
    buy_cost = 0.0
    # Validate every BUY row and recompute the total cost from shares x price - never
    # trust Est_Value for the early return below (it may be stale, understated, or NaN,
    # which would let an invalid or over-budget row slip through uncapped). A row without
    # finite positive shares and a finite positive price becomes SKIP (no buying power)
    # here, before any spending comparison.
    for i in orders.index[buys]:
        price = _safe_number(orders.at[i, "Price"])
        shares = _safe_number(orders.at[i, "Shares"])
        if not (shares > 0) or not (price > 0):
            orders.at[i, "Side"] = "SKIP (no buying power)"
            orders.at[i, "Shares"] = 0
            orders.at[i, "Est_Value"] = 0.0
        else:
            buy_cost += shares * price
    buys = orders["Side"] == "BUY"
    if not buys.any() or buy_cost <= available:
        return orders
    scale = available / buy_cost
    for i in orders.index[buys]:
        price = _safe_number(orders.at[i, "Price"])
        shares = _safe_number(orders.at[i, "Shares"])
        q = _floor2(shares * scale) if fractional else int(math.floor(shares * scale))
        if (q <= 0 if fractional else q < 1) or price <= 0:
            orders.at[i, "Side"] = "SKIP (no buying power)"
            orders.at[i, "Shares"] = 0
            orders.at[i, "Est_Value"] = 0.0
        else:
            _set_cell(orders, i, "Shares", q)
            _set_cell(orders, i, "Est_Value", round(q * price, 2))
            _set_cell(orders, i, "Target_Shares", _safe_number(orders.at[i, "Current_Shares"]) + q)
    return orders

def apply_order_cap(orders, equity, cap=MAX_ORDER_PCT):
    """Refuse every BUY row worth more than `cap` x equity (shares x price): its Side becomes 'SKIP (over order cap)',
    so it is never sent or staged for 9 AM. Sells are not capped (a sell is already clamped to the shares held). An
    unusable equity number refuses every BUY (fail closed). Returns (orders, refused BUY rows with their Est_Value)."""
    orders = orders.copy()
    try:
        limit = float(equity) * cap
    except (TypeError, ValueError):
        limit = float("nan")
    value = pd.to_numeric(orders["Shares"], errors="coerce") * pd.to_numeric(orders["Price"], errors="coerce")
    over = (orders["Side"] == "BUY") & ~(value <= limit)          # a NaN value or limit is refused too
    refused = orders[over].assign(Est_Value=value[over].round(2))
    orders.loc[over, "Side"] = "SKIP (over order cap)"
    return orders, refused

# ----------------------------------------------------------------------------- positions file, LIVE submission, command line
def paper_trading_client():
    """Alpaca TradingClient for the LIVE account (paper=False). Historical name, kept for compatibility."""
    from alpaca.trading.client import TradingClient

    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
    except ImportError:
        pass  # dotenv missing: env vars still work
    key, secret = os.getenv("ALPACA_LIVE_KEY_ID"), os.getenv("ALPACA_LIVE_SECRET_KEY")
    if not key or not secret:
        raise SystemExit("No Alpaca LIVE keys in .env (ALPACA_LIVE_KEY_ID / ALPACA_LIVE_SECRET_KEY).")
    return TradingClient(key, secret, paper=False)

def _plan_qty(symbol, side, shares, positions):
    """(qty, is_exit, skip_reason) for one BUY/SELL row: 2-decimal shares, rounded DOWN.

    A SELL may only go out for shares actually held: a symbol not in the portfolio is
    SKIPPED (never submitted), and the quantity is clamped to the holding. A SELL of
    everything held (a full exit) keeps the EXACT held quantity, fraction included, so
    no dust is left. `positions` None disables the holdings check.
    After-hours callers then floor this to whole shares (limit orders).
    NaN/inf/negative quantities and holdings count as zero (fail closed)."""
    qty = _safe_number(shares)
    if side == "SELL" and positions is not None:
        have = _clean_positions(positions).get(str(symbol).upper(), 0.0)
        if have <= 0:
            return 0, False, "SKIPPED: not in portfolio"
        if qty >= have - 1e-9:
            return have, True, None
    qty = _floor2(qty)
    return (qty, False, None) if qty > 0 else (0, False, "SKIPPED: zero quantity")

def _limit_price(price):
    """Planned (closing) price rounded to cents, or 0 when unusable."""
    p = round(_safe_number(price), 2)
    return p if p > 0 else 0

# ----------------------------------------------------------------------------- smart limit prices from the latest quote
_QUOTES = {}   # this run's market-data client (made once)

def quote_client():
    """Alpaca market-data client (read-only: quotes only, no trading). Tests replace this with a fake."""
    import backtest_engine as be
    return be.market_data_client()

def _latest_quote(sym):
    """(bid, ask, quote time, feed) for one symbol, for the same limit pricing on either feed.

    Asks SIP first (all US exchanges; needs Alpaca's paid data plan). On any SIP error it asks IEX (one exchange, free
    plan) instead, so a plan change takes effect on the next quote. Raises only when neither feed answers; smart_quote
    then re-quotes and finally skips the order. The keys are never read here; Alpaca's answer decides."""
    from alpaca.data.enums import DataFeed
    from alpaca.data.requests import StockLatestQuoteRequest
    if "client" not in _QUOTES:
        _QUOTES["client"] = quote_client()
    err = None
    for feed in ("sip", "iex"):
        try:
            req = StockLatestQuoteRequest(symbol_or_symbols=sym, feed=DataFeed(feed))
            q = _QUOTES["client"].get_stock_latest_quote(req)[sym]
            return _safe_number(q.bid_price), _safe_number(q.ask_price), q.timestamp, feed
        except Exception as e:
            err = e
            if feed == "sip" and not _QUOTES.get("sip_note"):   # say it once per run
                _QUOTES["sip_note"] = True
                print(f"  Quotes: SIP not available ({str(e)[:80]}) - using IEX")
    raise err

def _tick(price, up):
    """Price on Alpaca's tick (cents, or 4 decimals under $1), rounded up for a buy, down for a sell."""
    step = 100 if price >= 1 else 10_000
    x = round(price * step, 6)
    return (math.ceil(x) if up else math.floor(x)) / step

def smart_quote(sym, side, passive=False):
    """Limit from the live SIP quote.

    Default (aggressive fill): buy at ask + 0.05%, sell at bid - 0.05% (LIMIT_OFFSET).
    passive=True (Chirag Oct 30): buy at BID, sell at ASK — no chase; may not fill; ignores
    quote age / wide-spread skips (after-hours quotes are often stale/wide).

    Returns {bid, ask, spread_pct, limit, feed, skip}. skip is None when usable.
    """
    import time
    from datetime import datetime, timezone
    q = {}
    for n in range(QUOTE_TRIES):
        if n:
            time.sleep(QUOTE_RETRY_SECS)
        try:   # never raises: no answer from either feed (or an odd one) is just a bad quote
            bid, ask, t, feed = _latest_quote(sym)
            age = (datetime.now(timezone.utc) - t).total_seconds() if t is not None else float("inf")
        except Exception as e:
            q = {"skip": f"no quote ({str(e)[:60]})"}
            continue
        q = {"bid": bid, "ask": ask, "spread_pct": None, "limit": None, "feed": feed, "skip": None}
        if not (bid > 0 and ask >= bid):
            q["skip"] = "no usable quote (bid/ask missing)"
            continue
        mid = (bid + ask) / 2
        q["spread_pct"] = round((ask - bid) / mid * 100, 3)
        if passive:
            # SELL @ ASK, BUY @ BID (tick toward not crossing the other side)
            q["limit"] = _tick(ask, False) if side == "SELL" else _tick(bid, False)
            return q
        if age > QUOTE_MAX_AGE_SECS:
            q["skip"] = f"stale quote ({age:.0f} s old)" if math.isfinite(age) else "stale quote (no time)"
        elif (ask - bid) / mid > MAX_SPREAD:
            q["skip"] = f"spread too wide ({q['spread_pct']:.2f}% > {MAX_SPREAD:.1%})"
        else:
            q["limit"] = _tick(ask * (1 + LIMIT_OFFSET), True) if side == "BUY" else _tick(bid * (1 - LIMIT_OFFSET), False)
            return q
    return q

PRICE_COLUMNS = ["Feed", "Bid", "Ask", "Spread_%", "Limit", "Fill_Price", "Slippage_%", "Cost_$"]

def _price_cols(q, side, fill_price=None, filled=0.0):
    """The order-log price columns: quote, limit, fill price and slippage vs the mid price (+ = it cost you)."""
    q = q or {}
    bid, ask = q.get("bid"), q.get("ask")
    row = {"Feed": q.get("feed"), "Bid": bid, "Ask": ask, "Spread_%": q.get("spread_pct"), "Limit": q.get("limit"),
           "Fill_Price": None, "Slippage_%": None, "Cost_$": None}
    fp = _safe_number(fill_price)
    if fp > 0:
        row["Fill_Price"] = fp
        if bid and ask:
            mid, sign = (bid + ask) / 2, (1 if side == "BUY" else -1)
            row["Slippage_%"] = round(sign * (fp - mid) / mid * 100, 3)
            row["Cost_$"] = round(sign * (fp - mid) * _safe_number(filled), 2)
    return row

def _append_order_log(log, log_csv):
    """Append rows to live_orders_log.csv. The first time new columns appear (the price columns) the file is
    rewritten once with the wider header, so old rows keep their values and the columns stay aligned."""
    os.makedirs(os.path.dirname(log_csv), exist_ok=True)
    if db.exists(log_csv):
        try:
            old = db.read_csv(log_csv)
        except Exception:
            old = None
        if old is not None and set(log.columns) - set(old.columns):
            concat_rows([old, log]).pipe(db.to_csv, log_csv, index=False)
            return
        if old is not None:
            log = log.reindex(columns=old.columns)
    log.pipe(db.to_csv, log_csv, mode="a", header=not db.exists(log_csv), index=False)

def _log_cost(run, log):
    """One plain run-log row: what the bid/ask spread cost on this run's orders (fill price vs the mid price)."""
    if "Limit" not in log.columns:
        return
    skipped = log["Status"].astype(str).str.contains("bad quote", na=False)
    cost = pd.to_numeric(log["Cost_$"], errors="coerce")
    filled = cost.notna()
    if log["Limit"].isna().all() and not skipped.any():
        return
    traded = (pd.to_numeric(log["Fill_Price"], errors="coerce") * pd.to_numeric(log["Shares"], errors="coerce"))[filled].sum()
    spread = pd.to_numeric(log["Spread_%"], errors="coerce").dropna()
    feed = log["Feed"].dropna()
    msg = f"Order prices ({'/'.join(sorted(set(map(str, feed)))).upper()} quotes): " if len(feed) else "Order prices: "
    if filled.any() and traded > 0:
        msg += (f"{int(filled.sum())} order(s) filled at limit prices. Paying the bid/ask spread cost about "
                f"${cost[filled].sum():,.2f} ({cost[filled].sum() / traded:.2%} of ${traded:,.0f} traded) vs the mid price")
    elif log["Limit"].notna().any():
        msg += f"{int(log['Limit'].notna().sum())} limit order(s) priced from live quotes; their cost shows once they fill"
    else:
        msg += "no order priced"
    if len(spread):
        msg += f"; typical spread {spread.median():.2f}%"
    if skipped.any():
        msg += (f". Not sent because the quote was bad (spread over {MAX_SPREAD:.1%}, stale or missing): "
                f"{_list_syms(zip(log.loc[skipped, 'Symbol'], log.loc[skipped, 'Shares']))} - tried again automatically "
                f"(see the order rows for when)")
    log_event(run, "warning" if skipped.any() else "ok", "no", msg + ". Nothing to do. Log: Reports/live_orders_log.csv")

def submit_paper(orders, positions=None, client=None, order_date=None):
    """Send the BUY/SELL rows as DAY market orders to the Alpaca LIVE account (sells first).

    Regular-hours market orders use fractional shares: quantities are rounded DOWN to 2
    decimals and rows with <=0 shares are skipped (reported as SKIPPED, not sent). A full
    exit sells the exact held quantity (e.g. 10.504 shares), so no dust is left.
    SELL rows are checked against `positions` ({SYMBOL: shares} from the live account when
    given): a symbol not held is SKIPPED, never submitted, and the sell quantity is
    clamped to the shares actually held (see _plan_qty).
    Every submitted order carries a deterministic `client_order_id` (see
    submit_paper_extended); `client`/`order_date` behave the same as there.
    """
    import trading_pause
    trading_pause.guard("paper_trade.submit_paper")             # Chirag, Dec 17, 2026: kill switch
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import MarketOrderRequest

    if client is None:
        client = paper_trading_client()
    date_str = order_date or _today_ct().date().strftime("%Y%m%d")
    results = []
    for r in orders[orders["Side"].isin(["SELL", "BUY"])].itertuples():
        qty, _, reason = _plan_qty(r.Symbol, r.Side, r.Shares, positions)
        if reason:
            results.append((r.Symbol, r.Side, r.Shares, reason))
            continue
        req = MarketOrderRequest(symbol=r.Symbol, qty=qty, time_in_force=TimeInForce.DAY,
                                 side=OrderSide.SELL if r.Side == "SELL" else OrderSide.BUY,
                                 client_order_id=_client_order_id(r.Symbol, r.Side, qty, 0, date_str))
        try:
            o = client.submit_order(req)
            results.append((r.Symbol, r.Side, qty, f"submitted ({getattr(o.status, 'value', o.status)})"))
        except Exception as e:  # keep going; report every failure
            results.append((r.Symbol, r.Side, qty, f"FAILED: {e}"))
    return pd.DataFrame(results, columns=["Symbol", "Side", "Shares", "Status"])


def _cancel_target_sells_for_orders(client, orders):
    """Before live SELLs, cancel any target_sells DAY+extended limits so qty is free."""
    try:
        import target_sells as ts
    except Exception:
        return
    if orders is None or getattr(orders, "empty", True):
        return
    sells = orders[orders["Side"] == "SELL"]["Symbol"].astype(str).str.upper().unique() if "Side" in orders.columns else []
    for sym in sells:
        try:
            oid, note = ts.cancel_for_symbol(client, sym, reason="pipeline sell")
            if oid:
                print(f"  Canceled target sell for {sym}: {note}")
        except Exception as e:
            print(f"  WARNING: could not cancel target sell for {sym}: {e}")


def _remove_targets_from_results(results, source="pipeline", positions=None):
    """Drop the target-sell entry when a SELL *exit* actually filled (not trims, STAGED, 0-fill)."""
    if results is None or getattr(results, "empty", True):
        return
    cols = set(results.columns)
    if "Side" not in cols or "Symbol" not in cols:
        return
    for r in results.itertuples():
        side = str(getattr(r, "Side", "")).upper()
        if side != "SELL":
            continue
        status = str(getattr(r, "Status", getattr(r, "status", "")) or "")
        status_u = status.upper()
        oid = getattr(r, "Order_ID", None)
        if oid is None or oid == "" or str(oid).lower() in ("none", "nan"):
            continue
        if any(tok in status_u for tok in ("SKIP", "FAIL", "REFUSED", "STAGED", "WAITING")):
            continue
        # Require an actual fill signal ("COMPLETED via limit" is only the morning submit).
        filled_hint = ("FILLED" in status_u or "(FILLED)" in status_u
                       or status_u.startswith("FILLED") or " FILL" in f" {status_u}")
        if not filled_hint:
            continue
        sym = str(getattr(r, "Symbol", "")).upper()
        if not sym:
            continue
        # Full exit only.
        shares = getattr(r, "Shares", None)
        if positions is not None and shares is not None:
            _, is_exit, _ = _plan_qty(sym, "SELL", shares, positions)
            if not is_exit:
                continue
        try:
            import target_sells as ts
            if ts.remove_target(sym, reason=f"{source} sold"):
                print(f"  Removed target sell entry for {sym}")
        except Exception:
            pass


def submit_paper_extended(orders, positions=None, record=None, client=None, order_date=None, passive=False):
    """Send the BUY/SELL rows as DAY limit orders at the planned (closing) price, eligible for
    extended-hours (after-hours) execution on the Alpaca LIVE account (sells first).
    passive=True: SELL limit = ASK, BUY limit = BID (no 0.05% chase; Chirag Oct 30).

    After hours = WHOLE shares only: the planned 2-decimal quantity is floored to whole
    shares for the limit order. The fractional rest (e.g. 0.58 of a planned 3.58, or the
    0.054 of a 1.054-share exit) stays in the pending entry ("qty" = planned, "order_qty" =
    whole shares sent) and the next morning's regular-hours fill check buys/sells it with a
    fractional DAY limit order. A row with <1 whole share is STAGED for the morning (when
    `record` is given) instead of submitted; without `record` it is SKIPPED.
    SELL rows are checked against `positions` ({SYMBOL: shares} from the live account when
    given): a symbol not held is SKIPPED, never submitted, and the sell quantity is
    clamped to the shares actually held.
    `record`, when given, is called after each successful submission with the pending-order
    entry dict(symbol, side, qty, limit_price, order_id) so the caller can persist it
    incrementally (a retry then skips already-submitted rows instead of duplicating them).
    Every submitted order carries a deterministic `client_order_id`
    (live-YYYYMMDD-SIDE-SYMBOL-qty-pricecents, via _client_order_id): a crash between the
    broker submit and the local record cannot duplicate the order on retry - the retry
    reconciles with the broker (see _evening_submitted_on_broker).
    Limit price: from the latest quote (smart_quote: buy at the ask + 0.05%, sell at the bid - 0.05%). A bad quote
    (missing, stale, spread over 0.5%), or a buy whose ask moved more than the 1% cushion above the planned price
    (it might not fit the cash), is not sent: it is STAGED for the next business day's 9 AM CT check.
    `client`, when given, is the Alpaca client to use (otherwise one is created);
    `order_date` ("YYYYMMDD") stamps the client order ids (defaults to today, CT).
    Returns a DataFrame [Symbol, Side, Shares, Order_ID, Status] + the price columns; Order_ID is None when not submitted.
    """
    import trading_pause
    trading_pause.guard("paper_trade.submit_paper_extended")             # Chirag, Dec 17, 2026: kill switch
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import LimitOrderRequest

    if client is None:
        client = paper_trading_client()
    date_str = order_date or _today_ct().date().strftime("%Y%m%d")
    results = []
    _cancel_target_sells_for_orders(client, orders)

    for r in orders[orders["Side"].isin(["SELL", "BUY"])].itertuples():
        planned, is_exit, reason = _plan_qty(r.Symbol, r.Side, r.Shares, positions)
        if reason:
            results.append((r.Symbol, r.Side, r.Shares, None, reason))
            continue
        price = _limit_price(r.Price)
        if not price:
            results.append((r.Symbol, r.Side, planned, None, "SKIPPED: no price"))
            continue
        # A BUY sized down to the cash free right now keeps its FULL plan in the pending entry
        # (Plan_Shares): the 9 AM check buys the rest that fits then.
        plan_total = max(planned, _floor2(getattr(r, "Plan_Shares", planned))) if r.Side == "BUY" else planned
        entry = {"symbol": r.Symbol, "side": r.Side, "qty": plan_total, "limit_price": price,
                 "order_id": None, "exit": is_exit}
        qty = int(math.floor(planned))  # after hours: whole shares only
        if qty < 1:
            if record is None:
                results.append((r.Symbol, r.Side, planned, None, "SKIPPED: <1 whole share"))
            else:
                record(entry)  # the morning fill check sends it as a fractional limit order
                results.append((r.Symbol, r.Side, planned, None,
                                "STAGED for morning (<1 whole share after hours)"))
            continue
        q = smart_quote(r.Symbol, r.Side, passive=passive)
        why = q["skip"]
        if not passive:
            why = why or (f"ask ${q['ask']:g} is over {CASH_CUSHION:.0%} above the planned ${price:g}"
                          if r.Side == "BUY" and q.get("limit") and q["limit"] > price * (1 + CASH_CUSHION) else None)
        if why:
            if record is None:
                results.append((r.Symbol, r.Side, planned, None, f"SKIPPED (bad quote: {why})", q))
            else:
                day = _next_9am()
                record({**entry, "quote": q, "retry_on": day.date().isoformat()})   # one retry slot: that 9 AM check
                results.append((r.Symbol, r.Side, planned, None,
                                f"STAGED for {day:%a %b} {day.day} 9 AM CT (bad quote: {why})", q))
            continue
        req = LimitOrderRequest(symbol=r.Symbol, qty=qty, limit_price=q["limit"],
                                time_in_force=TimeInForce.DAY, extended_hours=True,
                                side=OrderSide.SELL if r.Side == "SELL" else OrderSide.BUY,
                                client_order_id=_client_order_id(r.Symbol, r.Side, qty, price, date_str))
        try:
            o = client.submit_order(req)
            rest = round(plan_total - qty, 9)
            note = f" + {rest:g} fractional rest next morning" if rest > 0 else ""
            results.append((r.Symbol, r.Side, qty, str(o.id),
                            f"submitted ({getattr(o.status, 'value', o.status)}) at ${q['limit']:g}{note}", q))
            if record is not None:
                record({**entry, "order_qty": qty, "order_id": str(o.id), "quote": q})
        except Exception as e:  # keep going; report every failure
            results.append((r.Symbol, r.Side, qty, None, f"FAILED: {e}", q))
    out = pd.DataFrame([x[:5] for x in results], columns=["Symbol", "Side", "Shares", "Order_ID", "Status"])
    prices = [_price_cols(x[5] if len(x) > 5 else None, x[1]) for x in results]
    return out.join(pd.DataFrame(prices, columns=PRICE_COLUMNS, index=out.index))

def _next_9am(row=None, pend=None):
    """9:00 AM CT of the next business day: the one retry slot of an order skipped for a bad quote.
    None when `row`'s decision is replaced by a newer one before then (it would be dropped unsent)."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from run_all import next_trading_day_after
    d = next_trading_day_after(_today_ct().date())
    t = datetime(d.year, d.month, d.day, 9, 0, tzinfo=ZoneInfo("America/Chicago"))
    exp = _order_expiry(row, pend or {}) if row is not None else None
    return None if exp is not None and exp <= t else t

# ----------------------------------------------------------------------------- crash-safe order ids + broker reconciliation
def _id_symbol(symbol):
    """The symbol as written in our client order ids (BRK.B -> BRKB)."""
    return re.sub(r"[^A-Z0-9]", "", str(symbol).upper())

def _client_order_id(symbol, side, qty, price, date_str, kind=""):
    """Deterministic client order id, stable across retries of the same plan.

    Format: live-[kind-]YYYYMMDD-SIDE-SYMBOL-qty-pricecents (<=48 chars, Alpaca-safe).
    `kind="fill"` marks morning fill-check completion orders, `kind="rest<order id>"` a BUY rest that did not fit
    in an earlier check's cash (trade_audit.py recognizes both). Because the id is
    deterministic, a crash between the broker submit and the local pending-file record
    cannot duplicate the order: the retry finds it on the broker by id.
    """
    sym = _id_symbol(symbol)
    kind = re.sub(r"[^a-z0-9]", "", str(kind).lower())
    try:
        cents = int(round(float(price) * 100))
    except (TypeError, ValueError, OverflowError):
        cents = 0
    # NOTE: qty is intentionally truncated to whole shares in the id (not rounded to
    # cents): morning completion quantities are 2-decimal, and a retry that recomputes
    # a slightly smaller remainder must still match the crashed attempt's order on the
    # broker for the no-duplicate recovery in _morning_completion_plan.
    tag = f"live-{kind + '-' if kind else ''}{date_str}-{side}-{sym}-{int(_safe_number(qty))}-{cents}"
    return tag[:48]

def _broker_orders_by_client_id(client):
    """{client_order_id: order} for the broker's recent orders (open + closed).

    Returns None when the broker cannot be read: the evening treats that as "nothing
    found" (the local pending file stays the primary record), the morning fill check
    aborts instead (it must never place an order it cannot de-duplicate).
    """
    try:
        from alpaca.common.enums import Sort               # alpaca-py: the sort enum lives in alpaca.common
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest
        req = GetOrdersRequest(status=QueryOrderStatus.ALL, limit=500, direction=Sort.DESC)
        out = {}
        for o in client.get_orders(req):
            cid = getattr(o, "client_order_id", "") or ""
            if cid:
                out[cid] = o
        return out
    except Exception as e:
        print(f"WARNING: broker order reconciliation read failed ({e})")
        return None

def _evening_submitted_on_broker(client, date_str):
    """{(SYMBOL, SIDE)} already submitted to the broker this evening (any status); SYMBOL as in the id (_id_symbol).

    Matches our deterministic client_order_id prefix live-YYYYMMDD-SIDE-SYMBOL- (morning
    fill-check orders, live-fill-..., are excluded). A row found here was submitted before
    a crash, so its local record never got written; skipping it on retry is always safe
    because the morning fill check completes any unfilled remainder.
    """
    out = set()
    for cid in _broker_orders_by_client_id(client) or {}:
        parts = cid.split("-")
        if len(parts) < 6 or parts[0] != "live" or parts[1] == "fill":
            continue
        if parts[1] != date_str:
            continue  # another evening's orders
        out.add((parts[3], parts[2]))  # (SYMBOL, SIDE)
    return out

SELL_SETTLE_WAIT_SECS = 120  # bounded wait for evening SELL fills before sizing/submitting BUYs
SELL_SETTLE_POLL_SECS = 10
TERMINAL_STATUSES = {"filled", "canceled", "cancelled", "expired", "rejected", "done_for_day"}

def _wait_for_terminal_all(client, order_ids, timeout_secs=SELL_SETTLE_WAIT_SECS,
                           poll_secs=SELL_SETTLE_POLL_SECS):
    """{order_id: (status, filled_qty)} after a bounded wait for terminal states.

    Best effort: ids still open when the timeout expires keep their last seen status.
    Used after the evening SELLs so the BUYs are sized on fresh buying power.
    """
    import time

    state, remaining = {}, list(dict.fromkeys(order_ids))
    deadline = time.time() + timeout_secs
    while remaining:
        still = []
        for oid in remaining:
            try:
                o = client.get_order_by_id(oid)
                raw = o.status
                st = raw.value.lower() if hasattr(raw, "value") else str(raw).lower()
                try:
                    fq = _safe_number(o.filled_qty)
                except (TypeError, ValueError):
                    fq = 0.0
                state[oid] = (st, fq)
                if st not in TERMINAL_STATUSES:
                    still.append(oid)
            except Exception:
                state[oid] = ("gone", 0.0)  # gone from the broker - treat as terminal
        remaining = still
        if remaining:
            if time.time() >= deadline:
                break
            time.sleep(poll_secs)
    return state

def _read_buying_power(client):
    """Fresh buying power from the broker, or None when unreadable.

    Buying power is what Alpaca will actually let the account spend. Margin is
    disabled on this account, so buying power equals cash in practice. The evening
    and morning BUY guards are capped at this number.
    """
    try:
        bp = float(client.get_account().buying_power)
    except Exception:
        return None
    return bp if math.isfinite(bp) and bp >= 0 else None

def _stage_orders_for_morning(orders_df, positions, record, reason, extra=None):
    """Stage order rows for the morning fill-check instead of submitting them.

    Used when BUYs cannot be safely sized in the evening (SELLs did not settle in
    time, or buying power is unreadable): the full-size rows are recorded in the
    pending file with no broker order id, and the morning fill-check submits them
    as regular-hours limit orders after the SELLs complete, with its own
    affordability check. This keeps a transient evening condition from permanently
    shrinking the BUY plan (Bug 1) or submitting oversized BUYs (Bug 2).
    `extra`: optional dict merged into each staged entry (e.g. send_now).
    Returns a results DataFrame with STAGED statuses.
    """
    cols = ["Symbol", "Side", "Shares", "Order_ID", "Status"]
    staged, skipped = [], []
    for r in orders_df[orders_df["Side"].isin(["SELL", "BUY"])].itertuples():
        # Morning = regular-hours limit orders: 2-decimal shares, exact qty for full exits.
        qty, is_exit, qty_reason = _plan_qty(r.Symbol, r.Side, r.Shares, positions)
        if qty_reason:
            skipped.append((r.Symbol, r.Side, r.Shares, None, qty_reason))
            continue
        limit_price = _limit_price(r.Price)
        if not limit_price:
            skipped.append((r.Symbol, r.Side, r.Shares, None, "SKIPPED: no price"))
            continue
        entry = {"symbol": r.Symbol, "side": r.Side, "qty": qty,
                 "limit_price": limit_price, "order_id": None, "exit": is_exit}
        if extra:
            entry.update(extra)
        staged.append(entry)
        if record is not None:
            record(entry)  # incremental: a crash still leaves these staged
    return pd.DataFrame(
        [(s["symbol"], s["side"], s["qty"], None, reason) for s in staged] + skipped,
        columns=cols)

def submit_paper_extended_sequenced(orders, positions=None, record=None, client=None, order_date=None, passive=False):
    """Evening extended-hours submission: SELLs first, then BUYs sized from the cash actually free.
    passive: forwarded to submit_paper_extended (SELL@ASK / BUY@BID).

    1. Submits the SELL rows as extended-hours limit orders (each recorded).
    2. Waits (bounded, SELL_SETTLE_WAIT_SECS) for the sells to fill - a sell's cash is only
       spendable once it fills.
    3. Reads BUYING POWER fresh from the broker and sizes the BUYs to it, keeping the 1% cushion
       (apply_buying_power_guard). Each BUY gets the part that fits (whole shares after hours);
       its pending entry keeps the FULL plan, so the 9 AM check buys the rest from the cash
       free then (e.g. once the sells filled). A BUY with no room at all is STAGED for 9 AM.
    4. Buying power unreadable: all BUYs are STAGED for 9 AM (never sent unsized).
    A crash between steps is safe: every submitted row carries a deterministic
    client_order_id and is recorded incrementally; a retry reconciles with the broker
    and the morning fill check completes any remainder.
    Returns the concatenated results DataFrame.
    """
    import trading_pause
    trading_pause.guard("paper_trade.submit_paper_extended_sequenced")             # Chirag, Dec 17, 2026: kill switch
    if client is None:
        client = paper_trading_client()
    sells = orders[orders["Side"] == "SELL"]
    buys = orders[orders["Side"] == "BUY"]
    sell_results = submit_paper_extended(sells, positions=positions, record=record,
                                         client=client, order_date=order_date, passive=passive)
    # Default: wait for sells to free cash, then size buys. passive: Chirag does not chase —
    # sells may not fill, so size buys from cash on hand NOW (no wait, no assumed sell proceeds).
    if not passive:
        sell_ids = [oid for oid in sell_results["Order_ID"] if oid]
        if sell_ids:
            _wait_for_terminal_all(client, sell_ids)
    fresh_bp = _read_buying_power(client)
    if fresh_bp is None:
        buy_results = _stage_orders_for_morning(
            buys, positions, record, "STAGED for morning (buying power unreadable - the 9 AM check sizes it from real cash)")
        return concat_rows([sell_results, buy_results])
    fit = apply_buying_power_guard(buys, fresh_bp, fractional=True)
    fit["Plan_Shares"] = buys["Shares"]
    buy_results = submit_paper_extended(fit[fit["Side"] == "BUY"], positions=positions, record=record,
                                        client=client, order_date=order_date, passive=passive)
    later = buys.loc[fit.index[fit["Side"] != "BUY"]]
    if len(later):
        buy_results = concat_rows([buy_results, _stage_orders_for_morning(
            later, positions, record, "STAGED for morning (no free cash yet - the 9 AM check buys what fits)")])
    _remove_targets_from_results(sell_results, source="pipeline_sell", positions=positions)
    return concat_rows([sell_results, buy_results])

def _morning_completion_plan(broker_by_cid, sym, side, qty, price, date_str, kind="fill"):
    """(client_order_id, qty_to_order, prior_order): crash-safe morning completion plan.

    A crash between the morning submit and the local record leaves the completion order
    on the broker. If a prior attempt's order already covers the quantity, returns
    (None, 0, prior_order) so the caller marks it completed instead of duplicating.
    Otherwise the already-filled part is subtracted and a fresh deterministic id
    (suffixed -rN when needed) is returned for the rest. kind="rest<parent order id[:6]>" (live-rest1a2b3c-...) for a BUY
    rest that did not fit in the cash of an earlier check, so its ids never collide with that check's own order (nor
    with the order of an earlier rest of the same row).
    """
    base = _client_order_id(sym, side, qty, price, date_str, kind=kind)
    cid, n, covered = base, 2, 0.0
    while cid in broker_by_cid:
        prior = broker_by_cid[cid]
        pf = _safe_number(prior.filled_qty)
        raw = getattr(prior, "status", "")
        st = (raw.value if hasattr(raw, "value") else str(raw)).lower()
        if st not in TERMINAL_STATUSES or pf >= qty - covered:
            return None, 0, prior  # still working, or already covers the rest: never duplicate
        covered += pf
        cid, n = (base + f"-r{n}")[:48], n + 1
    # The caller's qty is already 2-decimal (or the exact held qty of a full exit).
    return cid, (qty if covered == 0 else _floor2(qty - covered)), None

def _symbol_state(client, sym):
    """(shares held, [open orders]) for one symbol, read fresh from the broker right before
    a morning order; (None, None) when either read fails (the caller fails closed)."""
    try:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest
        import holdings
        held = holdings.held_qty(client).get(sym, 0.0)
        open_orders = []
        for o in client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[sym])):
            raw = getattr(o, "status", "")
            st = (raw.value if hasattr(raw, "value") else str(raw)).lower()
            if str(getattr(o, "symbol", "")).upper() == sym and st not in TERMINAL_STATUSES:
                open_orders.append(o)
    except Exception:
        return None, None
    return held, open_orders

def _today_ct():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/Chicago"))

def _todays_recorded_orders(pending_path=PENDING_ORDERS_JSON):
    """{(symbol, side)} already submitted or staged by an earlier --trade run this evening.

    Makes an evening retry idempotent: rows recorded in today's pending file are skipped
    instead of being sent to the broker a second time. FAILED submits are staged into the
    pending file (no order_id) for the next fill-check; they also appear here so an evening
    retry does not double-submit the same (symbol, side).
    """
    try:
        with open(pending_path) as f:
            pend = json.load(f)
    except (OSError, ValueError):
        return set()
    today = _today_ct().date().isoformat()
    if pend.get("evening_date") != today:
        return set()
    # Leftovers kept from an earlier evening carry their own evening_date - not "this evening".
    return {(str(o.get("symbol", "")).upper(), str(o.get("side", "")).upper())
            for o in pend.get("orders", []) if (o.get("evening_date") or today) == today}

def record_pending_order(entry, meta, pending_path=PENDING_ORDERS_JSON):
    """Append one submitted/staged evening order to the pending file (atomic, de-duplicated).

    Called after each successful evening submission so a crash mid-batch still leaves the
    submitted orders recorded - a retry then skips them instead of duplicating them.
    Entries are keyed by (symbol, side): re-recording replaces the old entry. Unfinished
    leftovers from an earlier evening (the Mac slept through the 9 AM check) are KEPT for the
    next 9 AM retry, each stamped with its own evening_date (its completion order ids use it);
    a leftover for a symbol this evening trades is dropped - the new plan was sized from the
    current holdings and supersedes it.
    """
    now_ct = _today_ct()
    today = now_ct.date().isoformat()
    entry = {**entry, "recorded_at": now_ct.isoformat(timespec="seconds"), "decision": meta.get("decision")}
    try:
        with open(pending_path) as f:
            pend = json.load(f)
    except (OSError, ValueError):
        pend = {}
    existing = pend.get("orders", []) if isinstance(pend, dict) else []
    if existing and pend.get("evening_date") != today:
        old_date = pend.get("evening_date")
        existing = [{**o, "evening_date": o.get("evening_date") or old_date} for o in existing if isinstance(o, dict)]
        print(f"NOTE: keeping {len(existing)} unfinished order(s) from {old_date} for the next 9 AM check.")
        pend = {}
    key = (str(entry["symbol"]).upper(), str(entry["side"]).upper())
    orders_list = [o for o in existing
                   if (str(o.get("symbol", "")).upper(), str(o.get("side", "")).upper()) != key
                   and not ((o.get("evening_date") or today) != today
                            and str(o.get("symbol", "")).upper() == key[0])]
    orders_list.append(entry)
    payload = {"evening_date": today,
               "submitted_at_ct": now_ct.strftime("%Y-%m-%d %H:%M:%S"),
               "target_source": (pend.get("target_source") if isinstance(pend, dict) else None) or meta.get("source"),
               "as_of": (pend.get("as_of") if isinstance(pend, dict) else None) or meta.get("as_of"),
               "orders": orders_list}
    if meta.get("send_now") or entry.get("send_now") or (isinstance(pend, dict) and pend.get("send_now")):
        payload["send_now"] = True
    os.makedirs(os.path.dirname(pending_path), exist_ok=True)
    tmp = pending_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=1)
    os.replace(tmp, pending_path)

def _order_expiry(row, pend):
    """When a pending row is superseded: the first decision slot (2:30 PM CT) after it was recorded (rows without
    recorded_at: after 2:30 PM CT on their evening date). None when it cannot be told, and for an earnings-day stop
    leftover (source earnings-stop): it is not a decision's order, so a newer decision never replaces it."""
    from datetime import datetime

    import backtest_engine as be
    if row.get("source") == "earnings-stop":
        return None
    try:
        t = datetime.fromisoformat(str(row["recorded_at"]))
    except (KeyError, TypeError, ValueError):
        try:
            t = be.decision_slot(str(row.get("evening_date") or pend.get("evening_date")))
        except (TypeError, ValueError):
            return None
    return be.next_decision_slot(t if t.tzinfo else t.replace(tzinfo=be.CENTRAL))

def superseded_orders(now, pending_path=None):
    """Pending rows whose decision was replaced by a newer one (the next decision slot has passed). [] when none."""
    pending_path = pending_path or PENDING_ORDERS_JSON
    try:
        with open(pending_path) as f:
            pend = json.load(f)
    except (OSError, ValueError):
        return []                      # missing, or corrupt (the fill check reports that)
    rows = pend.get("orders") if isinstance(pend, dict) else None
    out = []
    for o in rows or []:
        exp = _order_expiry(o, pend) if isinstance(o, dict) else None
        if exp is not None and exp <= now:
            out.append(o)
    return out

def drop_superseded_orders(now=None, pending_path=None):
    """Remove the superseded rows from the pending file and log one run-log row: they are never sent - the newer decision re-plans
    the account. Unfinished orders of a decision can therefore only be completed until the next decision slot.
    Returns the dropped rows."""
    now, pending_path = now or _today_ct(), pending_path or PENDING_ORDERS_JSON
    old = superseded_orders(now, pending_path)
    if not old:
        return []
    with open(pending_path) as f:
        pend = json.load(f)
    pend["orders"] = [o for o in pend["orders"] if o not in old]
    if pend["orders"]:
        tmp = pending_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(pend, f, indent=1)
        os.replace(tmp, pending_path)
    else:
        os.remove(pending_path)
    log_event("Fill check", "warning", "no",
              f"{len(old)} unsent order(s) ({_list_syms([(o.get('symbol'), o.get('qty')) for o in old])}) belonged to an "
              f"earlier decision; a newer decision replaced it, so they were not sent. No money moved.",
              details="; ".join(f"{o.get('side')} {o.get('symbol')} {o.get('qty')} recorded {o.get('recorded_at') or o.get('evening_date')}"
                              for o in old))
    return old

def _wait_terminal(client, order_id, tries=10, pause=0.5):
    """True once the broker reports the order in a terminal state (best effort, ~5 s max).

    Used after canceling a stale evening order: confirms the cancel took effect before
    the morning fill check submits the remainder, so a fill in between cannot double-fill.
    """
    import time

    for _ in range(tries):
        try:
            cur = client.get_order_by_id(order_id)
        except Exception:
            return False  # unreadable: cannot confirm the cancel - fail closed (retry later)
        raw = cur.status
        st = raw.value.lower() if hasattr(raw, "value") else str(raw).lower()
        if st in TERMINAL_STATUSES:
            return True
        time.sleep(pause)
    return False

def _cap_at_ask(q, sym, at_ask):
    """A pending row marked at_ask (manual replacement buys, manual_trade.py): its limit is never above the ask."""
    if sym in at_ask and q.get("limit") and q.get("ask"):
        return {**q, "limit": min(float(q["limit"]), float(q["ask"]))}
    return q

def complete_unfilled_orders(pending_path=PENDING_ORDERS_JSON, log_csv=ORDER_LOG_CSV):
    """Morning fill check for the previous evening's extended-hours orders (LIVE).

    Reads Reports/live_pending_orders.json (written by auto_trade), checks each order's fill
    status on Alpaca, and for anything not fully filled submits a regular-hours DAY LIMIT order for the rest in
    fractional shares (2 decimals, rounded down; the exact held quantity for a full exit),
    including the fractional part the whole-share evening order left out. A still-open
    evening order is canceled first and the cancel must be confirmed; the final fill count
    is re-read after the cancel. Right before each order the holding and open orders for
    the symbol are re-read; an open order for the symbol means nothing is sent (kept for
    retry). Nothing is sent while the market is closed. A BUY rest worth under $1 is not
    ordered (Alpaca minimum). Completion marks are saved after every order.
    Partial fills are handled: only the unfilled remainder is ordered.
    Prices (smart_quote): buy at the ask + 0.05%, sell at the bid - 0.05%. A bad quote (missing, stale, spread over
    0.5%) sends nothing: the row waits for the next business day's 9 AM CT check (one retry slot); a bad quote there
    goes to the normal retries below. A limit not filled after LIMIT_WAIT_SECS is canceled (confirmed) and replaced
    once at a fresh quote; a replacement still open is left working and looked at again by the next 9 AM CT check.
    Cash: SELLs go first (and are waited on); each BUY is sized to the cash free right then (its limit x 1.01 per share).
    If only part fits, that part is bought; if under $1 fits, it is logged NO FILL (not enough
    cash) and dropped - the next Friday rebalance re-plans it. Rows left over from an earlier
    evening are completed too, until the next decision slot (then drop_superseded_orders removes them).
    Orders staged by a past-7PM evening run (no broker order id) were never submitted, so the
    full quantity is sent as a regular-hours limit order.
    A rejected evening order is never auto-retried - it is logged as REJECTED for review
    and dropped from the pending list.

    Fail closed: when the live positions cannot be read, the run aborts with RuntimeError
    (the pending file is kept for a retry) instead of completing SELL remainders unclamped.

    Crash-safe morning orders: each completion order carries a deterministic client_order_id
    (live-fill-YYYYMMDD-SIDE-SYMBOL-qty-...). A previous attempt that crashed between its
    submit and its local record is found on the broker by id and marked ALREADY COMPLETED
    instead of duplicated.

    The pending file is removed once every order reached a terminal state without a FAILED
    completion; if any completion failed, only the failed rows are kept (with per-row
    completion marks) so a retry never re-orders what already completed.
    Appends the morning orders to Reports/live_orders_log.csv (same columns as the evening log).
    Returns a DataFrame [Symbol, Side, Shares, Order_ID, Status].
    """
    import trading_pause
    trading_pause.guard("paper_trade.complete_unfilled_orders")             # Chirag, Dec 17, 2026: kill switch
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import LimitOrderRequest

    cols = ["Symbol", "Side", "Shares", "Order_ID", "Status"]

    def _remainder(qty, filled, have, is_exit):
        """Unfilled remainder: 2 decimals rounded DOWN, clamped to `have` (shares held,
        SELLs only). A full exit sells the exact held quantity, fraction included."""
        if is_exit and have is not None:
            rem = min(qty - filled, have)
            return have if have - rem < 1e-6 else max(rem, 0.0)
        rem = _floor2(qty - filled)
        return min(rem, _floor2(have)) if have is not None else rem

    def _retry(o, sym, side, q, oid, why):
        """Keep row `o` for the next fill check (every 30 min in market hours), at most MAX_FILL_TRIES times."""
        o["tries"] = int(_safe_number(o.get("tries"), default=0)) + 1
        if o["tries"] < MAX_FILL_TRIES:
            results.append((sym, side, q, oid, f"FAILED (try {o['tries']} of {MAX_FILL_TRIES}, retrying in 30 min): {why}"))
            to_retry.append(o)
        else:
            results.append((sym, side, q, oid, f"FAILED (gave up after {o['tries']} tries): {why}"))

    def _save_pending():
        """Persist per-row completion marks right away, so a crash mid-run never re-orders a row."""
        try:
            tmp = pending_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(pend, f, indent=1)
            os.replace(tmp, pending_path)
        except Exception as e:
            print(f"WARNING: could not save completion marks ({e}) - broker order ids still prevent duplicates")

    def _quote_skip(o, sym, side, q_qty, oid, q):
        """Bad quote: nothing is sent. Before QUOTE_SAME_DAY_UNTIL the row waits for the next fill check today (wide
        spreads right after the open settle within minutes). Later, the row waits for the next business day's 9 AM CT
        check (its one retry slot); a bad quote at that check (or when the next decision comes before it) goes to _retry."""
        px[len(results)] = _price_cols(q, side)
        now = _today_ct()
        if not o.get("retry_on") and (now.hour, now.minute) < QUOTE_SAME_DAY_UNTIL:
            results.append((sym, side, q_qty, oid, f"SKIPPED for now (bad quote: {q['skip']}) - tried again at "
                                                   f"the next fill check today (every 30 min)"))
            to_retry.append(o)
            return
        day = _next_9am(o, pend)
        if day is not None and not o.get("retry_on"):
            o["retry_on"] = day.date().isoformat()
            results.append((sym, side, q_qty, oid, f"SKIPPED for now (bad quote: {q['skip']}) - tried again "
                                                   f"{day:%a %b} {day.day} at the 9 AM CT check"))
            to_retry.append(o)
        else:
            _retry(o, sym, side, q_qty, oid, f"bad quote: {q['skip']}")

    def _read(order_id):
        """(status, filled qty, average fill price) of one order, or None when it can't be read."""
        try:
            x = client.get_order_by_id(order_id)
        except Exception:
            return None
        raw = getattr(x, "status", "")
        return ((raw.value if hasattr(raw, "value") else str(raw)).lower(), _safe_number(x.filled_qty),
                _safe_number(getattr(x, "filled_avg_price", None)))

    def _carry(p, rest, order_id, why):
        """A new pending row for the unfilled rest of limit order p, for the next business day's 9 AM CT check.
        order_id = the order still working (that check reads its fills first) or None (nothing working: sent fresh).
        A row tied to a working order must carry that order's FULL quantity: the 9 AM check counts the order's
        cumulative filled_qty against it, so a partly filled order is completed exactly once.
        """
        o = p["row"]
        day = _next_9am(o, pend)
        if order_id and day is None:   # the next decision comes first: the order just works until the close
            results.append((p["sym"], p["side"], rest, order_id, f"WORKING ({why}) - left open until the close"))
            return
        row = {k: v for k, v in o.items() if k not in ("completed_order_id", "tries", "cash_waits", "retry_on")}
        row.update(qty=rest, order_qty=rest if order_id else None, order_id=order_id, rest_of=p["id"],
                   evening_date=o.get("evening_date") or pend.get("evening_date"))
        if day is not None:
            row["retry_on"] = day.date().isoformat()
        to_retry.append(row)
        pend["orders"] = pend.get("orders", []) + [row]
        _save_pending()
        results.append((p["sym"], p["side"], rest, order_id, f"CARRIED ({why}) - goes to the "
                        + (f"{day:%a %b} {day.day} 9 AM CT check" if day else "next fill check")))

    def _chase(orders):
        """Wait up to LIMIT_WAIT_SECS for this run's new limit orders to fill. One not fully filled is canceled (the
        cancel must be confirmed) and its rest replaced ONCE at a fresh quote. A replacement still not filled after a
        second wait is left working (DAY) and looked at again by the next business day's 9 AM CT check."""
        todo = [p for p in orders if not p.get("chased")]
        for first in (True, False):
            if not todo:
                return
            _wait_for_terminal_all(client, [p["id"] for p in todo], timeout_secs=LIMIT_WAIT_SECS,
                                   poll_secs=LIMIT_POLL_SECS)
            replaced = []
            for p in todo:
                p["chased"], side = True, p["side"]
                cur = _read(p["id"])
                if cur is not None:
                    px[p["i"]] = _price_cols(p["q"], side, cur[2], cur[1])
                    if cur[1] >= p["qty"] - 1e-9:
                        continue                                   # filled
                if cur is None or not first:
                    filled0 = cur[1] if cur is not None else 0.0   # full qty: the 9 AM check subtracts all its fills
                    _carry(p, p["qty"], p["id"], "limit not filled yet"
                           + (f", {filled0:g} of {p['qty']:g} filled so far" if filled0 else ""))
                    continue
                try:
                    client.cancel_order_by_id(p["id"])
                except Exception:
                    pass
                cur = _read(p["id"]) if _wait_terminal(client, p["id"]) else None
                if cur is None:                                    # cancel not confirmed: never a second order
                    _carry(p, p["qty"], p["id"], "limit not filled yet, cancel not confirmed")
                    continue
                px[p["i"]] = _price_cols(p["q"], side, cur[2], cur[1])
                rest = p["qty"] - cur[1] if p["exit"] else _floor2(p["qty"] - cur[1])
                if rest <= 1e-9 or (side == "BUY" and rest * p["q"]["limit"] < 1.0):
                    continue                                       # filled while canceling, or a rest under $1
                q = _cap_at_ask(smart_quote(p["sym"], side), p["sym"], at_ask)
                why = q["skip"] and f"bad quote: {q['skip']}"
                if not why and side == "BUY" and q["limit"] > p["q"]["limit"] * (1 + CASH_CUSHION):
                    why = f"price ran up over {CASH_CUSHION:.0%} since the first limit"
                if why:
                    _carry(p, rest, None, f"first limit filled {cur[1]:g} of {p['qty']:g}; {why}")
                    continue
                cid = p["cid"][:46] + "-c"
                req = LimitOrderRequest(symbol=p["sym"], qty=rest, limit_price=q["limit"], time_in_force=TimeInForce.DAY,
                                        side=OrderSide.SELL if side == "SELL" else OrderSide.BUY, client_order_id=cid)
                try:
                    m = client.submit_order(req)
                except Exception as e:
                    _carry(p, rest, None, f"replacement not accepted: {str(e)[:80]}")
                    continue
                i = len(results)
                px[i] = _price_cols(q, side)
                results.append((p["sym"], side, rest, str(m.id), f"REPLACED at a fresh quote, limit ${q['limit']:g} "
                                f"(the first limit filled {cur[1]:g} of {p['qty']:g} in {LIMIT_WAIT_SECS} s)"))
                replaced.append({**p, "qty": rest, "id": str(m.id), "cid": cid, "q": q, "i": i, "chased": False})
            todo = replaced

    _print_header("MORNING FILL CHECK - Alpaca LIVE (REAL MONEY)")
    if not db.exists(pending_path):
        print("  No pending extended-hours orders - nothing to do.")
        return pd.DataFrame(columns=cols)
    with open(pending_path) as f:
        pend = json.load(f)
    evening_orders = pend.get("orders", [])
    if not evening_orders:
        os.remove(pending_path)
        return pd.DataFrame(columns=cols)
    # SELLs complete before BUYs (explicit ordering, not relying on file order):
    # SELL proceeds must be in settled cash before any BUY's affordability is judged.
    # Python's sort is stable, so same-side rows keep their file order.
    evening_orders = sorted(evening_orders,
                            key=lambda o: 0 if isinstance(o, dict) and
                            str(o.get("side")).upper() == "SELL" else 1)
    client = paper_trading_client()
    # Orders only go out while the regular session is open: a DAY order sent after the
    # close (e.g. the Mac woke late) would queue for a later open. Nothing is sent and
    # the pending file is kept.
    try:
        market_open = bool(client.get_clock().is_open)
    except Exception:
        market_open = False
    if not market_open:
        msg = "market closed (or clock unreadable) - nothing sent; pending orders kept"
        waiting = [(o.get("symbol", "?"), o.get("qty")) for o in evening_orders if isinstance(o, dict)]
        log_event("Fill check", "warning", "no",
                  f"Market closed, so nothing was sent and no money moved. Still to finish: "
                  f"{_list_syms(waiting)}. Nothing to do: it tries again every 30 min while the market is open. "
                  f"List: Reports/live_pending_orders.json", details=msg)
        return pd.DataFrame([(o.get("symbol", "?"), o.get("side", "?"), o.get("qty"), o.get("order_id"),
                              "WAITING: " + msg) for o in evening_orders if isinstance(o, dict)], columns=cols)
    try:  # live holdings, so a SELL remainder is clamped to the shares actually held
        import holdings
        live_positions = holdings.held_qty(client)
    except Exception as e:
        # Fail closed: without live holdings a SELL remainder cannot be clamped to the
        # shares actually held. Abort (the pending file is kept for a retry) instead
        # of completing unclamped.
        raise RuntimeError(
            f"ABORTED: cannot read live positions for the fill check ({e}) - kept for retry")
    # Crash-safety for the morning orders themselves (a submit followed by a crash before
    # the local record): match prior attempts on the broker by deterministic client id.
    broker_by_cid = _broker_orders_by_client_id(client)
    if broker_by_cid is None:
        raise RuntimeError("ABORTED: cannot read broker orders to rule out duplicates - kept for retry")
    # Completion ids use the row's EVENING date, so a retry on any later day still finds them.
    fill_date = str(pend.get("evening_date") or _today_ct().date().isoformat()).replace("-", "")
    today = _today_ct().date().isoformat()
    stop_sold = {**earnings_stop_blocked(today), **manual_list("buy")}   # earnings-day stop sale (no buy back yet) / do-not-buy
    keep = manual_list("sell")
    at_ask = {str(o.get("symbol", "")).upper() for o in evening_orders if isinstance(o, dict) and o.get("at_ask")}
    results = []
    px = {}        # results row number -> price columns for the order log (quote, limit, fill, slippage)
    to_retry = []  # rows kept for the next fill check: FAILED completions, cash waits, BUY rests, bad quotes
    placed = []    # limit orders sent by this run (waited on, an unfilled one replaced once: _chase)
    sells_settled = False  # this run's SELLs were waited on before the first BUY affordability check
    reserved_buy_spend = 0.0  # estimated cost of BUY completions already submitted this run
    live_top = None  # sleeves.live_book() for 'rerank' BUY rows, computed once per check
    bp_base = None  # buying power read ONCE after this run's SELLs settled (Alpaca already
    #                 lowers its figure for submitted buys, so re-reading AND subtracting
    #                 reserved_buy_spend would count every earlier BUY twice)
    for o in evening_orders:
        # Defensive parse: a malformed row can never be completed. Drop it loudly
        # (FAILED, not kept for retry - a retry could never parse it either) instead
        # of crashing the whole fill check. An unknown side is dropped too: without
        # this it would fall through to the BUY branch below.
        if not isinstance(o, dict):
            results.append(("?", "?", "?", None,
                            "FAILED: malformed pending row (not an object) - dropped, needs review"))
            continue
        qty = _safe_number(o.get("qty"), default=None)  # planned qty (2 decimals, exact for exits)
        order_qty = _safe_number(o.get("order_qty"), default=qty)  # whole shares sent after hours
        is_exit = bool(o.get("exit"))
        sym = o.get("symbol")
        sym = str(sym).upper().strip() if isinstance(sym, str) and sym.strip() else ""
        side = o.get("side")
        side = str(side).upper().strip() if isinstance(side, str) and side.strip() else ""
        oid = o.get("order_id")
        if not sym or side not in ("BUY", "SELL") or qty is None or qty < 0:
            results.append((sym or "?", side or "?", o.get("qty"), oid,
                            "FAILED: malformed pending row (dropped, needs review)"))
            continue
        if o.get("completed_order_id"):
            # A previous check already completed this row - never order it twice.
            results.append((sym, side, qty, o["completed_order_id"],
                            f"ALREADY COMPLETED (morning order {o['completed_order_id']})"))
            continue
        if side == "BUY" and sym in stop_sold:
            results.append((sym, side, qty, oid, f"SKIPPED: {stop_sold[sym]} (dropped)"))
            continue
        if side == "BUY" and o.get("rerank") and not oid:
            # Monday buys: re-rank on the live prices right before buying (Chirag, Dec 21, 2026).
            if live_top is None:
                import sleeves
                try:
                    live_top = sleeves.live_book()
                    print(f"  Re-ranked on the live prices: top 10 = {', '.join(sorted(live_top))}")
                except Exception as e:
                    live_top = e
            if isinstance(live_top, Exception):
                results.append((sym, side, qty, oid, f"WAITING: live re-rank failed ({live_top}) - kept for the next check"))
                to_retry.append(o)
                continue
            if sym not in live_top:
                results.append((sym, side, qty, oid, "SKIPPED: no longer in the live top 10 (re-ranked now; dropped)"))
                continue
        if side == "SELL" and sym in keep:
            results.append((sym, side, qty, oid, f"SKIPPED: {keep[sym]} (dropped)"))
            continue
        if str(o.get("retry_on") or "") > today:
            # Carried to a later 9 AM CT check (a bad quote, or a limit left working): nothing now.
            results.append((sym, side, qty, oid, f"WAITING - tried again {o['retry_on']} at the 9 AM CT check"))
            to_retry.append(o)
            continue
        if not oid:
            # Staged by a past-7PM evening run (never submitted): the full quantity is unfilled,
            # so it goes straight to a regular-hours limit order below.
            status, filled = "staged", 0.0
        else:
            try:
                alp = client.get_order_by_id(oid)
            except Exception as e:
                _retry(o, sym, side, qty, oid, f"cannot read order: {e}")
                continue
            raw = alp.status
            status = raw.value.lower() if hasattr(raw, "value") else str(raw).lower()
            try:
                filled = _safe_number(alp.filled_qty)
            except (TypeError, ValueError):
                filled = 0.0
            if status == "filled":  # the whole-share evening order filled completely
                filled = max(filled, order_qty or 0.0)
            if filled >= qty - 1e-9:
                px[len(results)] = _price_cols(o.get("quote"), side, getattr(alp, "filled_avg_price", None), filled)
                results.append((sym, side, qty, oid, f"FILLED ({filled:g}/{qty})"))
                continue
            if status == "rejected":
                # A rejected evening order needs a human look (e.g. a buying-power or
                # corporate-action reject) - it is never auto-retried as a limit order.
                results.append((sym, side, qty, oid, f"REJECTED - not retried, needs review (filled {filled:g}/{qty})"))
                continue
        # Anything else not fully filled is completed with a regular-hours DAY limit order
        # for the unfilled remainder: still-open orders, and terminal-but-unfilled ones
        # (expired / done_for_day / canceled - the normal overnight state of a DAY
        # extended-hours order that did not fill).
        # DAY limit orders allow fractional shares: round the remainder DOWN to 2 decimals
        # (never up - we never order more than the unfilled remainder). This also covers
        # the fractional rest of an evening whole-share order (e.g. 3.58 planned, 3 filled).
        remaining = _remainder(qty, filled, None, False)
        if remaining <= 0 and not is_exit:
            results.append((sym, side, qty, oid, f"NO FILL (remainder <=0, filled {filled:g}/{qty})"))
            continue
        if side == "SELL":
            # Never sell what the portfolio does not hold: clamp the remainder to the
            # shares actually held (the evening order may have filled partially, or the
            # position may have changed overnight). 2-decimal precision in regular hours.
            have = _safe_number(live_positions.get(str(sym).upper(), 0.0))
            if have <= 0:
                results.append((sym, side, qty, oid, "SKIPPED: not in portfolio (0 shares held)"))
                continue
            remaining = _remainder(qty, filled, have, is_exit)
            if remaining <= 0:
                results.append((sym, side, qty, oid,
                                f"NO FILL (remainder <=0 held, filled {filled:g}/{qty})"))
                continue
        try:
            if oid:
                try:  # the evening order should already be expired; cancel just in case it is still open
                    client.cancel_order_by_id(oid)
                except Exception:
                    pass
                if not _wait_terminal(client, oid):
                    # Fail closed: the evening order may still fill - retry later instead
                    # of risking a duplicate limit order now.
                    _retry(o, sym, side, remaining, oid, "evening order still open after cancel")
                    continue
                try:  # re-read: it may have filled while the cancel was processed
                    chk = client.get_order_by_id(oid)
                    filled = _safe_number(chk.filled_qty)
                    raw = chk.status
                    status = raw.value.lower() if hasattr(raw, "value") else str(raw).lower()
                except Exception as e:
                    # Fail closed: without the final fill count the remainder is unknown.
                    _retry(o, sym, side, remaining, oid, f"cannot re-read order after cancel ({e})")
                    continue
                if status == "filled":
                    filled = max(filled, order_qty or 0.0)
                remaining = _remainder(qty, filled, None, False) if not is_exit else qty - filled
                if remaining <= 0:
                    results.append((sym, side, qty, oid,
                                    f"NO FILL (filled while canceling, {filled:g}/{qty})"))
                    continue
            partial = ""
            # Crash-safety: a previous attempt may have submitted the morning order already
            # (crash before recording it). Match by deterministic client order id instead
            # of submitting a duplicate.
            cid, to_order, prior = _morning_completion_plan(
                broker_by_cid, sym, side, remaining, o.get("limit_price") or 0,
                str(o.get("evening_date") or "").replace("-", "") or fill_date,
                kind="rest" + str(o["rest_of"])[:6] if o.get("rest_of") else "fill")
            if prior is not None:
                o["completed_order_id"] = str(prior.id)  # retry-safety: this row is done
                _save_pending()
                results.append((sym, side, remaining, str(prior.id),
                                f"ALREADY COMPLETED (morning order {prior.id} covers the remainder)"))
                continue
            # Same as the evening submit path: cancel a target_sells limit on this name
            # so a session / 9 AM fill-check SELL is not blocked by that open order.
            if side == "SELL":
                _cancel_target_sells_for_orders(
                    client, pd.DataFrame({"Side": ["SELL"], "Symbol": [sym]}))
            # Fresh broker check right before sending: current holding + any open order
            # for this symbol (fail closed - never risk a second working order).
            held_now, open_now = _symbol_state(client, sym)
            if held_now is None:
                _retry(o, sym, side, to_order, oid, "cannot re-check positions/open orders")
                continue
            if open_now:
                ids = ", ".join(str(getattr(x, "id", "?")) for x in open_now)
                results.append((sym, side, to_order, oid,
                                f"SKIP (open {sym} order already on Alpaca: {ids}) - kept for retry"))
                log_event("Fill check", "warning", "no",
                          f"An open {sym} order is already on Alpaca, so nothing new was sent for {sym}. "
                          f"Let it fill, or cancel it in Alpaca. Log: Reports/logs",
                          details=f"open order id(s): {ids}")
                to_retry.append(o)
                continue
            if side == "SELL":
                if held_now <= 0:
                    results.append((sym, side, to_order, oid, "SKIPPED: not in portfolio (0 shares held)"))
                    continue
                to_order = _remainder(to_order, 0.0, held_now, is_exit)
            if to_order <= 0:
                results.append((sym, side, remaining, oid,
                                "NO FILL (remainder <=0 after prior attempt)"))
                continue
            if side == "BUY" and not sells_settled:
                _chase(placed)   # this run's SELLs: wait for their fills (an unfilled one replaced once) before buying
                sells_settled = True
            q = _cap_at_ask(smart_quote(sym, side), sym, at_ask)   # the limit price; a bad quote sends nothing now
            if q["skip"]:
                _quote_skip(o, sym, side, to_order, oid, q)
                continue
            if side == "BUY":
                # Buying-power check for morning BUY completions: SELLs were processed (and waited on) first, then
                # fresh buying power is read once and must cover the BUY at its limit price + the 1% cushion (a limit
                # never fills above its limit); a BUY that does not fully fit is cut to the part that fits.
                # Fail closed: an unreadable buying-power figure keeps the row for retry.
                if bp_base is None:
                    try:
                        bp_base = _read_buying_power(client)
                    except Exception:
                        bp_base = None
                    if bp_base is not None:
                        print(f"  Buying power after the sells: ${bp_base:,.2f}")
                bp_now = bp_base
                if not (_safe_number(o.get("limit_price")) > 0):
                    # A row without its planned price is damaged: dropped loudly, never bought blind.
                    msg = (f"FAILED: no usable price for {sym} BUY {to_order:g} shares - "
                           f"affordability cannot be verified (dropped, needs review)")
                    results.append((sym, side, to_order, oid, msg))
                    log_event("Fill check", "failed", "no",
                              f"{sym} buy of {_fmt_shares(to_order)} shares had no saved price, so it was NOT "
                              f"sent (no money moved). Buy it by hand in Alpaca if you still want it. "
                              f"Log: Reports/logs", details=msg)
                    continue
                est_price = q["limit"]
                if to_order * est_price < 1.0:
                    # Alpaca's fractional minimum is $1: a smaller BUY rest would be rejected
                    # every morning, so it is dropped (not retried).
                    results.append((sym, side, to_order, oid,
                                    "NO FILL (rest worth under $1 - below Alpaca's minimum, not ordered)"))
                    continue
                if bp_now is None or not math.isfinite(bp_now) or bp_now < 0:
                    msg = (f"SKIP (morning buying power unreadable) - {sym} BUY {to_order:g} shares "
                           f"not completed")
                    results.append((sym, side, to_order, oid, msg))
                    log_event("Fill check", "warning", "no",
                              f"Couldn't read your buying power, so the {sym} buy of {_fmt_shares(to_order)} "
                              f"shares was NOT sent (no money moved). It tries again in 30 min. Log: Reports/logs",
                              details=msg)
                    to_retry.append(o)
                    continue
                unit = est_price * (1 + CASH_CUSHION)  # 1% cushion: room for one replacement at a fresh quote
                est_cost = to_order * unit
                spendable = bp_now - reserved_buy_spend  # less BUYs already submitted this run
                if est_cost > spendable:
                    # Buy the part that fits (2 decimals, rounded down); the rest is not bought.
                    fit = _floor2(max(spendable, 0.0) / unit)
                    if fit * est_price < 1.0 and int(_safe_number(o.get("cash_waits"), 0)) < MAX_FILL_TRIES - 1:
                        # No cash free yet (e.g. a sell still filling): kept for the next fill check (9 AM CT at
                        # the latest), at most MAX_FILL_TRIES checks, never past the next decision.
                        o["cash_waits"] = int(_safe_number(o.get("cash_waits"), 0)) + 1
                        results.append((sym, side, to_order, oid,
                                        f"WAITING (not enough cash now: need ~${est_cost:,.2f}, free ${spendable:,.2f}) "
                                        f"- kept for the next fill check (9 AM CT at the latest)"))
                        to_retry.append(o)
                        continue
                    if fit * est_price < 1.0:
                        msg = (f"NO FILL (not enough cash: need ~${est_cost:,.2f}, free ${spendable:,.2f} "
                               f"after ${reserved_buy_spend:,.2f} reserved) - {sym} BUY {to_order:g} shares "
                               f"not bought, not retried")
                        results.append((sym, side, to_order, oid, msg))
                        log_event("Fill check", "warning", "no",
                                  f"{sym} buy of {_fmt_shares(to_order)} shares needs ~${est_cost:,.0f}; only "
                                  f"${max(spendable, 0):,.0f} is free. NOT sent, no money moved. Buy less by hand "
                                  f"in Alpaca if you want it.", details=msg)
                        continue
                    rest = _floor2(to_order - fit)
                    partial = f"; only {fit:g} of {to_order:g} fit in free cash"
                    if rest * est_price >= 1.0:   # the rest goes to the next fill check (9 AM CT at the latest)
                        rest_row = {k: v for k, v in o.items() if k not in ("completed_order_id", "tries", "cash_waits")}
                        rest_row.update(qty=rest, order_qty=None, order_id=None, exit=False, rest_of=sym)
                        rest_row["evening_date"] = o.get("evening_date") or pend.get("evening_date")
                        partial += f" - the rest ({rest:g}) goes to the next fill check (9 AM CT at the latest)"
                    to_order, est_cost = fit, fit * unit
            req = LimitOrderRequest(symbol=sym, qty=to_order, limit_price=q["limit"], time_in_force=TimeInForce.DAY,
                                    side=OrderSide.SELL if side == "SELL" else OrderSide.BUY, client_order_id=cid)
            m = client.submit_order(req)
            o["completed_order_id"] = str(m.id)  # retry-safety: this row is done
            if partial and "the rest" in partial:
                rest_row["rest_of"] = str(m.id)
                to_retry.append(rest_row)
                pend["orders"] = pend.get("orders", []) + [rest_row]   # saved with the marks (crash-safe)
            _save_pending()
            if side == "BUY":
                reserved_buy_spend += est_cost  # later BUYs are judged on what is left
            placed.append({"row": o, "sym": sym, "side": side, "qty": to_order, "id": str(m.id), "cid": cid, "q": q,
                           "exit": side == "SELL" and is_exit, "i": len(results)})
            px[len(results)] = _price_cols(q, side)
            how = ("sent now, nothing was sent before" if status == "staged" and not filled
                   else f"{status}, filled {filled:g}/{qty} before")     # a never-sent row vs the rest of an earlier order
            results.append((sym, side, to_order, str(m.id), f"COMPLETED via limit ${q['limit']:g} ({how}){partial}"))
        except Exception as e:                      # e.g. Alpaca rejected the order, or the network dropped
            _retry(o, sym, side, remaining, oid, str(e))
    try:
        _chase(placed)   # the BUYs (and any SELLs not waited on yet): wait for fills, replace an unfilled one once
    except Exception as e:   # the orders are sent and saved (never re-sent); only the fill follow-up is missing
        print(f"WARNING: could not follow up the limit orders ({e}) - check Alpaca for open orders")
        log_event("Fill check", "warning", "yes", "The orders went out, but their fills couldn't be checked. Look in "
                  "Alpaca for any order still open. Log: Reports/logs", details=str(e))
    results = pd.DataFrame(results, columns=cols)
    prices = pd.DataFrame([px.get(i, {}) for i in results.index], columns=PRICE_COLUMNS, index=results.index)
    if log_csv and not results.empty:
        log = results.drop(columns=["Order_ID"]).join(prices)
        log["Submitted_At_CT"] = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d %H:%M:%S")
        log["Target_Source"] = f"fill-check ({pend.get('target_source')})"
        log["As_Of"] = pend.get("as_of")
        log["Equity"] = None
        _append_order_log(log, log_csv)
    if not results.empty:
        _log_cost("Fill check", results.join(prices))
    if to_retry:
        # Keep only the failed rows (atomic rewrite) so a retry is exact-once.
        pend["orders"] = to_retry
        tmp = pending_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(pend, f, indent=1)
        os.replace(tmp, pending_path)
    elif not results.empty:
        os.remove(pending_path)

    # --- readable summary, run-log rows, position reconciliation ---
    _print_section("Fill-check results")
    if not results.empty:
        print(results.drop(columns=["Order_ID"], errors="ignore").to_string(index=False))
    n_failed = int(results["Status"].str.startswith("FAILED").sum())
    n_completed = int(results["Status"].str.contains("COMPLETED|FILLED", na=False).sum())
    print(f"\n  Completed/Filled: {n_completed}  |  Failed: {n_failed}  |  Kept for retry: {len(to_retry)}")
    if n_failed:
        failed = results[results["Status"].str.startswith("FAILED")]
        again = failed["Status"].str.contains("retrying", na=False)
        if again.any():
            log_event("Fill check", "warning", "no",
                      f"Not sent yet: {_list_syms(zip(failed[again]['Symbol'], failed[again]['Shares']))}. No money "
                      f"moved for these. It tries again in 30 min (up to {MAX_FILL_TRIES} times) - don't place them "
                      f"by hand. Log: Reports/live_orders_log.csv",
                      details="; ".join(f"{r.Symbol}: {r.Status}" for r in failed[again].itertuples()))
        if (~again).any():
            log_event("Fill check", "failed", "no",
                      f"Not traded: {_list_syms(zip(failed[~again]['Symbol'], failed[~again]['Shares']))}. No money "
                      f"moved for these and they won't be retried. Place any you still want by hand in Alpaca. "
                      f"Log: Reports/live_orders_log.csv",
                      details="; ".join(f"{r.Symbol}: {r.Status}" for r in failed[~again].itertuples()))
    if not results.empty:
        def _pairs(mask):
            return [(f"{r.Side.lower()} {r.Symbol}", r.Shares) for r in results[mask].itertuples()]
        done = _pairs(results["Status"].str.contains("COMPLETED|FILLED", na=False))
        if done:
            left = ("Nothing to do." if not (n_failed or to_retry)
                    else f"{max(len(to_retry), n_failed)} not done - see the other rows.")
            log_event("Fill check", "ok", "yes",
                      f"Filled (money moved): {_list_syms(done)}. {left} "
                      f"Log: Reports/live_orders_log.csv",
                      details="; ".join(f"{r.Side} {r.Symbol} {r.Shares}: {r.Status}"
                                      for r in results.itertuples()))

    if not to_retry:
        # All completions done (or nothing needed doing): verify the portfolio
        # actually matches the strategy targets.
        _print_section("Position reconciliation (live vs strategy targets)")
        # Only the symbols this batch traded are checked: other holdings (e.g. stocks
        # bought by hand, or picks the strategy holds without topping up) are not
        # expected to sit at target weight and must not raise a false alarm.
        traded = {str(o.get("symbol", "")).upper() for o in evening_orders if isinstance(o, dict)}
        report, ok = reconcile_positions(pend.get("target_source") or "auto", symbols=traded)
        if not report.empty:
            print(report.to_string(index=False))
        if ok is None:
            log_event("Fill check", "warning", "no",
                      "The fill check finished, but targets or Alpaca couldn't be read to compare holdings. "
                      "No orders were sent by this step. Glance at Alpaca once. Log: Reports/logs")
            print("\n  !! Could not compare holdings with targets (data unavailable).")
        elif not ok:
            drift = report[report["Status"] != "OK"]
            first = drift.iloc[0]
            more = f" (+{len(drift) - 1} more)" if len(drift) > 1 else ""
            log_event("Fill check", "warning", "no",
                      f"After the trades, {first['Symbol']} is {first['Actual_Weight_%']:.1f}% of your account "
                      f"vs {first['Target_Weight_%']:.1f}% planned{more}. An order may not have filled. "
                      f"Check it in Alpaca. Log: Reports/logs",
                      details="; ".join(f"{r['Symbol']}: {r['Actual_Weight_%']:.1f}% held vs "
                                      f"{r['Target_Weight_%']:.1f}% planned ({r['Status']})"
                                      for _, r in drift.iterrows()))
            print("\n  !! A traded symbol is off target - see Reports/run_log.csv, check Alpaca.")
        else:
            print("\n  Traded symbols match strategy targets (within 1 percentage point).")
    try:  # record keeping only: never fail the fill check because a recap could not be written
        import trade_records as tr
        as_of = pend.get("as_of") or pend.get("evening_date")
        kw = {"as_of": as_of, "pending_path": pending_path}
        if log_csv:
            kw["log_path"] = log_csv
        _detail, summary = tr.write_fill_recap(**kw)
        if summary:
            print("  Fill recap: " + str(summary.get("Message") or ""))
    except Exception as e:
        print(f"  fill recap not saved (display only): {type(e).__name__}: {e}")
    _remove_targets_from_results(results, source="fill_check", positions=live_positions)
    _print_header("MORNING LIVE FILL CHECK COMPLETE")
    return results

def get_live_positions_and_equity():
    """(positions dict, equity float, cash float, buying power float) from the Alpaca LIVE account.

    Positions are {SYMBOL: shares} with fractional shares preserved here. Buying power is what
    apply_buying_power_guard() caps planned BUY spending at (margin is disabled on
    the account, so buying power equals cash in practice). Cash is returned for
    display only.
    """
    client = paper_trading_client()
    acct = client.get_account()
    positions = {}
    import holdings
    for sym, p in holdings.get_positions(client).items():
        positions[sym] = p["qty"]
    return positions, float(acct.equity), float(acct.cash), float(acct.buying_power)

EVENING_SUBMIT_CUTOFF_CT = "19:00"  # extended hours end 7:00 PM CT - later runs stage orders for the morning
EARLY_CLOSE_SUBMIT_CUTOFF_CT = "16:00"  # early-close days (1 PM ET close): extended hours end 4:00 PM CT

def reconcile_positions(target_source="auto", tolerance_pct=1.0, symbols=None):
    """Compare live Alpaca positions against the strategy's target weights.

    Called after the morning fill check: catches silent drift between what the
    strategy wants and what the broker actually holds (e.g. a rejected order,
    a partial fill that never completed, or a manual trade in the account).

    symbols: optional set of symbols to check (the fill check passes the ones it just
    traded); None checks every target and every held symbol.

    Returns (report_df, ok): report_df has one row per symbol with target vs
    actual weight; ok is True when all are within tolerance_pct percentage points,
    False when any is not, and None when targets/positions could not be read (so
    "couldn't check" is never reported as drift). Never raises.
    """
    cols = ["Symbol", "Target_Weight_%", "Actual_Weight_%", "Diff_pp", "Shares_Held", "Status"]
    ts = str(target_source)
    if ts in ("sleeve", "sleeves") or ts.endswith(("+subs", "+kept", "+sleeves")):
        # The sleeve ledger (source "sleeve", reconciled by sleeves.py itself), two halves (+sleeves), a Friday with
        # replacements (+subs) or do-not-sell stocks kept outside the scaled-down picks (+kept): the account holds
        # stocks outside Provisional_Weight on purpose, so there is nothing to reconcile against.
        return pd.DataFrame(columns=cols), True
    try:
        targets, meta = load_targets(target_source)
        positions, equity, _, _ = get_live_positions_and_equity()
    except Exception:
        return pd.DataFrame(columns=cols), None
    if meta.get("source") == "hold" or targets.empty:
        # A hold day orders nothing: there are no targets to reconcile against.
        # (Without this, every held position would false-alarm as DRIFT against a
        # 0% target.)
        return pd.DataFrame(columns=cols), True
    if equity <= 0:
        return pd.DataFrame(columns=cols), None
    syms = sorted(set(targets["Symbol"].astype(str)) | {str(s) for s in positions})
    if symbols is not None:
        syms = sorted({str(s).upper() for s in symbols if str(s).strip()})
    px = latest_prices(syms)
    try:
        px.update(dict(zip(targets["Symbol"].astype(str), pd.to_numeric(targets["Price"], errors="coerce"))))
    except Exception:
        pass
    target_w = {str(s): float(w) for s, w in zip(targets["Symbol"].astype(str), targets["Weight"])}
    for s in earnings_stop_blocked(_today_ct().date()):   # sold by the earnings-day stop: 0% is expected, not drift
        target_w.pop(s, None)
    rows = []
    for sym in syms:
        tw = target_w.get(sym, 0.0) * 100
        shares = float(positions.get(sym, 0.0) or 0.0)
        price = px.get(sym) or 0.0
        try:
            price = float(price)
        except (TypeError, ValueError):
            price = 0.0
        aw = (shares * price / equity * 100) if price > 0 else 0.0
        diff = aw - tw
        status = "OK" if abs(diff) <= tolerance_pct else ("MISSING" if tw > 0 and shares <= 0 else "DRIFT")
        rows.append({"Symbol": sym, "Target_Weight_%": round(tw, 2), "Actual_Weight_%": round(aw, 2),
                     "Diff_pp": round(diff, 2), "Shares_Held": shares, "Status": status})
    report = pd.DataFrame(rows, columns=cols)
    ok = bool((report["Status"] == "OK").all()) if not report.empty else True
    return report, ok

def _past_evening_cutoff(now=None):
    """True when it is at or past the extended-hours submission cutoff (America/Chicago)."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import backtest_engine as be

    now = now or datetime.now(ZoneInfo("America/Chicago"))
    cutoff = EARLY_CLOSE_SUBMIT_CUTOFF_CT if be.is_early_close(now.date()) else EVENING_SUBMIT_CUTOFF_CT
    return now.strftime("%H:%M") >= cutoff

def auto_trade(target="auto", min_value=1.0, log_csv=ORDER_LOG_CSV, decision=None, session=False, passive=False,
               sells_only=False, defer_buys=None, buys_only=False):
    """Full auto flow for the pipeline: pull LIVE positions + equity, plan, optionally submit.

    sells_only: stage/submit SELLs only (Friday with buy_after); the planned BUYs are returned in meta['deferred_buys']
      for run_all to send as GTC limit buys below the live price (place_ah_buys).
    buys_only: stage BUYs only, sized from the cash on hand (Monday 8:35 rebalance with the fresh list).
    defer_buys: None = follow WINNER['buy_after']; False = send buys now (Monday buy session); True = force defer.

    - Pulls current stock positions, equity, cash and buying power from the Alpaca LIVE account.
    - Plans orders with source=target (default "auto"). On the Friday rebalance every target pick
      ('add' or 'hold') is brought to Weight * equity (2-decimal shares, rounded down): underweight
      holdings are bought up, overweight ones trimmed, and a holding within 1 percentage point of
      its target is not traded. A pick the account does not own with earnings within 5 days is not
      bought (earnings rule; live: sleeves.replace_blocked_new_slots gives its weight to the next eligible stock up to rank 20).
      With WINNER['sleeves'] (live) the RS short-term line is planned by plan_sleeve_orders; a session that is no decision holds.
    - Caps total BUY spending at Alpaca's BUYING POWER less a 1% cushion via
      apply_buying_power_guard(): buys are scaled down to the part that fits instead of being
      rejected by the broker. Margin is disabled on this account, so buying power equals cash.
    - SELL rows are verified against the live portfolio before anything is sent: a symbol not
      held is SKIPPED (never submitted), and the sell quantity is clamped to the shares
      actually held. After-hours limit orders go out in WHOLE shares; the fractional rest
      is completed by the next morning's regular-hours fill check (DAY limit order, 2 decimals).
    - Submits via submit_paper_extended_sequenced() - the SELLs go
      first as DAY limit orders at the live quote (bid - 0.05%; buys ask + 0.05%) with extended_hours=True; after a
      bounded wait for the sells to fill, buying power is re-read from the broker and each BUY is
      sent for the part that fits it now; the 9 AM check buys the rest from the cash free then.
      Each successfully submitted order is recorded incrementally in
      Reports/live_pending_orders.json for the morning fill check (complete_unfilled_orders).
      Every order carries a deterministic client_order_id, so a crash between the broker submit
      and the local record cannot duplicate it on retry (the retry reconciles with the broker).
    - If it is at or past 7:00 PM CT (extended hours are over), nothing is submitted: the planned orders are staged in Reports/live_pending_orders.json with no
      broker order id, and the morning fill check (complete_unfilled_orders) sends the full
      quantities as regular-hours limit orders. Staged rows are reported as STAGED, never FAILED.
    - Idempotent retries: rows already submitted/staged earlier the same evening are recorded
      after each submit, so re-running --trade in the same window skips them instead of
      duplicating orders. Rows found on the broker from this evening but never recorded
      locally (a crash between submit and record) are likewise skipped - the morning fill
      check completes any unfilled remainder. FAILED submits are staged (no order_id) for the next fill-check; (symbol, side) is recorded so retries skip duplicates.
    - decision (a date): the decision being traded - run_all passes it, so a missed decision caught up later trades
      that decision's picks (its point-in-time ranks) and the freshness check accepts its files.
    - session=True (run_all: the day's decision during regular hours, or a missed decision caught up then):
      share counts are sized at the decision-bar price (11:00 AM CT on early-close days, 2:30 PM CT otherwise),
      not the later live quote. Limit orders still go out at the live bid/ask. Live quotes are used only as a
      fallback for a name with no decision bar, and to cap BUY share counts so a run-up cannot overshoot
      buying power (1% cushion). Nothing is sent here - every order is STAGED with send_now, and run_all
      sends them at once as regular-hours limit orders in 2-decimal shares (complete_unfilled_orders).
    - Pending rows of an earlier decision whose catch-up window closed are dropped first (drop_superseded_orders).
    - Appends a row per submitted order to Reports/live_orders_log.csv and returns
      (orders, meta, results_df).

    Raises SystemExit if keys are missing; ValueError if the
    signal CSVs are missing or empty (run main_signal_analysis.ipynb first).
    """
    import trading_pause
    trading_pause.guard("paper_trade.auto_trade")             # Chirag, Dec 17, 2026: kill switch
    from datetime import datetime
    from zoneinfo import ZoneInfo

    _print_header("EVENING TRADE - Alpaca LIVE (REAL MONEY)")
    try:
        # Fail closed on stale signals: never trade on yesterday's data after a
        # partial pipeline failure.
        as_of_date = check_signal_freshness(decision=decision)
        print(f"  Signals fresh: as of {as_of_date}" + (f" (decision {pd.Timestamp(decision):%Y-%m-%d})" if decision is not None else " (today, CT)"))
    except ValueError as e:
        log_event("Trade", "failed", "no",
                  "Today's signal files weren't ready, so no orders were sent and no money moved. "
                  "Nothing to do if the next run works. Log: Reports/logs", details=str(e))
        raise

    try:
        positions, equity, cash, buying_power = get_live_positions_and_equity()
    except Exception as e:
        log_event("Trade", "failed", "no",
                  "Couldn't read your Alpaca account, so no orders were sent and no money moved. "
                  "Check your internet or Alpaca's status page. Log: Reports/logs", details=str(e))
        raise
    print(f"  Equity ${equity:,.2f}  |  Cash ${cash:,.2f}  |  Positions: {len(positions)} symbols")

    _print_section("Planning orders")
    live = {}
    if session:
        _picks = db.read_csv(PICKS_CSV)
        _syms = set(positions) | set(_picks["Symbol"].astype(str))
        try:                                        # the live RS short-term refills (ranks up to 20) are priced live too
            import sleeves                          # (Nov 3, 2026: the old Strategy_Rank list missed WMT/CVNA -> LIN #21)
            _h = sleeves.HALVES[0]
            _syms |= set(sleeves.ranking(_h, str(_picks["As_Of"].iloc[0])).index[:max(sleeves.exit_rank(_h), FRIDAY_SUB_MAX_RANK)])
        except Exception as e:
            print(f"  live ranking for quotes unavailable ({type(e).__name__}: {e}) - using the pipeline ranking")
            try:
                _rk = latest_ranking(str(_picks["As_Of"].iloc[0]))
                _syms |= set(_rk.loc[pd.to_numeric(_rk["Rank"], errors="coerce") <= FRIDAY_SUB_MAX_RANK, "Symbol"].astype(str))
            except Exception:
                pass
        live = current_prices(_syms)
        if decision is not None and pd.Timestamp(decision).date() == _today_ct().date():
            print(f"  Regular hours: share counts sized at the decision-bar price "
                  f"(11:00 AM CT early close / 2:30 PM CT otherwise); limits at the live quote; "
                  f"buying-power cap uses the live quote ({len(live)} quotes)")
        else:
            print(f"  Catch-up in regular hours: share counts sized at the decision-bar price, "
                  f"not the later live quote; limits at the live quote; "
                  f"buying-power cap uses the live quote ({len(live)} quotes)")
    # live_prices are a fallback for names with no decision-bar close; sleeves.plan overwrites
    # with the decision-bar close whenever that bar exists, so share counts match the decision.
    orders, meta, targets = plan_orders(target, equity, positions, min_value=min_value, fractional=True,
                                        decision=decision, live_prices=live, live_rank=buys_only)
    if meta.get("kept_outside"):
        print(f"  Kept outside the picks (do-not-sell / in profit + uptrend): {kept_text(meta['kept_outside'])} - the picks share the rest")
    if meta.get("sleeves"):
        import sleeves
        print("  Live sleeve: " + sleeves.summary_text(meta["sleeves"]))
    meta.update(decision=pd.Timestamp(decision).date().isoformat() if decision is not None else None, session=session)
    n_buy = int((orders["Side"] == "BUY").sum())
    n_sell = int((orders["Side"] == "SELL").sum())
    print(f"  Plan: {n_buy} BUY, {n_sell} SELL  (source: {meta['source']}, as of {meta['as_of']})")
    # Cap BUY spending at buying power (margin is disabled on the account). SELLs go first, so
    # their proceeds count here; the sequenced submit / morning fill check re-cap BUYs at the
    # actual post-sell buying power.
    planned_sells = 0.0 if buys_only else orders.loc[orders["Side"] == "SELL", "Est_Value"].sum()
    # Cap BUY spending at the live quote (when we have one) so a run-up vs the decision-bar
    # price cannot overshoot buying power. Share counts stay at the decision size unless cut here.
    cap_src = orders.copy()
    if live:
        for i in cap_src.index[cap_src["Side"] == "BUY"]:
            sym = str(cap_src.at[i, "Symbol"]).upper()
            lp = _safe_number(live.get(sym)) or _safe_number(live.get(cap_src.at[i, "Symbol"]))
            sh = _safe_number(cap_src.at[i, "Shares"])
            if lp > 0 and sh > 0:
                cap_src.at[i, "Price"] = lp
                cap_src.at[i, "Est_Value"] = round(sh * lp, 2)
    guarded = apply_buying_power_guard(cap_src, buying_power + planned_sells, fractional=True)
    orders = orders.copy()
    orders["Side"] = guarded["Side"]
    orders["Shares"] = guarded["Shares"]
    for i in orders.index:
        side, sh, px = orders.at[i, "Side"], _safe_number(orders.at[i, "Shares"]), _safe_number(orders.at[i, "Price"])
        if side in ("BUY", "SELL") and sh > 0 and px > 0:
            orders.at[i, "Est_Value"] = round(sh * px, 2)
        elif str(side).startswith("SKIP"):
            orders.at[i, "Est_Value"] = 0.0
    skipped_bp = orders[orders["Side"] == "SKIP (no buying power)"]
    if not skipped_bp.empty:
        print(f"  Buying-power guard: {len(skipped_bp)} BUY row(s) SKIPPED - insufficient buying power")
    orders, refused = apply_order_cap(orders, equity)
    for r in refused.itertuples():
        log_event("Trade", "warning", "no", f"Order cap: BUY {r.Symbol} {_fmt_shares(r.Shares)} shares (~${r.Est_Value:,.0f}) "
                  f"was not sent - over {MAX_ORDER_PCT:.0%} of equity (${equity:,.0f}) for one order. It is not carried to "
                  "9 AM. Place it by hand only if it is right.")
    cols = ["Symbol", "Side", "Shares", "Order_ID", "Status"]
    drop_superseded_orders(pending_path=PENDING_ORDERS_JSON)
    defer = session or _past_evening_cutoff()
    want_defer = (buy_after_hm() is not None) if defer_buys is None else bool(defer_buys)
    if sells_only:
        want_defer = True
    buy_open = None
    if want_defer:
        # Friday sells now; Monday 8:35 re-runs the pipeline and buys the fresh list (not Friday's staged qtys).
        day0 = pd.Timestamp(decision).date() if decision is not None else _today_ct().date()
        buy_open = next_buy_open(day0)
        if buy_open is not None and sells_only:
            print(f"  Split rebalance: SELLs now, then BUYs as GTC limits below the live price; "
                  f"{buy_open:%a %b %d %-I:%M %p} CT re-runs the pipeline and buys with the cash left")
    # One broker client for reconciliation + submission (not needed when staging past 7 PM).
    client, date_str, broker_submitted = None, None, set()
    if not defer:
        client = paper_trading_client()
        date_str = _today_ct().date().strftime("%Y%m%d")
        # Crash-safety: rows the broker already has from this evening were submitted before
        # a crash, so their local record never got written. Skipping them is always safe:
        # the morning fill check completes any unfilled remainder.
        broker_submitted = _evening_submitted_on_broker(client, date_str)
    # Idempotent retry: skip BUY/SELL rows already submitted/staged earlier this evening.
    already = _todays_recorded_orders(PENDING_ORDERS_JSON)
    dup_rows, keep_idx = [], []
    for r in orders.itertuples():
        key = (str(r.Symbol).upper(), r.Side)
        if r.Side in ("BUY", "SELL") and key in already:
            dup_rows.append((r.Symbol, r.Side, r.Shares, None,
                             "SKIPPED: already done earlier this evening"))
        elif r.Side in ("BUY", "SELL") and (_id_symbol(r.Symbol), r.Side) in broker_submitted:
            dup_rows.append((r.Symbol, r.Side, r.Shares, None,
                             "SKIPPED: already on the broker this evening (recovered after a crash - "
                             "the morning fill check completes any remainder)"))
        else:
            keep_idx.append(r.Index)
    dup_rows += [(r.Symbol, "BUY", r.Shares, None, f"SKIPPED: over the {MAX_ORDER_PCT:.0%} of equity order cap")
                 for r in refused.itertuples()]
    orders_to_send = orders.loc[keep_idx]
    sells = orders_to_send[orders_to_send["Side"] == "SELL"]
    buys = orders_to_send[orders_to_send["Side"] == "BUY"]
    if sells_only and len(buys):
        meta["deferred_buys"] = [{"symbol": str(r.Symbol).upper(), "qty": float(r.Shares), "price": float(r.Price)}
                                 for r in buys.itertuples()]
        dup_rows += [(r.Symbol, "BUY", r.Shares, None,
                      "SKIPPED here: sent after the sells as a GTC limit below the live price")
                     for r in buys.itertuples()]
        buys = buys.iloc[0:0]
        orders_to_send = sells
    if buys_only and len(sells):
        dup_rows += [(r.Symbol, "SELL", r.Shares, None, "SKIPPED: Monday buys only (sells happen on Friday)")
                     for r in sells.itertuples()]
        sells = sells.iloc[0:0]
        orders_to_send = buys

    def _record(entry, send_meta):
        record_pending_order(entry, send_meta, PENDING_ORDERS_JSON)

    if defer:
        # Session / past-7PM: stage orders. With buy_after sells_only: SELLs send_now; BUYs not staged.
        parts = []
        if want_defer and buy_open is not None and sells_only:
            sell_meta = {**meta, "send_now": True, "session": False}
            if len(sells):
                parts.append(_stage_orders_for_morning(
                    sells, positions, lambda e: _record(e, sell_meta),
                    "STAGED for regular-hours SELLs now (then the BUYs as GTC limits)",
                    extra={"send_now": True}))
        else:
            # No buy deferral: stage everything for immediate send_now (session) or next morning (past 7 PM).
            stage_meta = {**meta, "send_now": bool(session)}
            why = (("STAGED for regular-hours limit orders now"
                    + ("" if decision is not None and pd.Timestamp(decision).date() == _today_ct().date()
                       else " (catch-up)"))
                   if session else "STAGED for morning market (past 7 PM CT - not submitted)")
            row_extra = {**({"send_now": True} if session else {}), **({"rerank": True} if buys_only else {})}
            parts.append(_stage_orders_for_morning(
                orders_to_send, positions, lambda e: _record(e, stage_meta), why, extra=row_extra or None))
        staged = concat_rows(parts) if parts else pd.DataFrame(columns=cols)
        extra = pd.DataFrame(dup_rows, columns=cols) if dup_rows else pd.DataFrame(columns=cols)
        results = staged if extra.empty else concat_rows([staged, extra])
    elif want_defer and buy_open is not None and sells_only:
        # Extended-hours decision: submit SELLs now; BUYs wait for Monday pipeline (not staged).
        def _sell_rec(entry):
            _record({**entry, "send_now": True}, {**meta, "send_now": True})
        sell_results = submit_paper_extended(sells, positions=positions, record=_sell_rec,
                                             client=client, order_date=date_str, passive=passive) if len(sells) else pd.DataFrame(columns=cols)
        results = concat_rows([sell_results] + ([pd.DataFrame(dup_rows, columns=cols)] if dup_rows else []))
    else:
        def _recorder(entry):
            record_pending_order(entry, meta, PENDING_ORDERS_JSON)  # incremental: a crash still leaves these recorded
        results = submit_paper_extended_sequenced(orders_to_send, positions=positions,
                                                  record=_recorder, client=client, order_date=date_str,
                                                  passive=passive)
        if dup_rows:
            results = concat_rows([results, pd.DataFrame(dup_rows, columns=cols)])
    if log_csv and not results.empty:
        log = results.drop(columns=["Order_ID"], errors="ignore").copy()
        log["Submitted_At_CT"] = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d %H:%M:%S")
        log["Target_Source"] = meta["source"]
        log["As_Of"] = meta["as_of"]
        log["Equity"] = round(equity, 2)
        _append_order_log(log, log_csv)
    if not results.empty and "Limit" in results.columns:
        _log_cost("Trade", results)

    # --- readable summary + run-log rows ---
    _print_section("Results")
    if not results.empty:
        print(results.drop(columns=["Order_ID"], errors="ignore").to_string(index=False))
    n_submitted = int(((results["Status"].str.contains("submitted", case=False, na=False)) |
                       (results["Status"].str.contains("STAGED", na=False))).sum())
    n_failed = int(results["Status"].str.startswith("FAILED").sum())
    n_skipped = int(results["Status"].str.startswith("SKIP").sum())
    print(f"\n  Submitted/Staged: {n_submitted}  |  Failed: {n_failed}  |  Skipped: {n_skipped}")
    if n_failed:
        failed = results[results["Status"].str.startswith("FAILED")]
        # Stage FAILED rows into the pending file (no order_id) so the next 9 AM fill-check retries them.
        for r in failed.itertuples():
            try:
                side_u = str(r.Side).upper()
                qty_f = float(r.Shares)
                is_exit = False
                if side_u == "SELL":
                    # True exit only when plan qty covers (almost) the whole holding — not every sell.
                    _, is_exit, _ = _plan_qty(str(r.Symbol), side_u, qty_f, positions)
                record_pending_order({
                    "symbol": str(r.Symbol).upper(),
                    "side": side_u,
                    "qty": qty_f,
                    "limit_price": None,
                    "order_id": None,
                    "exit": bool(is_exit),
                    "failed_submit": True,
                    "recorded_at": datetime.now(ZoneInfo("America/Chicago")).isoformat(timespec="seconds"),
                }, meta, PENDING_ORDERS_JSON)
            except Exception as e:
                print(f"  WARNING: could not stage FAILED {r.Side} {r.Symbol} for fill-check retry: {e}")
        log_event("Trade", "failed", "yes" if n_submitted else "no",
                  f"{n_failed} order(s) not sent: Alpaca returned an error for: {_list_syms(zip(failed['Symbol'], failed['Shares']))}. "
                  f"They are staged for the next 9 AM fill-check retry. "
                  f"Log: Reports/live_orders_log.csv",
                  details="; ".join(f"{r.Side} {r.Symbol} {r.Shares}: {r.Status}" for r in failed.itertuples()))
    if n_submitted:
        prices = dict(zip(orders["Symbol"].astype(str), pd.to_numeric(orders["Price"], errors="coerce")))
        log_event("Trade", "ok", *_trade_notice(results, prices))
    meta["n_failed"] = n_failed
    meta["n_failed_sells"] = int(((results["Status"].str.startswith("FAILED")) &
                                  (results["Side"].astype(str).str.upper() == "SELL")).sum()) if not results.empty else 0
    meta["ledger_saved"] = True  # True when no sleeve ledger to save
    if meta.get("sleeve_ledger") is not None:
        # Crash-safe: run_all must NOT mark last_decision if this save fails.
        import sleeves
        try:
            sleeves.save_ledger(meta["sleeve_ledger"], skipped=(meta.get("sleeves") or {}).get("skipped"))
            sleeves.plan_table(meta["sleeves"]).pipe(db.to_csv, sleeves.PLAN_CSV, index=False)
            try:
                day = meta["sleeve_ledger"].get("day")
                # do not pass the in-process inputs cache: held must come from the ledger just saved
                sleeves.write_strategy_picks(day, led=meta["sleeve_ledger"])
                sleeves.write_midweek_summary(day, led=meta["sleeve_ledger"])
            except Exception as e:
                print(f"  strategy records not synced from sleeve (display only): {type(e).__name__}: {e}")
            print(f"  Sleeve ledger saved: {os.path.relpath(sleeves.LEDGER_JSON, PROJECT_ROOT)}")
            meta["ledger_saved"] = True
        except Exception as e:
            meta["ledger_saved"] = False
            log_event("Trade", "failed", "yes" if n_submitted else "no",
                      "Couldn't save the live ledger (Reports/sleeve_ledger.json). Decision will NOT be marked done "
                      "so the next run can retry. Check the file.", details=str(e))
        try:   # the ranks this decision used, for the Strategy tab (display only; the orders are already sent)
            import decision_ranks
            if not buys_only:   # Monday buys rank on live prices, not a saved decision bar
                decision_ranks.save(meta["sleeve_ledger"].get("day"))
        except Exception as e:
            print(f"  Decision ranks not saved (display only): {type(e).__name__}: {e}")
    _print_header("EVENING LIVE TRADE COMPLETE")
    return orders, meta, results

def earnings_rule_note():
    """One line on the earnings rule for the printout ('' when it is off or the engine is not importable)."""
    try:
        from backtest_engine import WINNER
    except Exception:
        return ""
    n = WINNER.get("earnings_block_days")
    return (f"Earnings rule: stocks with earnings within {n} days are not bought or topped up "
            "(see Reports/strategy_changes.csv)." if n else "")

def main(argv=None):
    """Command line: print the order list (dry run) or submit to the Alpaca LIVE account (REAL MONEY)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--account-size", type=float, help="dollars to allocate (dry run default: 100000)")
    p.add_argument("--target", choices=["auto", "current", "provisional", "hold"], default="auto",
                   help="'hold' keeps every position unchanged (nothing is submitted)")
    p.add_argument("--fractional", action="store_true", help="fractional share quantities (dry run preview only)")
    p.add_argument("--min-value", type=float, default=1.0, help="skip trades smaller than this many dollars")
    p.add_argument("--out", help="also write the order list to this CSV")
    p.add_argument("--submit", action="store_true", help="send the orders to the Alpaca LIVE account (REAL MONEY)")
    p.add_argument("--force-hold", action="store_true",
                   help="allow --submit even when run_state hold_until is set (default: refuse)")
    p.add_argument("--fill-check", action="store_true",
                   help="morning fill check: complete unfilled extended-hours orders from the last auto_trade (LIVE)")
    p.add_argument("--live", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--from-account", action="store_true",
                   help="dry run with the LIVE account's positions, equity and cash (read only - nothing is sent)")
    p.add_argument("--passive", action="store_true",
                   help="SELL limit = SIP ASK, BUY limit = SIP BID (no 0.05%% chase; may not fill). "
                        "With --submit-extended, sizes buys from cash on hand only (no wait for sells).")
    p.add_argument("--submit-extended", action="store_true",
                   help="submit as DAY + extended_hours limit orders (evening path; REAL MONEY). "
                        "Use instead of --submit after the close.")
    a = p.parse_args(argv)
    if a.from_account and (a.submit or a.submit_extended):
        sys.exit("Refusing: --from-account is a read-only dry run (no --submit / --submit-extended).")
    if a.submit and a.submit_extended:
        sys.exit("Refusing: use either --submit (regular DAY market) or --submit-extended (AH limits), not both.")
    if (a.submit or getattr(a, 'submit_extended', False)) and not a.force_hold:
        try:
            import run_all as ra
            hold = str((ra.load_state() or {}).get("hold_until") or "")
            if hold:
                import backtest_engine as be
                # hold_until is the decision day trading is postponed until; once that
                # calendar day is in the past, the hold has expired (do not refuse forever).
                hold_day = pd.Timestamp(hold).date()
                today = _today_ct().date()
                if today <= hold_day:
                    sys.exit(
                        f"Refusing --submit: live trading is on hold until {hold} "
                        f"{be.slot_text(hold)} (run_state hold_until). "
                        f"Pass --force-hold only if Chirag explicitly overrides the hold."
                    )
        except SystemExit:
            raise
        except Exception as e:
            print(f"WARNING: could not read hold_until ({e}); continuing with --submit")

    if a.submit and a.fractional:
        sys.exit("Refusing: submit mode uses whole shares only.")
    if a.fill_check:
        if not a.live:
            sys.exit("Refusing: --fill-check needs --live as well (LIVE trading only).")
        if a.submit or a.fractional or a.account_size or a.out or a.target != "auto":
            sys.exit("Refusing: --fill-check takes no other order options.")
        results = complete_unfilled_orders()
        if results.empty:
            print("No pending extended-hours orders - nothing to do.")
        else:
            print(results.drop(columns=["Order_ID"]).to_string(index=False))
        return results

    positions = {}                                   # holdings come only from the live account (--from-account / --submit)
    account_size, buying_power = a.account_size, None
    live_submit = bool(a.submit or a.submit_extended)
    if a.from_account:                               # read-only GETs (account + positions); nothing is sent
        positions, equity, _cash, buying_power = get_live_positions_and_equity()
        account_size = account_size or equity
    if live_submit:
        client = paper_trading_client()
        import holdings
        positions = holdings.held_qty(client)
        acct = client.get_account()
        buying_power = float(acct.buying_power)
        if account_size is None:
            account_size = float(acct.equity)
    account_size = account_size or 100_000.0

    orders, meta, targets = plan_orders(a.target, account_size, positions, min_value=a.min_value, fractional=a.fractional)
    if a.submit and not a.submit_extended:   # regular --submit: buys fit in BP + sell proceeds
        sells_value = orders.loc[orders["Side"] == "SELL", "Est_Value"].sum()
        orders = apply_buying_power_guard(orders, buying_power + sells_value)
    # --submit-extended: BP sizing happens inside submit_paper_extended_sequenced
    # (passive → cash on hand only; leftover buys STAGED for Mon 9 AM fill check).
    inv = meta["invested"]
    print(f"Strategy: {meta['strategy']} | targets = {meta['source']} weights | as of {meta['as_of']} "
          f"(last weekly rebalance {meta['last_rebalance']}, last decision {meta['last_decision']}) | "
          f"invested {f'{inv:.0%}' if inv is not None else 'unchanged (hold)'})")
    if meta.get("kept_outside"):
        print(f"KEPT OUTSIDE THE PICKS (do-not-sell / in profit + uptrend): {kept_text(meta['kept_outside'])} - the picks share the rest")
    if a.passive:
        print("Pricing: PASSIVE (SELL @ SIP ASK, BUY @ SIP BID) — no chase")
    print(earnings_rule_note())
    print(f"Account size ${account_size:,.2f}; prices = latest close (actual fills will differ)\n")
    print(orders.to_string(index=False))
    buys, sells = orders.loc[orders.Side == "BUY", "Est_Value"].sum(), orders.loc[orders.Side == "SELL", "Est_Value"].sum()
    held_after = invested_after(orders)
    print(f"\nBuys ${buys:,.2f} · Sells ${sells:,.2f} · invested after ≈ ${held_after:,.2f} · cash after ≈ ${account_size - held_after:,.2f}")
    if a.out:
        orders.pipe(db.to_csv, a.out, index=False)
    if not live_submit:
        print("\nDRY RUN - nothing was sent. Use --submit or --submit-extended to send to Alpaca LIVE (REAL MONEY).")
        return orders
    print("\nSubmitting to Alpaca LIVE (REAL MONEY) ...")
    if a.submit_extended:
        from datetime import datetime
        from zoneinfo import ZoneInfo
        date_str = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y%m%d")
        def _recorder(entry):
            record_pending_order(entry, meta, PENDING_ORDERS_JSON)
        # AH whole-shares only: skip sub-1 share dust (e.g. 0.08 RVTY) — do not stage for morning.
        dust = orders[(orders["Side"] == "SELL") & (orders["Shares"].astype(float) < 1)]
        if len(dust):
            print("Skipping AH dust SELLs (<1 share, not staged): "
                  + ", ".join(f"{r.Symbol} {r.Shares:g}" for r in dust.itertuples()))
            orders = orders.drop(dust.index)
        results = submit_paper_extended_sequenced(
            orders, positions=positions, record=_recorder, client=client,
            order_date=date_str, passive=bool(a.passive))
        print(results.to_string(index=False))
        # Update last_trade_at so dashboards know money was attempted today.
        try:
            import run_all as ra
            from datetime import datetime as _dt
            ra.update_state(last_trade_at=_dt.now(ZoneInfo("America/Chicago")).isoformat(timespec="seconds"))
        except Exception as e:
            print(f"WARNING: could not stamp last_trade_at ({e})")
        return results
    print(submit_paper(orders, positions=positions).to_string(index=False))
    return orders


if __name__ == "__main__":
    main()

"""Data loading and display-only live prices.

Files: every cache key includes the file's modification time, so data a scheduled job writes shows up on the next
read (no page reload). Live: Alpaca snapshots / bars (SIP, IEX on any SIP error) through dashboard.alpaca_data;
yfinance only for what Alpaca does not carry. Nothing here feeds signals, picks, backtests, or orders."""
import os
from datetime import datetime

import pandas as pd
import db  # noqa: E402  tables live in SQLite (db.py), not CSV files
import streamlit as st

from dashboard.alpaca_data import refresh_every, refresh_slot  # noqa: F401  (re-exported)
from dashboard.settings import (APP_FILES, BENCH_CSV, COMPANY_XLSX, CT, EARNINGS_CSV, FRESHNESS,
    NEWS_CSV, REPORTS, SIGNAL_CSV)

try:
    import yfinance as _yf
    _YF_OK = True
except ImportError:  # graceful degradation: dashboard works without yfinance quotes
    _yf, _YF_OK = None, False

NY = "America/New_York"
OHLCV = ["Open", "High", "Low", "Close", "Volume"]

# ---- files (mtime-keyed caches) ----

def mtime(path):
    return db.mtime(path) if db.exists(path) else 0.0

@st.cache_data(ttl=3600, show_spinner=False)
def _read(path, mtime, dates=None, excel_sheet=None):
    if excel_sheet:
        return pd.read_excel(path, sheet_name=excel_sheet, engine="openpyxl")
    return db.read_csv(path, parse_dates=list(dates) if dates else None)

def read_report_csv(path, dates=None):
    """Cached CSV read (re-read when the file changes); None when the file is missing. Treat the result as read-only."""
    return _read(path, mtime(path), dates) if db.exists(path) else None

@st.cache_data(ttl=3600)
def load_signals(mtime: float):
    """Reports/signal_analysis.csv: one row per symbol and day (prices, indicators, strategy columns)."""
    return db.read_csv(SIGNAL_CSV, parse_dates=['Date'])

def signals():
    """The current signals frame (cached per file version)."""
    return load_signals(mtime(SIGNAL_CSV))

@st.cache_data(ttl=3600)
def latest_rows(_df, mtime: float):
    """Most recent row per symbol (the leading underscore stops Streamlit hashing the whole frame)."""
    return _df.sort_values('Date', ascending=False).drop_duplicates(subset='Symbol', keep='first')

def load_benchmarks():
    b = read_report_csv(BENCH_CSV, dates=("Date",))
    return None if b is None else b.set_index("Date")

def data_freshness(latest_bar):
    """One row per Reports file: last update (CT), age and a stale flag."""
    now = datetime.now(tz=CT)
    rows = []
    for name, (what, max_days) in FRESHNESS.items():
        path = os.path.join(REPORTS, name)
        if not db.exists(path):
            status = "⚠️ missing" if name in APP_FILES else "— not present (local pipeline file)"
            rows.append({"File": name, "Contents": what, "Last update (CT)": "—", "Latest data": "—", "Age": "—", "Status": status})
            continue
        ts = datetime.fromtimestamp(db.mtime(path), tz=CT)
        age_d = (now - ts).total_seconds() / 86400
        latest = "—"
        if name == "signal_analysis.csv":  # judge by the newest price bar, not the file time (a git checkout resets mtimes)
            bar = pd.Timestamp(latest_bar)
            latest = f"{bar:%Y-%m-%d}"
            age_d = max(age_d, (pd.Timestamp(now.date()) - bar.normalize()).days - 1)
        rows.append({"File": name, "Contents": what, "Last update (CT)": ts.strftime("%Y-%m-%d %I:%M %p"), "Latest data": latest,
                     "Age": f"{age_d * 24:.0f} h" if age_d < 2 else f"{age_d:.0f} d",
                     "Status": "✅ fresh" if age_d <= max_days else f"⚠️ stale (> {max_days} d)"})
    return pd.DataFrame(rows)

def load_earnings():
    ed = read_report_csv(EARNINGS_CSV)
    if ed is None:
        return pd.DataFrame(columns=["Symbol", "Earnings Date", "Time"])
    ed = ed.assign(Symbol=ed['Symbol'].astype(str).str.strip().str.upper(),
                   **{'Earnings Date': pd.to_datetime(ed['Earnings Date'], errors='coerce')})
    return ed.dropna(subset=['Earnings Date'])

def last_next_earnings(symbols):
    """Per symbol: most recent past and nearest upcoming earnings date (YYYY-MM-DD or '')."""
    ed = load_earnings()
    today = pd.Timestamp.now().normalize()
    day = lambda d: d.strftime('%Y-%m-%d') if pd.notna(d) else ''
    rows = []
    for sym in symbols:
        dates = ed.loc[ed['Symbol'] == sym, 'Earnings Date']
        rows.append({'Symbol': sym, 'Last ED': day(dates[dates <= today].max()), 'Next ED': day(dates[dates >= today].min())})
    return pd.DataFrame(rows, columns=['Symbol', 'Last ED', 'Next ED'])

def load_company():
    """Latest-quarter fundamentals workbook; empty frame when missing."""
    if not db.exists(COMPANY_XLSX):
        return pd.DataFrame(columns=["Symbol"])
    return _read(COMPANY_XLSX, mtime(COMPANY_XLSX), excel_sheet="2_Latest_Quarter_Complete")

def company_metrics(ticker, company_df):
    """Fair value and key ratios for one ticker ({} if none on file)."""
    row = company_df[company_df['Symbol'].astype(str).str.strip().str.upper() == ticker]
    if row.empty:
        return {}
    r = row.iloc[0]
    cols = [('FairValue_Composite', 'fair_value'), ('PE_Ratio', 'pe_ratio'), ('PB_Ratio', 'pb_ratio'),
            ('RevenueGrowth_YoY', 'revenue_growth_yoy'), ('TTM_ROE', 'roe'), ('TTM_NetProfitMargin', 'net_margin'),
            ('Debt_to_Equity', 'debt_to_equity')]
    return {key: float(r[col]) for col, key in cols if pd.notna(r[col])}

def load_news():
    news = read_report_csv(NEWS_CSV)
    return news if news is not None else pd.DataFrame(columns=["symbol", "date", "headline", "summary", "source", "sentiment_label"])

@st.cache_data(ttl=3600, show_spinner=False)
def _bars(mtime_key: float):
    """Daily OHLCV of every stock from SQLite bars_daily (single source of truth)."""
    b = db.load_bars()
    if not len(b):
        return pd.DataFrame(columns=["Symbol", "Date"] + OHLCV)
    b["Date"] = pd.to_datetime(b["Date"])
    return b

def ohlcv(symbol):
    """Daily OHLCV from bars_daily (Alpaca Adjustment.ALL: splits and dividends). Used by tests and as a
    fallback; the stock chart calls ohlcv_raw so fill markers line up with traded prices."""
    b = _bars(db.bars_mtime())
    return b[b["Symbol"] == symbol].set_index("Date").sort_index()[OHLCV]


def ohlcv_raw(symbol):
    """Display only (stock chart): unadjusted daily OHLCV (Alpaca Adjustment.RAW) so live fills sit on the
    price line. bars_daily / live ranking stay on Adjustment.ALL and are not written. Falls back to
    ohlcv() if live data is off or the fetch fails. Cached one hour, keyed on the CT calendar day."""
    day = datetime.now(tz=CT).strftime("%Y-%m-%d")
    return _ohlcv_raw(symbol, day, db.bars_mtime())


@st.cache_data(ttl=3600, max_entries=64, show_spinner=False)
def _ohlcv_raw(symbol, _day, _mtime):
    fallback = ohlcv(symbol)
    if _live_off() or not symbol:
        return fallback
    try:
        from alpaca.data.enums import Adjustment
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame
        from dashboard.alpaca_data import client, sip_then_iex
        start = (pd.Timestamp.now(tz=NY).normalize() - pd.Timedelta(days=3700)).to_pydatetime()
        data, _ = sip_then_iex(lambda f: client().get_stock_bars(StockBarsRequest(
            symbol_or_symbols=symbol, timeframe=TimeFrame.Day, start=start,
            adjustment=Adjustment.RAW, feed=f)))
        df = getattr(data, "df", None)
        if df is None or not len(df):
            return fallback
        out = df.reset_index()
        tcol = "timestamp" if "timestamp" in out.columns else "Date"
        ts = pd.to_datetime(out[tcol], utc=True)
        out.index = ts.dt.tz_convert(NY).dt.tz_localize(None).dt.normalize().rename(None)
        rename = {c: c.capitalize() for c in ("open", "high", "low", "close", "volume") if c in out.columns}
        out = out.rename(columns=rename)
        if not set(OHLCV) <= set(out.columns):
            return fallback
        out = out[OHLCV].astype(float)
        return out[~out.index.duplicated(keep="last")].sort_index()
    except Exception:
        return fallback


# ---- live (Alpaca) ----

def _live_off():
    return os.getenv("STOCK_ANALYSIS_LIVE_HOLDINGS", "on") == "off"          # tests: never call Alpaca

def _snapshots(symbols):
    """{symbol: Alpaca snapshot} in one request (SIP -> IEX); {} when live data is off or neither feed answers."""
    if _live_off():
        return {}
    from alpaca.data.requests import StockSnapshotRequest
    from dashboard.alpaca_data import client, sip_then_iex
    try:
        snaps, _ = sip_then_iex(lambda f: client().get_stock_snapshot(StockSnapshotRequest(symbol_or_symbols=list(symbols), feed=f)))
        return snaps or {}
    except Exception:
        return {}

@st.cache_data(ttl=600, max_entries=200, show_spinner=False)
def _alpaca_last_trade(ticker: str, slot: int):
    """(price, trade time UTC) of the latest trade; None if Alpaca does not answer."""
    t = getattr(_snapshots((ticker,)).get(ticker), "latest_trade", None)
    if t is None:
        return None
    ts = pd.Timestamp(t.timestamp)
    return float(t.price), ts.tz_convert("UTC") if ts.tzinfo else ts.tz_localize("UTC")

def _rth_quote(snap):
    """Regular-hours only (Chirag Oct 29): ignore after-hours / pre-market prints.
    Returns (price, day_pct, session_date) or None.
      • Regular session open: latest trade only if its timestamp is in 9:30–16:00 NY today; else daily_bar.close.
        Day % = that price vs previous_daily_bar.close.
      • After the close (daily_bar is today's session): price = daily_bar.close, day % vs previous_daily_bar.close.
      • Before the open (daily_bar is a prior session): price = daily_bar.close, day % = that close vs previous_daily_bar.close
        (yesterday vs the day before)."""
    if snap is None:
        return None
    from dashboard.alpaca_data import market_open
    db, pb, lt = snap.daily_bar, snap.previous_daily_bar, snap.latest_trade
    if db is None or pb is None:
        return None
    try:
        daily_c = float(db.close)
        prev_c = float(pb.close)
        daily_day = pd.Timestamp(db.timestamp).tz_convert(NY).normalize()
        today = pd.Timestamp.now(tz=NY).normalize()
        if market_open():
            px = daily_c
            if lt is not None:
                ts = pd.Timestamp(lt.timestamp).tz_convert(NY)
                hm = ts.hour * 60 + ts.minute
                if ts.normalize() == today and 570 <= hm < 960:   # 9:30–16:00 NY regular session
                    px = float(lt.price)
            day_pct = (px / prev_c - 1) * 100 if prev_c else float("nan")
            return px, day_pct, daily_day.tz_localize(None)
        # Outside regular hours: never use latest_trade (it is AH / pre-market).
        # daily_bar.close is today's RTH close after the bell, or the last completed session before the open.
        day_pct = (daily_c / prev_c - 1) * 100 if prev_c else float("nan")
        return daily_c, day_pct, daily_day.tz_localize(None)
    except Exception:
        return None


@st.cache_data(ttl=60, max_entries=64, show_spinner=False)
def today_bar(ticker: str, slot: int):
    """Today's regular-hours daily bar from the Alpaca snapshot: (NY date, open, high, low, close, volume).
    Close = latest RTH trade while the session is open, else daily_bar.close (never an after-hours print).
    None before today's first RTH trade or when Alpaca does not answer. New every `slot` (5 s)."""
    try:
        from dashboard.alpaca_data import market_open
        snap = _snapshots((ticker,))[ticker]
        d = snap.daily_bar
        day = pd.Timestamp(d.timestamp).tz_convert(NY).tz_localize(None).normalize()
        today = pd.Timestamp.now(tz=NY).normalize().tz_localize(None)
        if day < today:                       # before the open: no today bar yet
            return None
        px = float(d.close)
        if market_open() and snap.latest_trade is not None:
            ts = pd.Timestamp(snap.latest_trade.timestamp).tz_convert(NY)
            hm = ts.hour * 60 + ts.minute
            if ts.normalize().tz_localize(None) == today and 570 <= hm < 960:
                px = float(snap.latest_trade.price)
        return day, float(d.open), max(float(d.high), px), min(float(d.low), px), px, float(d.volume)
    except Exception:
        return None

@st.cache_data(ttl=20, show_spinner=False)     # < the 30 s fragment timers, so every tick gets new prices
def index_quotes(symbols: tuple):
    """Display only: {symbol: (regular-hours price, day change %)}. Never uses after-hours or pre-market prints.
    Day % = RTH price vs previous session close while the market is open; after the close / before the open =
    last completed session close vs the close before it. {} when neither feed answers."""
    out = {}
    for s, x in _snapshots(symbols).items():
        q = _rth_quote(x)
        if q is not None:
            out[s] = (q[0], q[1])
    return out

def live_quote(ticker: str):
    """Display-only regular-hours price -> (price, time) or None. Uses RTH last trade while the session is open,
    else the last completed session close (never AH / pre-market). yfinance only when Alpaca does not answer."""
    if not ticker:
        return None
    from dashboard.alpaca_data import market_open
    snap = _snapshots((ticker,)).get(ticker)
    q = _rth_quote(snap) if snap is not None else None
    if q is not None:
        # time = latest RTH trade time when open, else daily_bar timestamp
        ts = None
        if market_open() and snap.latest_trade is not None:
            tlt = pd.Timestamp(snap.latest_trade.timestamp)
            ts = tlt.tz_convert("UTC") if tlt.tzinfo else tlt.tz_localize("UTC")
        elif snap.daily_bar is not None:
            tdb = pd.Timestamp(snap.daily_bar.timestamp)
            ts = tdb.tz_convert("UTC") if tdb.tzinfo else tdb.tz_localize("UTC")
        return q[0], ts or pd.Timestamp.now(tz="UTC")
    return _yf_live_quote(ticker)

def _yf_last(df):
    """Close column(s) of a yfinance download, one column per ticker."""
    c = df["Close"]
    return c if isinstance(c, pd.DataFrame) else c.to_frame()

@st.cache_data(ttl=120, show_spinner=False)
def _yf_live_quote(ticker: str):
    """Latest yfinance 1-minute close -> (price, bar time) or None. Used for non-Alpaca symbols (CL=F, BTC-USD):
    24-hour prints are intentional for those. Stocks/ETFs use _rth_quote via live_quote instead."""
    if not _YF_OK:
        return None
    try:
        c = _yf_last(_yf.download(ticker, period="1d", interval="1m", prepost=True, progress=False, auto_adjust=False))
        c = c.iloc[:, 0].dropna()
        return (float(c.iloc[-1]), pd.Timestamp(c.index[-1])) if len(c) else None
    except Exception:
        return None

@st.cache_data(ttl=120, show_spinner=False)
def etf_prices(symbols: tuple, start: str):
    """Display only (the Trading Account comparison): (daily closes by date from `start`, adjusted for dividends,
    one column per ETF; {ETF: latest price, pre/after hours included}). yfinance, two requests per call (cached 2 min);
    Reports/benchmark_prices.csv fills in QQQ / SPY closes and the latest daily close stands in for a missing quote."""
    closes, now = pd.DataFrame(), {}
    if _YF_OK:
        try:
            df = _yf.download(list(symbols), start=str(pd.Timestamp(start) - pd.Timedelta(days=7))[:10], interval="1d",
                              progress=False, auto_adjust=True)
            closes = _yf_last(df).dropna(how="all")
            closes.index = pd.to_datetime(closes.index).tz_localize(None).normalize()
        except Exception:
            closes = pd.DataFrame()
        try:
            # Regular-hours only: last daily close stands in outside the session (no 1m pre/post prints).
            from dashboard.alpaca_data import market_open
            if market_open():
                q = _yf_last(_yf.download(list(symbols), period="1d", interval="1m", prepost=False, progress=False, auto_adjust=False))
                now = {s: float(q[s].dropna().iloc[-1]) for s in q.columns if s in symbols and len(q[s].dropna())}
            else:
                now = {}
        except Exception:
            now = {}
    bench = load_benchmarks()
    for s in symbols:
        if (s not in closes or closes[s].dropna().empty) and bench is not None and s in bench:
            closes[s] = bench[s]
        if s not in now and s in closes and len(closes[s].dropna()):
            now[s] = float(closes[s].dropna().iloc[-1])
    return closes, now

def alpaca_bars(symbols, minutes, start):
    """Display only: {symbol: OHLCV DataFrame indexed by New York time without zone} from Alpaca bars since `start`
    (minutes per bar; None = daily), one request for all symbols; {} when neither feed answers."""
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    from dashboard.alpaca_data import client, sip_then_iex
    frame = TimeFrame.Day if minutes is None else TimeFrame(minutes, TimeFrameUnit.Minute)
    try:
        data, _ = sip_then_iex(lambda f: client().get_stock_bars(StockBarsRequest(
            symbol_or_symbols=list(symbols), timeframe=frame, start=pd.Timestamp(start).to_pydatetime(), feed=f)).data)
    except Exception:
        data = None
    out = {}
    for sym, rows in (data or {}).items():
        df = pd.DataFrame([(r.timestamp, r.open, r.high, r.low, r.close, r.volume) for r in rows], columns=["t"] + OHLCV)
        if len(df):
            df.index = pd.to_datetime(df.pop("t"), utc=True).dt.tz_convert(NY).dt.tz_localize(None).rename(None)
            out[sym] = df.astype(float)
    return out

def last_sessions(df, n):
    """Regular-hours (9:30-16:00 New York) bars of the last n sessions that have any."""
    hm = df.index.hour * 60 + df.index.minute
    df = df[(hm >= 570) & (hm < 960)]
    days = sorted(set(df.index.normalize()))[-n:]
    return df[df.index.normalize().isin(days)]

def _days_back(n):
    return pd.Timestamp.now(tz=NY).normalize() - pd.Timedelta(days=n)

@st.cache_data(ttl=600, show_spinner=False)
def prior_week_close(symbols: tuple, week: str):
    """Display only: {symbol: last daily close before the week starting `week` (Monday, New York)} from one Alpaca
    daily-bar request, cached 10 min per week; the base of a live week-so-far return."""
    out, monday = {}, pd.Timestamp(week)
    for s, df in alpaca_bars(symbols, None, monday - pd.Timedelta(days=14)).items():
        c = df.loc[df.index.normalize() < monday, "Close"]
        if len(c):
            out[s] = float(c.iloc[-1])
    return out

@st.cache_data(ttl=60, show_spinner=False)
def intraday(symbols: tuple):
    """Display only (card / tile popups): {symbol: (epoch times, closes, previous close)} of the latest session's
    5-minute bars (today's, or the last session's while the market is closed). Cached 60 s; unreadable series left out."""
    if _live_off():
        return {}
    out = {}
    try:
        from concurrent.futures import ThreadPoolExecutor
        from dashboard.alpaca_data import market_open
        quotes = index_quotes(symbols)
        start = _days_back(0) if market_open() else _days_back(5)   # in the session: today's bars only (one page per chunk)
        chunks = [symbols[k:k + 25] for k in range(0, len(symbols), 25)]
        with ThreadPoolExecutor(4) as ex:                            # 25 symbols per request, 4 at a time
            bars = {s: df for part in ex.map(lambda c: alpaca_bars(c, 5, start), chunks) for s, df in part.items()}
        for s, df in bars.items():
            df = last_sessions(df, 1)
            last, chg = quotes.get(s, (None, float("nan")))
            if len(df) and chg == chg:
                out[s] = ([t.timestamp() for t in df.index.tz_localize(NY)], df["Close"].tolist(), last / (1 + chg / 100))
    except Exception:
        pass
    return out

@st.cache_data(ttl=60, show_spinner=False)
def yf_intraday(symbols: tuple):
    """Display only (header cards Alpaca does not carry: CL=F crude, BTC-USD bitcoin): 24-hour pricing from yfinance
    (Chirag Oct 29 exception — stocks/ETFs are regular-hours only via index_quotes; these keep around-the-clock
    live price and day %). {symbol: ((price, day %), (epoch times, closes, previous close))}. Cached 60 s."""
    if _live_off() or not _YF_OK:
        return {}
    out = {}
    for s in symbols:
        try:
            bars = _yf.Ticker(s).history(period="5d", interval="5m")["Close"].dropna()
            daily = _yf.Ticker(s).history(period="7d", interval="1d")["Close"].dropna()
            if bars.empty or len(daily) < 2:
                continue
            today = bars[bars.index.date == bars.index[-1].date()]
            prev = float(daily[daily.index.date < bars.index[-1].date()].iloc[-1])
            px = float(today.iloc[-1])
            out[s] = ((px, (px / prev - 1) * 100), ([t.timestamp() for t in today.index], today.tolist(), prev))
        except Exception:
            continue
    return out

INTRADAY_VIEWS = {"1D": (5, 1), "5D": (15, 5)}      # range button -> (minutes per candle, sessions shown)

@st.cache_data(ttl=60, show_spinner=False)
def intraday_ohlcv(symbol, view):
    """Display only (stock chart 1D / 5D): OHLCV candles of the last session (5-minute) or the last 5 sessions
    (15-minute), regular hours, index = New York time without zone. Cached 60 s; empty when it cannot be read."""
    if _live_off() or view not in INTRADAY_VIEWS:
        return pd.DataFrame(columns=OHLCV)
    minutes, sessions = INTRADAY_VIEWS[view]
    try:
        df = alpaca_bars((symbol,), minutes, _days_back(4 + sessions * 2))
        return last_sessions(df[symbol], sessions) if symbol in df else pd.DataFrame(columns=OHLCV)
    except Exception:
        return pd.DataFrame(columns=OHLCV)

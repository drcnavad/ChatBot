"""Loaders: daily bars, fundamentals and earnings dates from the project's SQLite DB (db.py). Read-only."""
import sys

import numpy as np
import pandas as pd

from rank_agent import config as C

if str(C.ROOT) not in sys.path:
    sys.path.insert(0, str(C.ROOT))
import db  # noqa: E402
import sector_mapping as sm  # noqa: E402


def universe():
    """Tradable stocks (symbols.json via sector_mapping), no benchmarks."""
    return list(sm.tradable_symbols)


def reference_symbols():
    return sorted(set(sm.sector_etfs) | set(sm.BENCHMARK_SYMBOLS))


def load_wide(start=C.BARS_START, end=None, symbols=None):
    """{'Open','High','Low','Close','Volume'} -> Date x Symbol frames for the universe + sector ETFs + SPY/QQQ."""
    syms = list(dict.fromkeys((symbols or universe()) + reference_symbols()))
    bars = db.load_bars(symbols=syms, start=start, end=end)
    return bars_to_wide(bars)


def bars_to_wide(bars):
    out = {}
    for col in ("Open", "High", "Low", "Close", "Volume"):
        w = bars.pivot_table(index="Date", columns="Symbol", values=col, aggfunc="last").sort_index()
        out[col] = w.astype(float)
    cols = out["Close"].columns
    return {k: v.reindex(columns=cols) for k, v in out.items()}


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def load_fundamentals():
    """balance_sheet quarters -> Symbol, Available (quarter end + FUND_LAG_DAYS), TTM revenue/net income, growth,
    margins, debt/equity, shares (millions). Empty frame when the table is missing."""
    try:
        b = db.load_table("balance_sheet")
    except Exception:
        return pd.DataFrame()
    if b is None or b.empty:
        return pd.DataFrame()
    b = b.copy()
    b["FiscalDateEnding"] = pd.to_datetime(b["FiscalDateEnding"], errors="coerce")
    for c in ("TotalRevenue", "NetIncome", "TotalShareholderEquity", "CommonStockSharesOutstanding", "Debt_to_Equity"):
        b[c] = _num(b[c]) if c in b else np.nan
    b = b.dropna(subset=["FiscalDateEnding"]).sort_values(["Symbol", "FiscalDateEnding"])
    b = b.drop_duplicates(["Symbol", "FiscalDateEnding"], keep="last")
    g = b.groupby("Symbol", group_keys=False)
    b["rev_ttm"] = g["TotalRevenue"].transform(lambda s: s.rolling(4, min_periods=4).sum())
    b["ni_ttm"] = g["NetIncome"].transform(lambda s: s.rolling(4, min_periods=4).sum())
    b["rev_ttm_prev"] = b.groupby("Symbol")["rev_ttm"].shift(4)
    b["f_rev_growth"] = (b["rev_ttm"] / b["rev_ttm_prev"] - 1).where(b["rev_ttm_prev"] > 0)
    b["f_net_margin"] = (b["ni_ttm"] / b["rev_ttm"]).where(b["rev_ttm"] > 0)
    b["f_roe"] = (b["ni_ttm"] / b["TotalShareholderEquity"]).where(b["TotalShareholderEquity"] > 0)
    b["f_de"] = b["Debt_to_Equity"]
    b["Available"] = b["FiscalDateEnding"] + pd.Timedelta(days=C.FUND_LAG_DAYS)
    keep = ["Symbol", "FiscalDateEnding", "Available", "rev_ttm", "ni_ttm", "CommonStockSharesOutstanding",
            "f_rev_growth", "f_net_margin", "f_roe", "f_de"]
    return b[keep].rename(columns={"CommonStockSharesOutstanding": "shares"}).reset_index(drop=True)


def load_earnings():
    """earnings_date table -> Symbol, Date (normalized), Time (AM/PM/'')."""
    try:
        e = db.load_table("earnings_date")
    except Exception:
        return pd.DataFrame(columns=["Symbol", "Date", "Time"])
    if e is None or e.empty:
        return pd.DataFrame(columns=["Symbol", "Date", "Time"])
    e = e.rename(columns={"Earnings Date": "Date"})
    e["Symbol"] = e["Symbol"].astype(str).str.strip().str.upper()
    e["Date"] = pd.to_datetime(e["Date"], errors="coerce").dt.normalize()
    e["Time"] = e.get("Time", "").fillna("") if "Time" in e else ""
    return e.dropna(subset=["Date"])[["Symbol", "Date", "Time"]].drop_duplicates(["Symbol", "Date"])


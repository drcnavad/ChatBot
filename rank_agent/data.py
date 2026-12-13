"""Loaders: daily bars, fundamentals and earnings dates from the project's SQLite DB (db.py). Read-only."""
import sys

import numpy as np
import pandas as pd

from rank_agent import config as C

if str(C.ROOT) not in sys.path:
    sys.path.insert(0, str(C.ROOT))
import db  # noqa: E402
import sector_mapping as sm  # noqa: E402


def universe(include_excluded=False):
    """Tradable stocks (symbols.json via sector_mapping), no benchmarks, minus do-not-buy (read live from
    sector_mapping.do_not_buy, so it follows block/unblock) and minus config.BAD_DATA_EXCLUDE."""
    syms = list(sm.tradable_symbols)
    if include_excluded:
        return syms
    drop = excluded()
    return [s for s in syms if s not in drop]


def excluded():
    """{symbol: reason} kept out of the agent's ranking: do-not-buy + bad-data list."""
    out = {s: "do-not-buy list" for s in sm.do_not_buy if s in sm.tradable_symbols}
    out.update({s: f"bad data: {r}" for s, r in C.BAD_DATA_EXCLUDE.items()})
    return out


def reference_symbols():
    return sorted(set(sm.sector_etfs) | set(sm.BENCHMARK_SYMBOLS))


def load_wide(start=C.BARS_START, end=None, symbols=None):
    """{'Open','High','Low','Close','Volume'} -> Date x Symbol frames for the universe + sector ETFs + SPY/QQQ."""
    syms = list(dict.fromkeys((symbols or universe(include_excluded=True)) + reference_symbols()))
    bars = db.load_bars(symbols=syms, start=start, end=end)
    return bars_to_wide(clean_bad_wicks(bars))


def clean_bad_wicks(bars, tol=0.4):
    """Repair isolated bad prints in the agent's copy of the bars (the DB is never modified). A Low more than tol
    below the lower of Open/Close (e.g. VZ 2026-01-08: Low 9.93 with Open/Close about 38) or a High that far above
    the higher of them becomes that body extreme. Real crash wicks (e.g. TRGP 2020-03-09) stay untouched."""
    b = bars.copy()
    body_lo = b[["Open", "Close"]].min(axis=1)
    body_hi = b[["Open", "Close"]].max(axis=1)
    # ... and the wick is also far outside the neighbouring sessions' range (an isolated print, not a wild day)
    g = b.groupby("Symbol", sort=False)
    nb_low = pd.concat([g["Low"].shift(1), g["Low"].shift(-1)], axis=1).min(axis=1)
    nb_high = pd.concat([g["High"].shift(1), g["High"].shift(-1)], axis=1).max(axis=1)
    bad_low = (b["Low"] < body_lo * (1 - tol)) & (b["Low"] < nb_low * (1 - tol))
    bad_high = (b["High"] > body_hi * (1 + tol)) & (b["High"] > nb_high * (1 + tol))
    b.loc[bad_low, "Low"] = body_lo[bad_low]
    b.loc[bad_high, "High"] = body_hi[bad_high]
    b.attrs["bad_wicks_fixed"] = int(bad_low.sum() + bad_high.sum())
    return b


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


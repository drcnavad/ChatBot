"""Daily bars from the project's SQLite DB (read-only) -> wide Date x Symbol frames."""
import sys

import pandas as pd

from ai_direction import config as C

if str(C.ROOT) not in sys.path:
    sys.path.insert(0, str(C.ROOT))
import db  # noqa: E402
import sector_mapping as sm  # noqa: E402


def universe():
    """Every tradable stock in symbols.json (no SPY / QQQ). Do-not-buy stocks are kept: this view is about direction,
    not buying, and a Down call on a blocked stock is still information."""
    return list(sm.tradable_symbols)


def reference_symbols():
    return sorted(set(sm.sector_etfs) | set(sm.BENCHMARK_SYMBOLS))


def clean_bad_wicks(bars, tol=0.4):
    """Repair isolated bad High / Low prints (e.g. VZ 2026-01-08 Low 9.93) in this copy only; the DB is never changed."""
    b = bars.copy()
    lo, hi = b[["Open", "Close"]].min(axis=1), b[["Open", "Close"]].max(axis=1)
    g = b.groupby("Symbol", sort=False)
    nb_low = pd.concat([g["Low"].shift(1), g["Low"].shift(-1)], axis=1).min(axis=1)
    nb_high = pd.concat([g["High"].shift(1), g["High"].shift(-1)], axis=1).max(axis=1)
    bad_low = (b["Low"] < lo * (1 - tol)) & (b["Low"] < nb_low * (1 - tol))
    bad_high = (b["High"] > hi * (1 + tol)) & (b["High"] > nb_high * (1 + tol))
    b.loc[bad_low, "Low"] = lo[bad_low]
    b.loc[bad_high, "High"] = hi[bad_high]
    return b


def load_wide(symbols=None, end=None):
    syms = list(dict.fromkeys((symbols or universe()) + reference_symbols()))
    bars = clean_bad_wicks(db.load_bars(symbols=syms, start=C.BARS_START, end=end))
    out = {}
    for col in ("Open", "High", "Low", "Close", "Volume"):
        out[col] = bars.pivot_table(index="Date", columns="Symbol", values=col, aggfunc="last").sort_index().astype(float)
    cols = out["Close"].columns
    return {k: v.reindex(columns=cols) for k, v in out.items()}

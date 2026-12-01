"""One ticker on the price chart: relative-strength comparison lines (stock vs SPY vs its sector ETF) and the daily hover status."""

import numpy as np
import pandas as pd

from dashboard.data import load_benchmarks
from dashboard.settings import sector_etf_for, symbol_sector

RS_COLORS = {"stock": "#1d4ed8", "market": "#64748b", "sector": "#d97706"}   # stock blue, SPY grey, sector ETF orange

def performance_names(symbol):
    """Display names of the comparison lines: {'stock': 'FTNT', 'market': 'SPY (market)', 'sector': 'XLK (Technology sector)'}."""
    etf, sector = sector_etf_for(symbol), symbol_sector.get(symbol)
    names = {"stock": symbol, "market": "SPY (market)"}
    if etf and etf != symbol:
        names["sector"] = f"{etf} ({sector} sector)" if sector else f"{etf} (sector ETF)"
    return names

def relative_strength_lines(chart, symbol):
    """% price change since the start of the chart window: the stock, SPY and its sector ETF -> {key: (name, series)}."""
    bench = load_benchmarks()
    if bench is None:
        return {}
    b = bench.reindex(chart.index).ffill()
    names, refs = performance_names(symbol), {"stock": None, "market": "SPY", "sector": sector_etf_for(symbol)}
    lines = {}
    for key, name in names.items():
        if key != "stock" and (refs[key] not in b.columns):
            continue
        px = (chart["Close"] if key == "stock" else b[refs[key]]).replace([np.inf, -np.inf], np.nan)
        first = px.first_valid_index()
        if first is not None and px.loc[first]:
            lines[key] = (name, (px / px.loc[first] - 1) * 100)
    return lines if len(lines) > 1 else {}

def daily_status(weight, score):
    """Status on an ordinary day (between decisions) for the chart hover text."""
    if score is None or pd.isna(score):
        return "Not ranked"
    if weight is not None and pd.notna(weight) and weight > 0:
        return "Hold"
    return "Score below 0" if score <= 0 else "Watch"

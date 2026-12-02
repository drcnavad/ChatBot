"""Honesty check for the stock ratings (ratings.py): did higher composite scores have higher NEXT-month returns?

Every month-end since enough history exists, score every stock with data known that day only (prices up to that
close; fundamentals from the quarter's report date, see ratings.report_dates), then measure each stock's next
21-trading-day return minus the equal-weight average of the universe. The factor weights were fixed before this
test (no fitting), so every month is out of sample for the weights. The Analysts factor has no history and is left
out here. Universe: every stock in bars_daily (also ones removed from the list later, to cut survivorship bias).
Read-only. Run: python ratings_backtest.py   (prints the tables; about a minute)"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import db  # noqa: E402
import ratings as R  # noqa: E402
import sector_mapping as sm  # noqa: E402

FWD = 21
NOT_STOCKS = {"QQQ", "SPY", "DIA", "IWM", "BTC-USD", "CL=F"} | set(sm.sector_etfs)

def month_ends(index):
    s = pd.Series(index, index=index)
    return list(s.groupby([index.year, index.month]).max())

def run(with_fundamentals=True, start=None, symbols=None, fwd=FWD):
    bars = db.load_bars()
    syms = sorted((set(symbols) if symbols else set(bars["Symbol"])) - NOT_STOCKS)
    close, high, low = R.wide(bars, "Close"), R.wide(bars, "High"), R.wide(bars, "Low")
    etf_of = {s: sm.sector_etf_for(s) for s in syms}
    sectors = {s: sm.symbol_sector.get(s, "Other") for s in syms}
    hist = None
    if with_fundamentals:
        xlsx = os.path.join(db.REPORTS, "complete_company_analysis.xlsx")
        hist = R.report_dates(R.split_adjusted(pd.read_excel(xlsx, sheet_name="1_Historical_All_Quarters")), R.load_earnings())
    dates = [d for d in month_ends(close.index) if close.index.get_loc(d) >= 252 and close.index.get_loc(d) + fwd < len(close)]
    if start:
        dates = [d for d in dates if d >= pd.Timestamp(start)]
    rows = []
    for d in dates:
        pm = R.price_metrics(close, high, low, syms, etf_of, asof=d)
        pm = pm[pm["bars"] >= 126]
        if len(pm) < 30:
            continue
        raw = pm
        if hist is not None:
            raw = raw.join(R.fundamental_metrics(hist, pm["close"], d), how="left")
        for m in R.METRICS:
            if m not in raw:
                raw[m] = np.nan
        table, _ = R.rate_all(raw, sectors, asof=d)
        i = close.index.get_loc(d)
        fr = close.iloc[i + fwd][table.index] / close.iloc[i][table.index] - 1
        ok = fr.notna()
        t = table[ok].assign(fwd=fr[ok], mom=raw.loc[ok[ok].index, "mom_12_1"])
        t["excess"] = t["fwd"] - t["fwd"].mean()
        t["decile"] = pd.qcut(t["Score"].rank(method="first"), 10, labels=False) + 1
        t["Date"] = d
        rows.append(t)
    return pd.concat(rows)

def _ic(panel, col):
    return panel.groupby("Date")[[col, "fwd"]].apply(lambda g: g[col].corr(g["fwd"], method="spearman"))

def summarize(panel, label):
    panel = panel.copy()
    lo, hi = panel["excess"].quantile([0.01, 0.99])
    panel["excess_w"] = panel["excess"].clip(lo, hi)     # 1% / 99% winsorised: a few +100% months do not decide it
    by_date = panel.groupby("Date")
    ic, ic_mom = _ic(panel, "Score"), _ic(panel, "mom")
    dec = panel.groupby("decile")["excess_w"].mean() * 100
    dec_med = panel.groupby("decile")["excess"].median() * 100
    rat = panel.groupby("Rating")["excess_w"].agg(["mean", "count"])
    rat["mean"] *= 100
    rat["hit"] = panel.groupby("Rating")["excess"].apply(lambda x: (x > 0).mean())
    spread = by_date[["decile", "excess_w"]].apply(
        lambda g: g.loc[g["decile"] == 10, "excess_w"].mean() - g.loc[g["decile"] == 1, "excess_w"].mean())
    fic = {f: _ic(panel, f).mean() for f in R.FACTORS if panel[f].notna().any()}
    print(f"\n=== {label}: {panel['Date'].min():%b %Y} - {panel['Date'].max():%b %Y}, {ic.size} months, "
          f"~{panel.groupby('Date').size().mean():.0f} stocks / month")
    print(f"Rank IC (score vs next-period return): mean {ic.mean():+.3f}, t-stat {ic.mean() / ic.std() * np.sqrt(ic.size):+.2f}, "
          f"positive in {(ic > 0).mean():.0%} of months   | 12-1 momentum alone: IC {ic_mom.mean():+.3f}")
    print(f"Top decile minus bottom decile: {spread.mean() * 100:+.2f}% / period (t {spread.mean() / spread.std() * np.sqrt(spread.size):+.2f}), "
          f"top beat bottom in {(spread > 0).mean():.0%} of months")
    print("Next-period return vs universe average (winsorised mean), by score decile (1 = lowest):")
    print("  " + "  ".join(f"D{k}:{v:+.2f}%" for k, v in dec.items()))
    print("  median: " + "  ".join(f"D{k}:{v:+.2f}%" for k, v in dec_med.items()))
    print("By rating: " + "  ".join(f"{k}: {rat.loc[k, 'mean']:+.2f}% beat avg {rat.loc[k, 'hit']:.0%} (n={int(rat.loc[k, 'count'])})"
                                    for k in R.RATINGS if k in rat.index))
    print("Factor ICs: " + "  ".join(f"{k} {v:+.3f}" for k, v in fic.items()))
    return {"ic": ic.mean(), "ic_t": ic.mean() / ic.std() * np.sqrt(ic.size), "spread": spread.mean(), "deciles": dec, "ratings": rat}

if __name__ == "__main__":
    p = run(with_fundamentals=False)
    summarize(p, "Price factors only, full history")
    summarize(p[p["Date"] < "2022-01-01"], "Price factors only, first half")
    summarize(p[p["Date"] >= "2022-01-01"], "Price factors only, second half")
    f = run(with_fundamentals=True, start="2022-01-01")
    summarize(f, "Price + fundamentals (point in time), 2022+")
    summarize(run(with_fundamentals=True, start="2022-01-01", fwd=63), "Price + fundamentals, NEXT 3 MONTHS, 2022+")
    summarize(run(with_fundamentals=True, start="2022-01-01", symbols=sm.tradable_symbols),
              "Today's list only (survivor-biased), price + fundamentals, 2022+")

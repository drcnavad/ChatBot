"""Per-stock multi-factor rating for Chirag's own decisions: Strong Buy / Buy / Hold / Sell / Strong Sell.

DISPLAY ONLY. Nothing in the strategy, the live trades, the forward test, the backtest or WINNER reads this module;
it only reads data the pipeline already saved (bars_daily, the company-report workbook, earnings_date, and the
optional analyst_snapshot table written by analyst_data.py).

Method (the way a quant / sell-side screening desk builds a scorecard):
  1. Raw factor metrics per stock, using only data known on the "as of" day (no look-ahead):
       Momentum     12-1 month return (skips the last month), 6-month return
       Trend        close vs 200-day average, 50-day vs 200-day average
       Rel strength 3- and 6-month return minus QQQ, and minus the stock's sector ETF
       Risk         63-day volatility, 1-year max drawdown, 1-year beta vs QQQ (lower = better)
       Value        earnings yield (TTM EPS / price), sales yield, book yield
       Quality      TTM ROE, TTM operating margin, TTM gross margin, debt / equity (lower = better)
       Growth       revenue growth YoY, EPS growth YoY
       Analysts     avg EPS surprise (last 4 qtrs), consensus level, consensus change vs ~3 months ago (optional table)
     Fundamentals count from the day the quarter was reported (next earnings date after quarter end, else +75 days).
  2. Each metric becomes a 0-100 percentile within the universe, averaged with its percentile within the sector
     (sector part only when the sector has >= 5 stocks with that metric). Metrics average into a factor score.
  3. Composite = weighted average of the factor scores that exist (missing factor -> weights re-normalised and the
     rating says so). The composite is ranked across the universe (0-100) and mapped to a rating:
       >= 90 Strong Buy · >= 70 Buy · >= 30 Hold · >= 10 Sell · < 10 Strong Sell
     Trend guard: no Buy / Strong Buy below the 200-day average with negative 12-1 momentum, and no Sell / Strong
     Sell above a rising 50/200-day trend (both capped at Hold).
  4. Confidence (High / Medium / Low) from data coverage, agreement of the factors and distance from a threshold;
     earnings within 7 days or < 1 year of history lowers it.
  5. Risk band from the 14-day ATR: entry zone, stop (2.5 ATR) and target (2:1 reward / risk = 5 ATR).
Not financial advice.
"""
import math
import os

import numpy as np
import pandas as pd

DISCLAIMER = ("Model rating from price history, reported fundamentals and (when saved) analyst data. "
              "Not financial advice, not the trading bot's signal; check the facts before you trade.")

WEIGHTS = {"Momentum": 0.20, "Trend": 0.10, "Rel strength": 0.15, "Risk": 0.10,
           "Value": 0.15, "Quality": 0.15, "Growth": 0.05, "Analysts": 0.10}

# metric: (factor, direction (+1 higher is better), plain label, format)
METRICS = {
    "mom_12_1": ("Momentum", 1, "12-1 month return", "pct"),
    "mom_6m": ("Momentum", 1, "6-month return", "pct"),
    "px_vs_200": ("Trend", 1, "price vs 200-day avg", "pct"),
    "ma50_vs_200": ("Trend", 1, "50-day vs 200-day avg", "pct"),
    "rs_qqq_3m": ("Rel strength", 1, "3-month return vs QQQ", "pp"),
    "rs_qqq_6m": ("Rel strength", 1, "6-month return vs QQQ", "pp"),
    "rs_sec_3m": ("Rel strength", 1, "3-month return vs sector ETF", "pp"),
    "rs_sec_6m": ("Rel strength", 1, "6-month return vs sector ETF", "pp"),
    "vol_63": ("Risk", -1, "volatility (63-day, annualised)", "pct0"),
    "mdd_252": ("Risk", 1, "max drawdown (1 year)", "pct0"),
    "beta_252": ("Risk", -1, "beta vs QQQ (1 year)", "x"),
    "earn_yield": ("Value", 1, "earnings yield (TTM EPS / price)", "pct"),
    "sales_yield": ("Value", 1, "sales yield (TTM sales / mkt cap)", "pct"),
    "book_yield": ("Value", 1, "book yield (book / price)", "pct"),
    "roe": ("Quality", 1, "TTM return on equity", "pct_raw"),
    "op_margin": ("Quality", 1, "TTM operating margin", "pct_raw"),
    "gross_margin": ("Quality", 1, "TTM gross margin", "pct_raw"),
    "debt_eq": ("Quality", -1, "debt / equity", "x"),
    "rev_growth": ("Growth", 1, "revenue growth YoY", "pct_raw"),
    "eps_growth": ("Growth", 1, "EPS growth YoY", "pct_raw"),
    "eps_surprise": ("Analysts", 1, "avg EPS surprise (last 4 qtrs)", "pct_raw"),
    "consensus": ("Analysts", 1, "analyst consensus (-2 sell .. +2 strong buy)", "x"),
    "consensus_chg": ("Analysts", 1, "consensus change vs ~3 months ago", "x"),
}
FACTORS = list(WEIGHTS)
RATINGS = ("Strong Buy", "Buy", "Hold", "Sell", "Strong Sell")
THRESHOLDS = ((90, "Strong Buy"), (70, "Buy"), (30, "Hold"), (10, "Sell"), (-1, "Strong Sell"))
MIN_SECTOR = 5            # sector percentile only with >= 5 peers holding the metric
REPORT_LAG_DAYS = 75      # quarter counts this long after its end when the report date is unknown
STALE_FUND_DAYS = 200     # older last-known quarter -> fundamentals treated as missing
ATR_N, STOP_ATR, RR = 14, 2.5, 2.0
EARNINGS_WARN_DAYS = 7
ANALYST_MAX_AGE_DAYS = 35   # analyst_snapshot older than this is not used

# ---------------------------------------------------------------------------------------------------- helpers

def rating_for(score):
    """Composite percentile (0-100) -> rating label."""
    if score is None or (isinstance(score, float) and math.isnan(score)):
        return "Not rated"
    for cut, label in THRESHOLDS:
        if score >= cut:
            return label
    return "Strong Sell"

def _pct_rank(s):
    """0-100 percentile (ties averaged); NaN stays NaN. A lone value scores 50."""
    s = s.astype(float)
    n = s.notna().sum()
    if n == 0:
        return s
    if n == 1:
        return s.where(s.isna(), 50.0)
    return (s.rank(method="average") - 1) / (n - 1) * 100

def percentile_scores(raw, sectors):
    """raw: DataFrame (index Symbol, columns = METRICS keys). Returns same-shape 0-100 scores (direction applied):
    mean of universe percentile and (when the sector has >= MIN_SECTOR values) sector percentile."""
    out = pd.DataFrame(index=raw.index)
    sec = pd.Series(sectors).reindex(raw.index).fillna("Other")
    for m, (_, direction, _, _) in METRICS.items():
        if m not in raw:
            out[m] = np.nan
            continue
        x = raw[m].astype(float) * direction
        uni = _pct_rank(x)
        sp = pd.Series(np.nan, index=raw.index)
        for _, idx in sec.groupby(sec).groups.items():
            xs = x.loc[idx]
            if xs.notna().sum() >= MIN_SECTOR:
                sp.loc[idx] = _pct_rank(xs)
        out[m] = pd.concat([uni, sp], axis=1).mean(axis=1, skipna=True).where(uni.notna())
    return out

def combine(scores):
    """Metric scores -> (factor scores frame, composite series, coverage series = share of factor weight present)."""
    fac = pd.DataFrame({f: scores[[m for m, v in METRICS.items() if v[0] == f]].mean(axis=1, skipna=True)
                        for f in FACTORS})
    w = pd.Series(WEIGHTS)
    have = fac.notna()
    wsum = have.mul(w, axis=1).sum(axis=1)
    comp = (fac.fillna(0).mul(w, axis=1).sum(axis=1) / wsum.replace(0, np.nan))
    return fac, comp, wsum / w.sum()

# ---------------------------------------------------------------------------------------------------- price factors

def wide(bars, col):
    return bars.pivot_table(index="Date", columns="Symbol", values=col, aggfunc="last").sort_index()

def _ret(c, n):
    return c.iloc[-1] / c.iloc[-1 - n] - 1 if len(c) > n else pd.Series(np.nan, index=c.columns)

def price_metrics(close, high, low, symbols, etf_of, bench="QQQ", asof=None):
    """Price-based raw metrics + ATR / close / 50 / 200-day per symbol, from rows <= asof only."""
    if asof is not None:
        close, high, low = close.loc[:asof], high.loc[:asof], low.loc[:asof]
    close, high, low = close.tail(260), high.tail(260), low.tail(260)
    syms = [s for s in symbols if s in close.columns]
    out = pd.DataFrame(index=pd.Index(syms, name="Symbol"))
    if close.empty or not syms:
        return out
    c = close[syms]
    nbar = c.notna().sum()
    last = c.ffill().iloc[-1]
    def ret_n(frame, n):   # per column: last / value n rows back (NaN when the column lacks n+1 bars)
        r = frame.iloc[-1] / frame.shift(n).iloc[-1] - 1
        return r
    cf = c.ffill(limit=3)
    out["close"] = last
    out["bars"] = nbar
    out["mom_12_1"] = (cf.shift(21).iloc[-1] / cf.shift(252).iloc[-1] - 1)
    out["mom_6m"] = ret_n(cf, 126)
    ma200 = cf.rolling(200, min_periods=200).mean().iloc[-1]
    ma50 = cf.rolling(50, min_periods=50).mean().iloc[-1]
    out["ma50"], out["ma200"] = ma50, ma200
    out["px_vs_200"] = last / ma200 - 1
    out["ma50_vs_200"] = ma50 / ma200 - 1
    r63, r126 = ret_n(cf, 63), ret_n(cf, 126)
    if bench in close.columns:
        b = close[bench].ffill()
        b63, b126 = b.iloc[-1] / b.iloc[-64] - 1 if len(b) > 63 else np.nan, b.iloc[-1] / b.iloc[-127] - 1 if len(b) > 126 else np.nan
        out["rs_qqq_3m"], out["rs_qqq_6m"] = r63 - b63, r126 - b126
    etfs = {s: etf_of.get(s) for s in syms}
    for col, n, rr in (("rs_sec_3m", 63, r63), ("rs_sec_6m", 126, r126)):
        vals = {}
        for s in syms:
            e = etfs[s]
            if e and e in close.columns and len(close) > n:
                ec = close[e].ffill()
                vals[s] = rr[s] - (ec.iloc[-1] / ec.iloc[-1 - n] - 1)
        out[col] = pd.Series(vals, dtype=float)
    lr = np.log(cf).diff()
    t63 = lr.tail(63)
    out["vol_63"] = (t63.std() * math.sqrt(252)).where(t63.count() >= 50)
    win = cf.tail(252)
    mdd = (win / win.cummax() - 1).min()
    out["mdd_252"] = mdd.where(nbar >= 126)
    if bench in close.columns:
        br = np.log(close[bench].ffill()).diff().tail(252)
        sr = lr.tail(252)
        cov = sr.apply(lambda col: col.cov(br, min_periods=126))
        out["beta_252"] = cov / br.var()
    h, l = high[syms].tail(ATR_N + 1), low[syms].tail(ATR_N + 1)
    pc = c.tail(ATR_N + 1).shift(1)
    tr = pd.concat({"a": h - l, "b": (h - pc).abs(), "c": (l - pc).abs()}).groupby(level=1).max()
    tr = tr.tail(ATR_N)
    out["atr"] = tr.mean().where(tr.count() >= ATR_N - 2)
    return out

# ---------------------------------------------------------------------------------------------------- fundamentals

def split_adjusted(hist):
    """Quarterly rows with per-share fields restated to the latest share basis (bars are split-adjusted, so a
    pre-split EPS against a post-split price would be wrong by the split ratio). A split = shares jumping >= 1.8x
    (or <= 1/1.8) quarter over quarter."""
    h = hist.sort_values(["Symbol", "FiscalDateEnding"]).copy()
    h["_adj"] = 1.0
    for sym, g in h.groupby("Symbol"):
        sh = g["CommonStockSharesOutstanding"].astype(float)
        ratio = (sh / sh.shift(1)).fillna(1.0)
        step = ratio.where((ratio >= 1.8) | (ratio <= 1 / 1.8), 1.0)
        # factor for a row = product of the later split steps (applied to earlier quarters)
        fac = step[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
        h.loc[g.index, "_adj"] = fac.values
    for col in ("TTM_EPS", "TTM_RevenuePerShare", "BVPS"):
        if col in h:
            h[col] = h[col].astype(float) / h["_adj"]
    return h

def report_dates(hist, earnings):
    """Day each quarter became public: first earnings date in (quarter end, +100 days], else quarter end + 75 days."""
    h = hist.copy()
    h["FiscalDateEnding"] = pd.to_datetime(h["FiscalDateEnding"])
    h["Known"] = h["FiscalDateEnding"] + pd.Timedelta(days=REPORT_LAG_DAYS)
    if earnings is not None and len(earnings):
        ed = earnings.groupby("Symbol")["Earnings Date"].apply(lambda s: np.sort(pd.to_datetime(s).values))
        def known(r):
            ds = ed.get(r.Symbol)
            if ds is not None:
                after = ds[(ds > np.datetime64(r.FiscalDateEnding)) & (ds <= np.datetime64(r.FiscalDateEnding + pd.Timedelta(days=100)))]
                if len(after):
                    return pd.Timestamp(after[0])
            return r.Known
        h["Known"] = [known(r) for r in h.itertuples()]
    return h

def fundamental_metrics(hist, prices, asof):
    """Raw value / quality / growth metrics per symbol from the latest quarter public on `asof` (point in time).
    prices: Series close per symbol on asof."""
    asof = pd.Timestamp(asof)
    h = hist[(hist["Known"] <= asof) & (hist["FiscalDateEnding"] >= asof - pd.Timedelta(days=STALE_FUND_DAYS + REPORT_LAG_DAYS))]
    if h.empty:
        return pd.DataFrame()
    q = h.sort_values("FiscalDateEnding").groupby("Symbol").tail(1).set_index("Symbol")
    px = prices.reindex(q.index).astype(float)
    f = lambda c: q[c].astype(float) if c in q else pd.Series(np.nan, index=q.index)
    out = pd.DataFrame(index=q.index)
    out["earn_yield"] = f("TTM_EPS") / px
    out["sales_yield"] = f("TTM_RevenuePerShare") / px
    out["book_yield"] = f("BVPS") / px
    # percentiles are rank-based, so outliers need no clipping (clipping would only create ties)
    out["roe"] = f("TTM_ROE")
    out["op_margin"] = f("TTM_OperatingMargin")
    out["gross_margin"] = f("TTM_GrossMargin")
    de = f("Debt_to_Equity")
    eq = f("TotalShareholderEquity")
    out["debt_eq"] = de.where(~(eq <= 0), np.inf)      # negative equity ranks as the most levered
    out["rev_growth"] = f("RevenueGrowth_YoY")
    out["eps_growth"] = f("EPSGrowth_YoY")
    out["fund_quarter"] = q["FiscalDateEnding"]
    return out

# ---------------------------------------------------------------------------------------------------- analysts

def analyst_metrics(snap):
    """analyst_snapshot rows (Symbol, Kind = rec|eps, Period, fields) -> eps_surprise, consensus, consensus_chg, as_of."""
    if snap is None or not len(snap):
        return pd.DataFrame()
    cols = ["Symbol", "Kind", "Period", "As_Of", "strongBuy", "buy", "hold", "sell", "strongSell", "surprisePercent"]
    s = snap.reindex(columns=list(dict.fromkeys(list(snap.columns) + cols)))   # a missing column = no data, not a crash
    out = {}
    eps = s[s["Kind"] == "eps"]
    rec = s[s["Kind"] == "rec"]
    for sym in s["Symbol"].unique():
        row = {}
        e = eps[eps["Symbol"] == sym].sort_values("Period").tail(4)
        sp = pd.to_numeric(e["surprisePercent"], errors="coerce").dropna()
        if len(sp):
            row["eps_surprise"] = float(sp.clip(-50, 50).mean())
        r = rec[rec["Symbol"] == sym].sort_values("Period")
        if len(r):
            def level(x):
                n = sum(float(x[k] or 0) for k in ("strongBuy", "buy", "hold", "sell", "strongSell"))
                return np.nan if n == 0 else (2 * float(x["strongBuy"]) + float(x["buy"]) - float(x["sell"]) - 2 * float(x["strongSell"])) / n
            now, old = level(r.iloc[-1]), level(r.iloc[0])
            row["consensus"] = now
            if len(r) >= 3:
                row["consensus_chg"] = now - old
            row["analysts_n"] = int(sum(float(r.iloc[-1][k] or 0) for k in ("strongBuy", "buy", "hold", "sell", "strongSell")))
        row["analyst_as_of"] = s.loc[s["Symbol"] == sym, "As_Of"].max()
        out[sym] = row
    return pd.DataFrame.from_dict(out, orient="index")

# ---------------------------------------------------------------------------------------------------- scorecard

def _fmt(v, kind):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    if isinstance(v, float) and math.isinf(v):
        return "n/a (negative equity)"
    if kind == "pct":
        return f"{v * 100:+.1f}%"
    if kind == "pct0":
        return f"{v * 100:.0f}%"
    if kind == "pp":
        return f"{v * 100:+.1f} pts"
    if kind == "pct_raw":
        return f"{v:+.1f}%"
    return f"{v:.2f}"

def score_universe(raw, sectors):
    """Raw metrics frame -> DataFrame with factor scores, composite, composite rank, coverage and rating."""
    scores = percentile_scores(raw, sectors)
    fac, comp, cov = combine(scores)
    res = fac.copy()
    res["Composite_raw"] = comp
    res["Score"] = _pct_rank(comp)
    res["Coverage"] = cov
    return res, scores

def rate_all(raw, sectors, next_earnings=None, asof=None):
    """Full rating table (one row per symbol) from a raw metric frame (price_metrics + fundamentals + analysts)."""
    res, scores = score_universe(raw, sectors)
    rows = []
    asof = pd.Timestamp(asof) if asof is not None else None
    for sym in res.index:
        r, raw_r = res.loc[sym], raw.loc[sym]
        score = r["Score"]
        rating = rating_for(score) if pd.notna(score) and (raw_r.get("bars", 0) or 0) >= 126 else "Not rated"
        guard = ""
        trend_down = pd.notna(raw_r.get("px_vs_200")) and raw_r["px_vs_200"] < 0 and pd.notna(raw_r.get("mom_12_1")) and raw_r["mom_12_1"] < 0
        trend_up = pd.notna(raw_r.get("px_vs_200")) and raw_r["px_vs_200"] > 0 and pd.notna(raw_r.get("ma50_vs_200")) and raw_r["ma50_vs_200"] > 0
        if rating in ("Strong Buy", "Buy") and trend_down:
            rating, guard = "Hold", "Capped at Hold: below its 200-day average with negative 12-1 momentum."
        elif rating in ("Sell", "Strong Sell") and trend_up:
            rating, guard = "Hold", "Raised to Hold: still above a rising 200-day trend."
        # confidence
        fs = r[FACTORS].dropna()
        pts = 0
        cov = r["Coverage"]
        pts += 2 if cov >= 0.85 else 1 if cov >= 0.6 else 0
        if len(fs) and pd.notna(score):
            same = ((fs - 50) * (score - 50) > 0).mean()
            pts += 2 if same >= 0.75 else 1 if same >= 0.6 else 0
            margin = min(abs(score - c) for c, _ in THRESHOLDS[:-1])
            pts += 1 if margin >= 5 else 0
        ned = (next_earnings or {}).get(sym)
        days_to_ed = None
        if ned is not None and pd.notna(ned) and asof is not None:
            days_to_ed = (pd.Timestamp(ned).normalize() - asof.normalize()).days
            if 0 <= days_to_ed <= EARNINGS_WARN_DAYS:
                pts -= 1
        if (raw_r.get("bars", 0) or 0) < 252:
            pts -= 1
        conf = "High" if pts >= 4 else "Medium" if pts >= 2 else "Low"
        rows.append({"Symbol": sym, "Rating": rating, "Score": score, "Confidence": conf, "Coverage": cov,
                     "Guard": guard, "Days_To_Earnings": days_to_ed, "Next_Earnings": ned,
                     **{f: r[f] for f in FACTORS}})
    out = pd.DataFrame(rows).set_index("Symbol") if rows else pd.DataFrame(columns=["Rating", "Score"])
    return out, scores

def risk_band(close, atr, rating):
    """Entry zone / stop / target from the 14-day ATR (None when ATR is missing)."""
    if close is None or atr is None or not (atr == atr) or not (close == close) or atr <= 0:
        return None
    risk = STOP_ATR * atr
    if rating in ("Sell", "Strong Sell"):
        return {"kind": "sell", "trim_lo": close, "trim_hi": close + 1.0 * atr, "invalidate": close + risk,
                "downside": max(close - RR * risk, 0.0), "atr": atr}
    return {"kind": "buy", "entry_lo": close - 1.0 * atr, "entry_hi": close, "stop": close - risk,
            "target": close + RR * risk, "atr": atr}

def rationale(sym, raw_row, metric_scores, n=3):
    """(top positives, top risks): plain sentences from the strongest / weakest metric percentiles."""
    s = metric_scores.loc[sym].dropna() if sym in metric_scores.index else pd.Series(dtype=float)
    pos, neg = [], []
    for m, v in s.sort_values(ascending=False).items():
        if v >= 60 and len(pos) < n:
            _, _, label, kind = METRICS[m]
            pos.append(f"{label[0].upper() + label[1:]} {_fmt(raw_row.get(m), kind)} (better than {v:.0f}% of peers)")
    for m, v in s.sort_values().items():
        if v <= 40 and len(neg) < n:
            _, _, label, kind = METRICS[m]
            neg.append(f"{label[0].upper() + label[1:]} {_fmt(raw_row.get(m), kind)} (worse than {100 - v:.0f}% of peers)")
    return pos, neg

def missing_factors(row):
    return [f for f in FACTORS if pd.isna(row.get(f))]

# ---------------------------------------------------------------------------------------------------- live build

def build_ratings(bars, symbols, sectors, etf_of, hist=None, earnings=None, analyst=None, asof=None):
    """Everything the dashboard shows. Returns dict(table, raw, scores, asof)."""
    close, high, low = wide(bars, "Close"), wide(bars, "High"), wide(bars, "Low")
    if close.empty:
        return {"table": pd.DataFrame(), "raw": pd.DataFrame(), "scores": pd.DataFrame(), "asof": None}
    asof = pd.Timestamp(asof) if asof is not None else close.index[-1]
    pm = price_metrics(close, high, low, symbols, etf_of, asof=asof)
    raw = pm
    if hist is not None and len(hist):
        fm = fundamental_metrics(hist, pm["close"], asof)
        raw = raw.join(fm, how="left")
    if analyst is not None and len(analyst):
        fresh = analyst[pd.to_datetime(analyst["As_Of"], errors="coerce") >= asof - pd.Timedelta(days=ANALYST_MAX_AGE_DAYS)]
        if len(fresh):             # older than ANALYST_MAX_AGE_DAYS: the Analysts factor is left out (and listed missing)
            raw = raw.join(analyst_metrics(fresh), how="left")
    for m in METRICS:
        if m not in raw:
            raw[m] = np.nan
    nxt = {}
    if earnings is not None and len(earnings):
        e = earnings.copy()
        e["Earnings Date"] = pd.to_datetime(e["Earnings Date"], errors="coerce")
        fut = e[e["Earnings Date"] > asof]
        nxt = fut.groupby("Symbol")["Earnings Date"].min().to_dict()
    table, scores = rate_all(raw, sectors, nxt, asof)
    table["Sector"] = [sectors.get(s, "Other") for s in table.index]
    table["Close"] = raw["close"]
    return {"table": table, "raw": raw, "scores": scores, "asof": asof}

def load_inputs(symbols=None):
    """Read the saved data (read-only): bars, company-report history, earnings dates, analyst snapshot."""
    import db
    import sector_mapping as sm
    syms = list(symbols) if symbols is not None else list(sm.tradable_symbols)
    etf_of = {s: sm.sector_etf_for(s) for s in syms}
    need = sorted(set(syms) | {"QQQ"} | {e for e in etf_of.values() if e})
    bars = db.load_bars(need, start=pd.Timestamp.now().normalize() - pd.Timedelta(days=420))
    hist = None
    xlsx = os.path.join(db.REPORTS, "complete_company_analysis.xlsx")
    if os.path.exists(xlsx):
        try:
            hist = report_dates(split_adjusted(pd.read_excel(xlsx, sheet_name="1_Historical_All_Quarters", engine="openpyxl")),
                                load_earnings())
        except Exception as e:     # bad / old workbook: rate without fundamentals and say so
            print(f"ratings: fundamentals unreadable ({type(e).__name__}: {e})")
    analyst = db.load_table("analyst_snapshot") if db.has_table("analyst_snapshot") else None
    return dict(bars=bars, symbols=syms, sectors={s: sm.symbol_sector.get(s, "Other") for s in syms}, etf_of=etf_of,
                hist=hist, earnings=load_earnings(), analyst=analyst)

def load_earnings():
    import db
    if not db.has_table("earnings_date"):
        return pd.DataFrame(columns=["Symbol", "Earnings Date"])
    e = db.load_table("earnings_date")
    e["Symbol"] = e["Symbol"].astype(str).str.strip().str.upper()
    e["Earnings Date"] = pd.to_datetime(e["Earnings Date"], errors="coerce")
    return e.dropna(subset=["Earnings Date"])

def current_ratings():
    return build_ratings(**load_inputs())

if __name__ == "__main__":
    r = current_ratings()
    t = r["table"].sort_values("Score", ascending=False)
    print(f"as of {r['asof']:%Y-%m-%d}: {len(t)} stocks")
    print(t["Rating"].value_counts().to_string())
    print(t[["Rating", "Score", "Confidence", "Coverage"] + FACTORS].round(1).to_string())

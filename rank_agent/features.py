"""Point-in-time features. Every value on date t uses only bars, fundamentals and earnings dates known by the close
of t (rolling windows end at t; fundamentals only FUND_LAG_DAYS after quarter end; earnings strictly before t).
build_features() is a pure function of its inputs, so tests can check that truncating the data never changes a past row."""
import numpy as np
import pandas as pd

from rank_agent import config as C
from rank_agent import data as D
import backtest_engine as be  # noqa: E402  read-only analysis helpers (relative_strength, wilder_rsi); no order code

GROUPS = {
    "technical": ["mom_1", "mom_5", "mom_10", "mom_21", "mom_63", "mom_126", "mom_252", "rs_short", "rs_short_rank",
                  "rs_long", "stretch_10", "dist_ma50", "dist_ma200", "ma50_vs_ma200", "rsi_14", "vol_21", "vol_63",
                  "vol_ratio", "atr_pct", "off_high_252", "off_low_252", "vol_surge", "macd_hist", "bb_pos", "gap_1",
                  "mom_21_rank", "sector_rel_21"],
    "signals": ["sig_live_top10", "sig_breakout20", "sig_dip", "sig_golden5", "sig_ma10x30", "sig_near_high",
                "sig_bb_bounce"],
    "market": ["qqq_above_200", "qqq_ret_21", "qqq_vol_21", "spy_ret_5", "breadth_200", "univ_ret_21"],
    "fundamentals": ["f_net_margin_rk", "f_rev_growth_rk", "f_earn_yield_rk", "f_roe_rk", "f_de"],
    "earnings": ["days_since_earn", "earn_within_5"],
}
OPTIONAL_GROUPS = ("signals", "fundamentals", "earnings")
SIGNALS = {
    "sig_live_top10": "Live strategy pick (short-term RS top 10, not stretched)",
    "sig_breakout20": "New 20-day high breakout",
    "sig_dip": "Buy the dip (RSI < 35 above 200-day avg)",
    "sig_golden5": "Golden cross in the last 5 days",
    "sig_ma10x30": "10-day avg crossed above 30-day (last 3 days)",
    "sig_near_high": "Within 3% of 52-week high",
    "sig_bb_bounce": "Bounce from lower Bollinger band",
}


def all_features(groups=None):
    groups = groups or list(GROUPS)
    return [f for g in GROUPS if g in groups for f in GROUPS[g]]


def _xrank(w):
    return w.rank(axis=1, pct=True)


def build_features(W, fund=None, earn=None, symbols=None):
    """W: wide OHLCV dict (data.load_wide). Returns long frame indexed (Date, Symbol) with every feature plus helper
    columns close / atr / vol_21 / eligible. Rows only for symbols with a close on that date."""
    O, H, L, Cl, V = (W[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    syms = [s for s in (symbols or D.universe()) if s in Cl.columns]
    c = Cl[syms]
    elig = c.notna().cumsum().where(c.notna()) >= C.MIN_BARS
    f = {}
    r1 = c.pct_change(fill_method=None)
    for n in (1, 5, 10, 21, 63, 126, 252):
        f[f"mom_{n}"] = c / c.shift(n) - 1
    rs_s = be.relative_strength(Cl, symbols=syms, eligible_w=elig, windows=be.RS_SHORT_WINDOWS)
    f["rs_short"] = rs_s
    f["rs_short_rank"] = rs_s.rank(axis=1, ascending=False)
    f["rs_long"] = be.relative_strength(Cl, symbols=syms, eligible_w=elig, windows=be.RS_WINDOWS)
    ma = {n: c.rolling(n).mean() for n in (10, 30, 50, 200)}
    f["stretch_10"] = c / ma[10] - 1
    f["dist_ma50"] = c / ma[50] - 1
    f["dist_ma200"] = c / ma[200] - 1
    f["ma50_vs_ma200"] = ma[50] / ma[200] - 1
    f["rsi_14"] = c.apply(be.wilder_rsi)
    f["vol_21"] = r1.rolling(21).std()
    f["vol_63"] = r1.rolling(63).std()
    f["vol_ratio"] = f["vol_21"] / f["vol_63"]
    prev = c.shift(1)
    tr = pd.concat([(H[syms] - L[syms]), (H[syms] - prev).abs(), (L[syms] - prev).abs()]).groupby(level=0).max()
    atr = tr.reindex(c.index).rolling(14).mean()
    atr_r = tr.reindex(c.index).rolling(C.ATR_WINDOW).median()     # robust ATR for entry / target / stop levels
    f["atr_pct"] = atr / c
    f["off_high_252"] = c / H[syms].rolling(252, min_periods=126).max() - 1
    f["off_low_252"] = c / L[syms].rolling(252, min_periods=126).min() - 1
    f["vol_surge"] = V[syms] / V[syms].rolling(20).mean().shift(1)
    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = e12 - e26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    m20, s20 = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pos"] = (c - m20) / (2 * s20)
    f["gap_1"] = O[syms] / prev - 1
    f["mom_21_rank"] = _xrank(f["mom_21"].where(elig))
    etf_ret = Cl / Cl.shift(21) - 1
    spy21 = etf_ret["SPY"] if "SPY" in etf_ret else pd.Series(0.0, index=c.index)
    sec = pd.DataFrame({s: (etf_ret[be.sector_mapping.sector_etf_for(s)] if be.sector_mapping.sector_etf_for(s) in etf_ret
                            else spy21) for s in syms}, index=c.index)
    f["sector_rel_21"] = sec.sub(spy21, axis=0)
    # strategy entry signals (the forward-test families, computed from bars)
    f["sig_live_top10"] = ((f["rs_short_rank"] <= 10) & (rs_s > 0) & (f["stretch_10"] <= 0.15)).astype(float)
    f["sig_breakout20"] = (c >= H[syms].rolling(20).max().shift(1)).astype(float)
    f["sig_dip"] = ((f["rsi_14"] < 35) & (c > ma[200])).astype(float)
    gc = (ma[50] > ma[200]).astype(int)
    f["sig_golden5"] = ((gc.diff() == 1).astype(int).rolling(5, min_periods=1).max() == 1).astype(float)
    x = (ma[10] > ma[30]).astype(int)
    f["sig_ma10x30"] = ((x.diff() == 1).astype(int).rolling(3, min_periods=1).max() == 1).astype(float)
    f["sig_near_high"] = (f["off_high_252"] > -0.03).astype(float)
    lower = m20 - 2 * s20
    f["sig_bb_bounce"] = ((c > lower) & (prev <= lower.shift(1))).astype(float)
    # market regime (same value for every stock on a date)
    q = Cl["QQQ"] if "QQQ" in Cl else c.mean(axis=1)
    mk = {"qqq_above_200": (q > q.rolling(200).mean()).astype(float), "qqq_ret_21": q / q.shift(21) - 1,
          "qqq_vol_21": q.pct_change(fill_method=None).rolling(21).std(),
          "spy_ret_5": (Cl["SPY"] / Cl["SPY"].shift(5) - 1) if "SPY" in Cl else q * 0,
          "breadth_200": (c > ma[200]).where(elig).mean(axis=1), "univ_ret_21": f["mom_21"].where(elig).mean(axis=1)}
    for k, s in mk.items():
        f[k] = pd.DataFrame(np.repeat(s.values[:, None], len(syms), axis=1), index=c.index, columns=syms)
    out = pd.DataFrame({k: v.reindex(columns=syms).stack(future_stack=True) for k, v in f.items()})
    out["close"] = c.stack(future_stack=True)
    out["atr"] = atr.stack(future_stack=True)
    out["atr_r"] = atr_r.stack(future_stack=True)
    out["eligible"] = elig.stack(future_stack=True).astype(bool)
    out.index.names = ["Date", "Symbol"]
    out = out[out["close"].notna()]
    out = _add_fundamentals(out, fund)
    out = _add_earnings(out, earn, c.index)
    return out


def _add_fundamentals(out, fund):
    cols = ["f_net_margin_rk", "f_rev_growth_rk", "f_earn_yield_rk", "f_roe_rk", "f_de"]
    if fund is None or len(fund) == 0:
        for k in cols:
            out[k] = np.nan
        return out
    left = out[["close"]].reset_index().sort_values("Date")
    right = fund.sort_values("Available")
    m = pd.merge_asof(left, right, left_on="Date", right_on="Available", by="Symbol", direction="backward")
    mcap = m["close"] * m["shares"]
    m["f_earn_yield"] = (m["ni_ttm"] / mcap).where(mcap > 0)
    m = m.set_index(["Date", "Symbol"])
    for raw in ("f_net_margin", "f_rev_growth", "f_earn_yield", "f_roe"):
        out[raw + "_rk"] = m[raw].reindex(out.index).groupby(level="Date").rank(pct=True)
    out["f_de"] = m["f_de"].reindex(out.index).clip(-5, 20)
    return out


def _add_earnings(out, earn, dates):
    out["days_since_earn"] = np.nan
    out["earn_within_5"] = np.nan
    if earn is None or len(earn) == 0:
        return out
    pos = pd.Series(np.arange(len(dates)), index=dates)
    idx_dates = out.index.get_level_values("Date")
    syms = out.index.get_level_values("Symbol")
    dpos = pos.reindex(idx_dates).to_numpy()
    since = np.full(len(out), np.nan)
    within = np.full(len(out), np.nan)
    cover_start = earn["Date"].min()
    for s, g in earn.groupby("Symbol"):
        mask = (syms == s)
        if not mask.any():
            continue
        ed = np.sort(g["Date"].to_numpy())
        epos = np.searchsorted(dates.to_numpy(), ed)          # session index of each report date (or next session)
        td = idx_dates[mask].to_numpy()
        k = np.searchsorted(ed, td, side="left") - 1          # last report STRICTLY before t
        has = k >= 0
        v = np.full(mask.sum(), np.nan)
        v[has] = dpos[mask][has] - epos[k[has]]
        since[mask] = np.minimum(v, 90)
        nxt = np.searchsorted(ed, td, side="left")            # next scheduled report on/after t (dates are announced weeks ahead)
        w = np.zeros(mask.sum())
        ok = nxt < len(ed)
        w[ok] = (epos[nxt[ok]] - dpos[mask][ok]) <= 5
        w[td < np.datetime64(cover_start)] = np.nan
        within[mask] = w
    out["days_since_earn"] = since
    out["earn_within_5"] = within
    return out


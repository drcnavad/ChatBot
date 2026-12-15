"""Point-in-time features and labels. A feature on date t uses only bars up to the close of t; a label at t uses only
bars after t (entry = next session's open, exit = close of session t + h)."""
import numpy as np
import pandas as pd

from ai_direction import config as C

FEATURES = ["mom_1", "mom_5", "mom_10", "mom_21", "mom_63", "mom_126", "mom_252", "mom_21_rank", "mom_63_rank",
            "stretch_10", "dist_ma20", "dist_ma50", "dist_ma200", "ma50_vs_ma200", "rsi_14", "vol_21", "vol_63",
            "vol_ratio", "atr_pct", "off_high_252", "off_low_252", "vol_surge", "macd_hist", "bb_pos", "gap_1",
            "up_days_10", "sector_rel_21", "qqq_above_200", "qqq_ret_5", "qqq_ret_21", "qqq_vol_21", "breadth_200",
            "univ_ret_21"]


def _rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn)


def robust_atr(W, syms):
    H, L, Cl = W["High"][syms], W["Low"][syms], W["Close"][syms]
    prev = Cl.shift(1)
    tr = pd.concat([H - L, (H - prev).abs(), (L - prev).abs()]).groupby(level=0).max().reindex(Cl.index)
    return tr.rolling(C.ATR_WINDOW, min_periods=C.ATR_WINDOW // 2).median()


def build(W, symbols):
    """Long frame indexed (Date, Symbol): FEATURES + close, atr_r (robust ATR), eligible."""
    import sector_mapping as sm
    O, H, L, Cl, V = (W[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    syms = [s for s in symbols if s in Cl.columns]
    c = Cl[syms]
    elig = (c.notna().cumsum().where(c.notna()) >= C.MIN_BARS)
    f = {}
    r1 = c.pct_change(fill_method=None)
    for n in (1, 5, 10, 21, 63, 126, 252):
        f[f"mom_{n}"] = c / c.shift(n) - 1
    f["mom_21_rank"] = f["mom_21"].where(elig).rank(axis=1, pct=True)
    f["mom_63_rank"] = f["mom_63"].where(elig).rank(axis=1, pct=True)
    ma = {n: c.rolling(n).mean() for n in (10, 20, 50, 200)}
    f["stretch_10"] = c / ma[10] - 1
    for n in (20, 50, 200):
        f[f"dist_ma{n}"] = c / ma[n] - 1
    f["ma50_vs_ma200"] = ma[50] / ma[200] - 1
    f["rsi_14"] = c.apply(_rsi)
    f["vol_21"] = r1.rolling(21).std()
    f["vol_63"] = r1.rolling(63).std()
    f["vol_ratio"] = f["vol_21"] / f["vol_63"]
    atr_r = robust_atr(W, syms)
    f["atr_pct"] = atr_r / c
    f["off_high_252"] = c / H[syms].rolling(252, min_periods=126).max() - 1
    f["off_low_252"] = c / L[syms].rolling(252, min_periods=126).min() - 1
    f["vol_surge"] = V[syms] / V[syms].rolling(20).mean().shift(1)
    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = e12 - e26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    m20, s20 = ma[20], c.rolling(20).std()
    f["bb_pos"] = (c - m20) / (2 * s20)
    prev = c.shift(1)
    f["gap_1"] = O[syms] / prev - 1
    f["up_days_10"] = (r1 > 0).astype(float).rolling(10).mean()
    etf21 = Cl / Cl.shift(21) - 1
    spy21 = etf21["SPY"] if "SPY" in etf21 else pd.Series(0.0, index=c.index)
    sec = pd.DataFrame({s: (etf21[sm.sector_etf_for(s)] if sm.sector_etf_for(s) in etf21 else spy21) for s in syms},
                       index=c.index)
    f["sector_rel_21"] = sec.sub(spy21, axis=0)
    q = Cl["QQQ"] if "QQQ" in Cl else c.mean(axis=1)
    mk = {"qqq_above_200": (q > q.rolling(200).mean()).astype(float), "qqq_ret_5": q / q.shift(5) - 1,
          "qqq_ret_21": q / q.shift(21) - 1, "qqq_vol_21": q.pct_change(fill_method=None).rolling(21).std(),
          "breadth_200": (c > ma[200]).where(elig).mean(axis=1), "univ_ret_21": f["mom_21"].where(elig).mean(axis=1)}
    for k, s in mk.items():
        f[k] = pd.DataFrame(np.repeat(s.to_numpy()[:, None], len(syms), axis=1), index=c.index, columns=syms)
    out = pd.DataFrame({k: v.reindex(columns=syms).stack(future_stack=True) for k, v in f.items()})
    out["close"] = c.stack(future_stack=True)
    out["atr_r"] = atr_r.stack(future_stack=True)
    out["eligible"] = elig.stack(future_stack=True).fillna(False).astype(bool)
    out.index.names = ["Date", "Symbol"]
    out = out[out["close"].notna()]
    return out.replace([np.inf, -np.inf], np.nan).infer_objects()


def fwd_max(x, h):
    return x.shift(-h).rolling(h).max()


def fwd_min(x, h):
    return x.shift(-h).rolling(h).min()


def labels(W, symbols, horizons=C.HORIZONS):
    """Long frame (Date, Symbol): ret_h = close(t+h) / open(t+1) - 1 - 0.2%, up_h = ret_h > 0,
    hi_h / lo_h = highest high / lowest low over sessions t+1..t+h relative to open(t+1)."""
    O, H, L, Cl = (W[k][symbols] for k in ("Open", "High", "Low", "Close"))
    entry = O.shift(-1)
    cols = {}
    for h in horizons:
        r = Cl.shift(-h) / entry - 1 - C.ROUND_TRIP
        cols[f"ret_{h}"] = r
        cols[f"up_{h}"] = (r > 0).astype(float).where(r.notna())
        cols[f"hi_{h}"] = fwd_max(H, h) / entry - 1
        cols[f"lo_{h}"] = fwd_min(L, h) / entry - 1
    out = pd.DataFrame({k: v.stack(future_stack=True) for k, v in cols.items()})
    out.index.names = ["Date", "Symbol"]
    return out


def dataset(W=None, symbols=None):
    from ai_direction import data as D
    W = W if W is not None else D.load_wide()
    syms = [s for s in (symbols or D.universe()) if s in W["Close"].columns]
    X = build(W, syms)
    df = X.join(labels(W, syms), how="left")
    df = df[df["eligible"]].copy()
    dates = pd.Index(sorted(df.index.get_level_values("Date").unique()))
    df["dpos"] = dates.get_indexer(df.index.get_level_values("Date"))
    return W, syms, df, dates

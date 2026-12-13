"""Production-setup backtest: the EXACT rule the agent follows, run walk-forward over 2019 .. today.

Weekly decision on the last session of each week; the picks are rebuilt from the walk-forward out-of-sample predictions
exactly the way rank.daily builds them (expected return per horizon from the model + trailing drift, each stock's own entry
style / fill probability / hold period from POINT-IN-TIME stock stats, candidates sorted by rank_score = fill probability x
expected return from the entry, do-not-buy and bad-data stocks excluded); then forward.simulate trades them as a 10-slot
book: entry per style (pullback / breakout orders fill only when the day's range reaches them), capped target / stop or the
time exit, 0.1% per side. The comparison lines are an equal-weight universe (all eligible stocks, rebalanced weekly, no
costs) and QQQ buy-and-hold, both close to close. Caveats are printed in report.md (survivorship, no slippage)."""
import json

import numpy as np
import pandas as pd

from rank_agent import config as C
from rank_agent import forward as FW

VARIANTS = {"production": dict(label="Production (live): per-day sort, drop the top 20% by 63-day volatility", key="per_day", vol_col="vol_63", vol_drop=0.20),
            "rank_score": dict(label="Previous production (c5da6b5): fill x return from entry, no volatility filter", key="rank_score", vol_drop=0.0),
            "per_day": dict(label="(a) Same score per hold day", key="per_day"),
            "pd_v63_33": dict(label="(b2) Per day, drop top 33% by 63-day volatility", key="per_day", vol_col="vol_63", vol_drop=0.33),
            "pd_v21_33": dict(label="(c) Per day, drop top 33% by 21-day volatility", key="per_day", vol_col="vol_21", vol_drop=0.33),
            "risk_adj": dict(label="Old risk-adjusted score (per unit of volatility x sqrt h)", key="risk_adj")}


def _curve_stats(v):
    """v: Series of account values indexed by date."""
    r = v.pct_change(fill_method=None).dropna()
    yrs = len(r) / 252
    eq = v / v.iloc[0]
    return {"total": float(eq.iloc[-1] - 1), "cagr": float(eq.iloc[-1] ** (1 / yrs) - 1) if yrs > 0 else np.nan,
            "sharpe": float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan,
            "max_dd": float((eq / eq.cummax() - 1).min()), "days": int(len(v))}


def _yearly(v):
    out = {}
    for y, g in v.groupby(v.index.year):
        prev = v[v.index < g.index[0]]
        base = prev.iloc[-1] if len(prev) else g.iloc[0]
        out[int(y)] = float(g.iloc[-1] / base - 1)
    return out


def universe_curve(px, symbols, rebalance_days, first, last):
    """Equal weight of symbols, rebalanced on rebalance_days (close), compounded daily between rebalances."""
    cl = px["Close"][symbols]
    idx = cl.index[(cl.index >= first) & (cl.index <= last)]
    rb = [d for d in rebalance_days if first <= d <= last]
    if not rb or rb[0] != idx[0]:
        rb = [idx[0]] + rb
    val, out = 1.0, {}
    for k, t0 in enumerate(rb):
        t1 = rb[k + 1] if k + 1 < len(rb) else idx[-1]
        seg = cl.loc[t0:t1]
        ok = seg.columns[(seg.iloc[0].notna() & (seg.iloc[0] > 0)).to_numpy()]
        rel = seg[ok] / seg[ok].iloc[0]
        path = rel.mean(axis=1, skipna=True)
        for d, x in path.items():
            if d != t0 or d not in out:
                out[d] = val * x
        val = out[t1]
    return pd.Series(out).sort_index()


def run(df, oos, W, by_year=None, start=None, say=print):
    """Returns a dict of results (also saved to config.PROD_BACKTEST)."""
    by_year = FW._stats_by_year() if by_year is None else by_year
    px = {k: W[k] for k in ("Open", "High", "Low", "Close")}
    dates = pd.Index(sorted(df.index.get_level_values("Date").unique()))
    start = pd.Timestamp(start or C.WF_FIRST_TEST)
    days = FW.decision_days(dates, start, dates[-1])
    from rank_agent import data as D
    excl = set(D.excluded())
    syms = sorted(set(df.index.get_level_values("Symbol")) - excl)
    res = {"variants": {}, "start": str(start.date()), "end": str(dates[-1].date())}
    curves = {}
    for key, spec in VARIANTS.items():
        label = spec["label"]
        picks = FW.reconstruct_picks(days, df, W, oos, by_year, excl=excl, key=spec["key"], vol_col=spec.get("vol_col", "vol_63"), vol_drop=spec.get("vol_drop", 0.0))
        vals, _, trades = FW.simulate(px=px, start=start, end=dates[-1], picks=picks)
        v = vals.set_index("Date")["Value"]
        tr = pd.DataFrame(trades)
        first_in = pd.Timestamp(tr.loc[tr["filled"], "entry_date"].min())
        v = v[v.index >= first_in - pd.Timedelta(days=1)]
        curves[key] = v
        done = tr[tr.get("ret").notna()] if "ret" in tr else tr.iloc[0:0]
        cash_share = float((vals.set_index("Date")["Cash"] / vals.set_index("Date")["Value"]).loc[v.index].mean())
        st = _curve_stats(v)
        st.update({"label": label, "orders": int(len(tr)), "filled": int(tr["filled"].sum()), "closed": int(len(done)),
                   "win_rate": float((done["ret"] > 0).mean()), "avg_trade": float(done["ret"].mean()),
                   "avg_hold_sessions": float(done["h"].mean()), "invested": 1 - cash_share,
                   "exits": {k: int(n) for k, n in done["reason"].value_counts().items()},
                   "horizon_mix": {int(k): int(n) for k, n in done["h"].value_counts().sort_index().items()},
                   "style_mix": {k: int(n) for k, n in tr["style"].value_counts().items()},
                   "yearly": _yearly(v)})
        # per-trade excess over the equal-weight universe held over the same window (entry open -> exit close)
        ex = []
        for t in done.itertuples(index=False):
            e0, e1 = pd.Timestamp(t.entry_date), pd.Timestamp(t.exit_date)
            o0, c1 = px["Open"].loc[e0, syms], px["Close"].loc[e1, syms]
            u = (c1 / o0 - 1).dropna()
            ex.append(t.ret - (float(u.mean()) - C.ROUND_TRIP))
        st["avg_excess_vs_universe"] = float(np.mean(ex)) if ex else np.nan
        st["share_beating_universe"] = float(np.mean(np.array(ex) > 0)) if ex else np.nan
        res["variants"][key] = st
        if key == "production":
            res["trades"] = tr
    v0 = curves["production"]
    uni = universe_curve(px, syms, days, v0.index[0], v0.index[-1])
    q = px["Close"]["QQQ"]
    q = q[(q.index >= v0.index[0]) & (q.index <= v0.index[-1])]
    res["universe"] = {**_curve_stats(uni), "yearly": _yearly(uni)}
    res["QQQ"] = {**_curve_stats(q), "yearly": _yearly(q)}
    res["period"] = [str(v0.index[0].date()), str(v0.index[-1].date())]
    out = {k: v for k, v in res.items() if k != "trades"}
    C.PROD_BACKTEST.write_text(json.dumps(out, indent=1, default=str))
    res["trades"] = res["trades"]
    return res


"""Walk-forward backtest report (rank_agent/data/report.md): top-10 basket vs equal-weight universe vs QQQ per horizon,
win rate by decile, calibration, IC, per-year results and the strategy-signal table. All returns net of 0.1%/side."""
import numpy as np
import pandas as pd

from rank_agent import config as C
from rank_agent import features as F
from rank_agent import model as Mdl


def _stats(r, h):
    r = pd.Series(r).dropna()
    if r.empty:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) * h / 252
    return {"periods": len(r), "total": eq.iloc[-1] - 1, "cagr": eq.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan,
            "sharpe": r.mean() / r.std() * np.sqrt(252 / h) if r.std() > 0 else np.nan,
            "max_dd": (eq / eq.cummax() - 1).min(), "avg": r.mean(), "hit": (r > 0).mean()}


def baskets(d, W, h, offset=0):
    """Non-overlapping h-day periods: top-10 by predicted excess, all eligible (equal weight), QQQ; entry next open."""
    d = d[d[f"ret_{h}"].notna()]
    days = sorted(d["dpos"].unique())[offset::h]
    sub = d[d["dpos"].isin(days)]
    top = sub.sort_values(f"pred_ex_{h}", ascending=False).groupby("dpos").head(C.TOP_N).groupby("dpos")[f"ret_{h}"].mean()
    uni = sub.groupby("dpos")[f"ret_{h}"].mean()
    dt = sub.reset_index().groupby("dpos")["Date"].first()
    o, c = W["Open"]["QQQ"], W["Close"]["QQQ"]
    idx = W["Close"].index
    q = []
    for p in uni.index:
        k = idx.get_loc(dt[p])
        q.append(c.iloc[k + h] / o.iloc[k + 1] - 1 - C.ROUND_TRIP if k + h < len(idx) else np.nan)
    out = pd.DataFrame({"Date": dt, "top10": top, "universe": uni, "QQQ": q}).set_index("Date")
    return out


def pct(x, nd=1):
    return "n/a" if x is None or pd.isna(x) else f"{x * 100:.{nd}f}%"


def production_section(prod):
    """Markdown lines for the production-setup backtest (backtest.run result)."""
    v = prod["variants"]
    p = v["production"]
    u, q = prod["universe"], prod["QQQ"]
    L = ["## Production setup (exactly what the agent does), walk-forward", "",
         f"{prod['period'][0]} .. {prod['period'][1]}. Weekly decision (last session of the week); candidates = the top 10 by rank "
         "score (fill probability x expected return from the pick's own entry, per hold day; the most volatile 20% of that day's stocks by 63-day volatility are ranked last); 10-slot paper book, slot = 1/10 of the account, a "
         "free slot buys the next candidate not already held; entry per the stock's own style (pullback / breakout orders fill only "
         "when the day's range reaches them, else skipped); exit at its hold period (5/10/15/20 sessions) or its capped target / "
         "stop; 0.1% per side. Entry styles, hold periods and fill rates come from point-in-time stock stats (each year uses only "
         "results settled before it). Universe and QQQ lines: close to close, weekly equal-weight rebalance for the universe, no costs.", "",
         "| Strategy | CAGR | Sharpe | Max drawdown | Total | Closed trades | Win rate | Avg trade | Avg hold | Invested | Avg trade vs universe |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in v.items():
        name = "**" + s["label"] + "**" if k == "production" else s["label"]
        L.append(f"| {name} | {pct(s['cagr'])} | {s['sharpe']:.2f} | {pct(s['max_dd'])} | {pct(s['total'], 0)} | {s['closed']} | "
                 f"{pct(s['win_rate'], 0)} | {pct(s['avg_trade'], 2)} | {s['avg_hold_sessions']:.1f}d | {pct(s['invested'], 0)} | "
                 f"{pct(s['avg_excess_vs_universe'], 2)} ({pct(s['share_beating_universe'], 0)} beat it) |")
    for nm, s in (("Equal-weight universe (weekly rebalance)", u), ("QQQ buy and hold", q)):
        L.append(f"| {nm} | {pct(s['cagr'])} | {s['sharpe']:.2f} | {pct(s['max_dd'])} | {pct(s['total'], 0)} | | | | | | |")
    years = sorted(p["yearly"])
    L += ["", "### Yearly return", "", "| Year | Production | Old risk-adj sort | Universe | QQQ |", "|---|---|---|---|---|"]
    for y in years:
        L.append(f"| {y} | {pct(p['yearly'][y])} | {pct(v['risk_adj']['yearly'].get(y))} | {pct(u['yearly'].get(y))} | {pct(q['yearly'].get(y))} |")
    ex = ", ".join(f"{k} {n}" for k, n in p["exits"].items())
    hz = ", ".join(f"{C.HORIZON_NAMES[int(k)]} {n}" for k, n in p["horizon_mix"].items())
    sm_ = ", ".join(f"{k} {n}" for k, n in p["style_mix"].items())
    L += ["", f"Closed trades by exit: {ex}. By hold period: {hz}. Orders by entry style: {sm_}; {p['filled']} of {p['orders']} orders filled.", ""]
    edge = p["cagr"] - u["cagr"]
    if p["sharpe"] > u["sharpe"] + 0.15 and edge > 0.02:
        verdict = (f"Production beat the equal-weight universe by {pct(edge)} a year with a higher Sharpe ({p['sharpe']:.2f} vs {u['sharpe']:.2f}).")
    elif edge > 0.02:
        verdict = (f"Production earned {pct(edge)} a year more than the equal-weight universe but with a similar or worse Sharpe "
                   f"({p['sharpe']:.2f} vs {u['sharpe']:.2f}) and a deeper drawdown ({pct(p['max_dd'], 0)} vs {pct(u['max_dd'], 0)}): "
                   "the extra return comes mostly from holding riskier, more volatile stocks, not from a clear edge per unit of risk.")
    else:
        verdict = (f"No edge: production earned {pct(p['cagr'])} against {pct(u['cagr'])} for the equal-weight universe "
                   f"(Sharpe {p['sharpe']:.2f} vs {u['sharpe']:.2f}; max drawdown {pct(p['max_dd'], 0)} vs {pct(u['max_dd'], 0)}).")
    L += ["**Honest read:** " + verdict + " The rank IC is about 0.01 at every horizon, so the model's stock selection is weak; "
          "the spread between years is large (see the table), and a single 8-year path is one sample. Treat the list as research.", ""]
    return L


def write_report(df, oos, W, df_full=None):
    d = df.join(oos, how="inner")
    L = ["# AI ranking agent: walk-forward backtest", "",
         f"Data: {d.index.get_level_values('Date').min().date()} .. {d.index.get_level_values('Date').max().date()} out of sample "
         f"(training from {df.index.get_level_values('Date').min().date()}), {d.index.get_level_values('Symbol').nunique()} symbols, "
         f"{len(d):,} stock-days. Expanding window, retrained every {C.WF_STEP} sessions, purge gap h+1 sessions (never less than the hold period). "
         f"Entry next open, exit close after h sessions, cost {C.COST_SIDE * 100:.1f}% per side (QQQ too).", ""]
    try:
        from rank_agent import backtest as BT
        prod = BT.run(df, oos, W)
        L += production_section(prod)
    except Exception as e:                                   # the per-horizon tables below still get written
        import traceback
        traceback.print_exc()
        L += [f"(production-setup backtest failed: {type(e).__name__}: {e})", ""]
    L += ["## Per hold period: top 10 by predicted excess return (non-overlapping periods; model quality, not the production rule)", "",
          "| Horizon | Strategy | Periods | Total | CAGR | Sharpe | Max DD | Avg/period | Win periods |", "|---|---|---|---|---|---|---|---|---|"]
    summary = {}
    for h in C.HORIZONS:
        B = baskets(d, W, h)
        for col in ("top10", "universe", "QQQ"):
            s = _stats(B[col], h)
            summary[(h, col)] = s
            L.append(f"| {C.HORIZON_NAMES[h]} | {col} | {s.get('periods')} | {pct(s.get('total'), 0)} | {pct(s.get('cagr'))} | "
                     f"{s.get('sharpe', np.nan):.2f} | {pct(s.get('max_dd'))} | {pct(s.get('avg'), 2)} | {pct(s.get('hit'), 0)} |")
        beat = (B["top10"] > B["universe"]).mean()
        L.append(f"| {C.HORIZON_NAMES[h]} | top10 beat universe in | {pct(beat, 0)} of periods | | | | | | |")
        offs = [_stats(baskets(d, W, h, o)["top10"], h).get("cagr", np.nan) for o in range(h)]
        L.append(f"| {C.HORIZON_NAMES[h]} | top10 CAGR over all {h} start offsets | min {pct(np.nanmin(offs))} | avg {pct(np.nanmean(offs))} | max {pct(np.nanmax(offs))} | | | | |")
    L += ["", "## Per horizon: IC and win-probability quality (all OOS stock-days)", "",
          "| Horizon | n | IC (rank corr) | IC t* | Top-10 avg | Universe avg | Top-10 win | Brier | Avg win prob | Base win rate |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for h in C.HORIZONS:
        m = Mdl.eval_frame(d, h)
        L.append(f"| {C.HORIZON_NAMES[h]} | {m['n']:,} | {m['ic']:+.4f} | {m['ic_t']} | {pct(m['top10_ret'], 2)} | {pct(m['univ_ret'], 2)} | "
                 f"{pct(m['top10_hit'])} | {m['brier']:.4f} | {pct(m['avg_win_prob'])} | {pct(m['base_win'])} |")
    L.append("\n*t adjusted for overlapping h-day outcomes (divides the sample by h).")
    for h in (C.HORIZONS[0], C.HORIZONS[-1]):
        L += ["", f"## Win rate by predicted decile ({C.HORIZON_NAMES[h]}; decile 10 = best)", "",
              "| Decile | n | Win rate | Avg net return | Avg excess |", "|---|---|---|---|---|"]
        x = d[d[f"ret_{h}"].notna()].copy()
        x["dec"] = x.groupby("dpos")[f"pred_ex_{h}"].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False) + 1)
        for k, g in x.groupby("dec"):
            L.append(f"| {int(k)} | {len(g):,} | {pct((g[f'ret_{h}'] > 0).mean())} | {pct(g[f'ret_{h}'].mean(), 2)} | {pct(g[f'ex_{h}'].mean(), 2)} |")
    L += ["", "## Calibration (predicted win probability vs realized)", "", "| Horizon | Bin | n | Predicted | Realized |", "|---|---|---|---|---|"]
    for h in C.HORIZONS:
        x = d[d[f"ret_{h}"].notna()]
        b = pd.cut(x[f"win_prob_{h}"], [0, 0.4, 0.45, 0.5, 0.55, 0.6, 1])
        for k, g in x.groupby(b, observed=True):
            L.append(f"| {C.HORIZON_NAMES[h]} | {k} | {len(g):,} | {pct(g[f'win_prob_{h}'].mean())} | {pct(g[f'win_{h}'].mean())} |")
    L += ["", f"## {C.HORIZON_NAMES[5]} top-10 (by predicted excess) vs universe by year", "", "| Year | Top-10 | Universe | QQQ |", "|---|---|---|---|"]
    B = baskets(d, W, 5)
    for y, g in B.groupby(B.index.year):
        L.append(f"| {y} | {pct((1 + g['top10']).prod() - 1)} | {pct((1 + g['universe']).prod() - 1)} | {pct((1 + g['QQQ']).prod() - 1)} |")
    L += ["", "## Strategy entry signals, out of sample (weekly hold), alone vs with the model agreeing (predicted excess > 0)", "",
          "| Signal | n | Win | Avg net | n (model +) | Win (model +) | Avg net (model +) |", "|---|---|---|---|---|---|---|"]
    x = d[d["ret_5"].notna()]
    for sig, name in F.SIGNALS.items():
        if sig not in x:
            continue
        a = x[x[sig] > 0.5]
        b = a[a["pred_ex_5"] > 0]
        L.append(f"| {name} | {len(a):,} | {pct((a['ret_5'] > 0).mean())} | {pct(a['ret_5'].mean(), 2)} | {len(b):,} | "
                 f"{pct((b['ret_5'] > 0).mean())} | {pct(b['ret_5'].mean(), 2)} |")
    L += ["", f"All stock-days (weekly): win {pct((x['ret_5'] > 0).mean())}, avg net {pct(x['ret_5'].mean(), 2)}.", ""]
    if C.STOCK_STATS.exists():
        st = pd.read_csv(C.STOCK_STATS)
        L += ["## Best entry/exit style (stocks x horizons with >= 30 model-positive OOS trades)", ""]
        v = st[st["style_n"] >= 30]
        L.append(v.groupby(["entry_style", "exit_style"]).size().rename("stock-horizons").to_frame().to_markdown())
    w = {h: summary[(h, "top10")].get("cagr", np.nan) - summary[(h, "universe")].get("cagr", np.nan) for h in C.HORIZONS}
    L += ["", "## Candid read", "",
          "Top-10 CAGR minus universe CAGR by horizon: " + ", ".join(f"{C.HORIZON_NAMES[h]} {pct(v)}" for h, v in w.items()) + ".",
          "Caveats: the universe is today's symbol list (survivorship bias flatters every line, including the universe), "
          "fundamentals cover only late 2021 onward and earnings dates only late 2024 onward, sentiment is not used "
          "(history starts Sep 2026), fills assume the next open with 0.1%/side cost and no slippage beyond that."]
    C.REPORT.write_text("\n".join(L) + "\n")
    return summary


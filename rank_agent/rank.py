"""Daily ranking: score every eligible tradable stock with the current model, pick each stock's best holding period,
suggest an entry and an exit, explain the top reasons, write rankings/YYYY-MM-DD.csv (date = last bar) and journal it."""
import numpy as np
import pandas as pd

from rank_agent import config as C
from rank_agent import features as F
from rank_agent import model as Mdl
from rank_agent import outcomes as O
from rank_agent.log import log
import backtest_engine as be  # noqa: E402  next_sessions (NYSE calendar)

WORDS = {
    "rs_short": "short-term relative strength", "rs_long": "longer-term relative strength", "rs_short_rank": "RS rank",
    "mom_1": "yesterday's move", "mom_5": "1-week return", "mom_10": "2-week return", "mom_21": "1-month return",
    "mom_63": "3-month return", "mom_126": "6-month return", "mom_252": "1-year return", "stretch_10": "stretch vs 10-day avg",
    "dist_ma50": "distance from 50-day avg", "dist_ma200": "distance from 200-day avg", "ma50_vs_ma200": "50 vs 200-day trend",
    "rsi_14": "RSI", "vol_21": "1-month volatility", "vol_63": "3-month volatility", "vol_ratio": "volatility trend",
    "atr_pct": "daily range (ATR)", "off_high_252": "distance from 52-week high", "off_low_252": "rise from 52-week low",
    "vol_surge": "volume surge", "macd_hist": "MACD momentum", "bb_pos": "Bollinger position", "gap_1": "opening gap",
    "mom_21_rank": "1-month return rank", "sector_rel_21": "sector vs S&P (1 month)", "qqq_above_200": "QQQ above 200-day",
    "qqq_ret_21": "QQQ 1-month trend", "qqq_vol_21": "market volatility", "spy_ret_5": "S&P 1-week move",
    "breadth_200": "market breadth", "univ_ret_21": "universe 1-month trend", "f_net_margin_rk": "net margin rank",
    "f_rev_growth_rk": "revenue growth rank", "f_earn_yield_rk": "earnings yield (valuation) rank", "f_roe_rk": "ROE rank",
    "f_de": "debt/equity", "days_since_earn": "days since earnings", "earn_within_5": "earnings within 5 days",
}
WORDS.update(F.SIGNALS)
PCT = {k for k in WORDS if k.startswith(("mom_", "stretch", "dist_", "off_", "gap", "sector_rel", "qqq_ret", "spy_ret", "univ_ret", "vol_2", "vol_6", "atr", "macd", "ma50"))}


def _fmt(f, v):
    if pd.isna(v):
        return "n/a"
    if f.startswith("sig_") or f in ("qqq_above_200", "earn_within_5"):
        return "yes" if v >= 0.5 else "no"
    if f.endswith("_rk") or f in ("breadth_200", "mom_21_rank"):
        return f"{v * 100:.0f} pctile"
    if f in PCT:
        return f"{v * 100:+.1f}%"
    return f"{v:.1f}"


def reasons(reg, feats, X, k=3):
    """Top-k feature contributions per row: prediction minus prediction with that feature set to the day's median."""
    A = X[feats].to_numpy(np.float32)
    base = reg.predict(A)
    med = np.nanmedian(A, axis=0)
    contrib = np.zeros_like(A)
    for j in range(A.shape[1]):
        B = A.copy()
        B[:, j] = med[j]
        contrib[:, j] = base - reg.predict(B)
    out = []
    for i in range(len(A)):
        order = np.argsort(-np.abs(contrib[i]))[:k]
        out.append("; ".join(f"{'+' if contrib[i, j] > 0 else '-'} {WORDS.get(feats[j], feats[j])} {_fmt(feats[j], A[i, j])}"
                             for j in order if abs(contrib[i, j]) > 1e-6))
    return out


def best_horizon(row, stats):
    """Best horizon by expected net return per day among horizons where this stock's OOS record (model positive) made
    money with >= MIN_STOCK_SAMPLES samples; otherwise among all horizons (flagged)."""
    ok = []
    for h in C.HORIZONS:
        s = stats.get((row.name, h))
        if s is not None and s["n_pos"] >= C.MIN_STOCK_SAMPLES and s["ret_pos"] > 0:
            ok.append(h)
    pool = ok or list(C.HORIZONS)
    h = max(pool, key=lambda hh: row[f"exp_ret_{hh}"] / hh)
    return h, bool(ok)


def daily(as_of=None, write=True, W=None, fund=None, earn=None, entry=None, bundle=None, quiet=False, symbols=None):
    say = (lambda *a: None) if quiet else print
    if bundle is None:
        entry, bundle = Mdl.load_current()
    if bundle is None:
        raise RuntimeError("no trained model: run  python -m rank_agent train")
    W, syms, df, dates = Mdl.load_dataset(W, fund, earn, symbols=symbols)
    d = pd.Timestamp(as_of) if as_of else dates[-1]
    pos = int(dates.get_loc(d))
    X = df[df["dpos"] == pos].droplevel("Date")
    feats, models = bundle["features"], bundle["models"]
    P = Mdl.calibrate(Mdl.predict(models, feats, X))   # isotonic: win_prob = realized OOS win rate at that raw score
    for h in C.HORIZONS:
        P[f"exp_ret_{h}"] = P[f"pred_ex_{h}"] + Mdl.drift(df, pos, h)
    st = {}
    if C.STOCK_STATS.exists():
        s = pd.read_csv(C.STOCK_STATS)
        st = {(r.Symbol, int(r.horizon)): r._asdict() for r in s.itertuples(index=False)}
    rows = []
    for sym, r in P.iterrows():
        h, qualified = best_horizon(r, st)
        x = X.loc[sym]
        s = st.get((sym, h), {})
        en, ex = s.get("entry_style", "market"), s.get("exit_style", "time")
        if not isinstance(en, str):
            en, ex = "market", "time"
        close, atr = float(x["close"]), float(x["atr"])
        high = float(W["High"].loc[d, sym])
        entry_px = {"market": close, "pullback": close - C.PULLBACK_ATR * atr, "breakout": high}[en]
        atrp = atr / close
        er, wp = float(r[f"exp_ret_{h}"]), float(r[f"win_prob_{h}"])
        n_pos, hit = s.get("n_pos", 0) or 0, s.get("hit_pos", np.nan)
        if wp >= 0.55 and qualified and n_pos >= 100 and (hit or 0) >= 0.55:
            conf = "High"
        elif wp < 0.5 or not qualified:
            conf = "Low"
        else:
            conf = "Medium"
        rows.append({"symbol": sym, "best_horizon": h, "horizon_name": C.HORIZON_NAMES[h], "win_prob": round(wp, 4),
                     "expected_return": round(er, 5), "risk_adj_score": er / (max(float(x["vol_21"]), 0.01) * np.sqrt(h)),   # 1%/day vol floor: pinned (deal) stocks do not top the list
                     "close": round(close, 2), "entry_style": en, "entry_price": round(entry_px, 2),
                     "exit_style": ex, "target": round(entry_px * (1 + C.TARGET_ATR * atrp * np.sqrt(h)), 2),
                     "stop": round(entry_px * (1 - C.STOP_ATR * atrp * np.sqrt(h)), 2), "exit_after_sessions": h,
                     "confidence": conf, "stock_oos_hit": None if pd.isna(hit) else round(float(hit), 3),
                     "stock_oos_n": int(n_pos), **{f"exp_ret_{hh}": round(float(r[f"exp_ret_{hh}"]), 5) for hh in C.HORIZONS},
                     **{f"win_prob_{hh}": round(float(r[f"win_prob_{hh}"]), 4) for hh in C.HORIZONS}})
    R = pd.DataFrame(rows).set_index("symbol")
    R["top_reasons"] = pd.Series(
        {sym: txt for h in C.HORIZONS for sym, txt in
         zip(R.index[R["best_horizon"] == h], reasons(models[h][0], feats, X.loc[R.index[R["best_horizon"] == h]]) if (R["best_horizon"] == h).any() else [])})
    try:
        import sector_mapping as sm
        R["do_not_buy"] = R.index.isin(sm.do_not_buy)
    except Exception:
        R["do_not_buy"] = False
    R = R.sort_values(["risk_adj_score", "expected_return"], ascending=False)
    R.insert(0, "rank", np.arange(1, len(R) + 1))
    R["risk_adj_score"] = R["risk_adj_score"].round(3)
    R = R.reset_index()
    R.insert(1, "as_of", str(d.date()))
    R["model_id"] = entry["id"] if entry else ""
    nxt = be.next_sessions(d, 10 + 1)
    R["entry_date"] = str(nxt[0].date())                                   # next trading session (buy day)
    R["sell_date"] = [str(nxt[int(h) - 1].date()) for h in R["best_horizon"]]   # close of session entry + h - 1
    if write:
        C.RANKINGS_DIR.mkdir(parents=True, exist_ok=True)
        path = C.RANKINGS_DIR / f"{d.date()}.csv"
        prev = sorted(p for p in C.RANKINGS_DIR.glob("*.csv") if p.stem < str(d.date()))
        R.to_csv(path, index=False)
        from rank_agent import journal
        journal.record(R)
        if prev:
            old = pd.read_csv(prev[-1]).set_index("symbol")["best_horizon"]
            new = R.set_index("symbol")["best_horizon"]
            both = old.index.intersection(new.index)
            ch = {s: [int(old[s]), int(new[s])] for s in both if int(old[s]) != int(new[s])}
            if ch:
                log("horizon_changes", f"{len(ch)} stocks changed best hold period vs {prev[-1].stem}", changes=ch)
        top = ", ".join(R["symbol"].head(5))
        log("ranked", f"Ranked {len(R)} stocks as of {d.date()} (top 5: {top})", model_id=R["model_id"].iloc[0],
            horizon_mix={C.HORIZON_NAMES[int(k)]: int(v) for k, v in R["best_horizon"].value_counts().items()})
        say(f"wrote {path}")
    return R


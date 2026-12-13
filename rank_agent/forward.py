"""AI Rank Agent as a paper forward-test line (forward_test.STRATEGIES entry "AI Rank Agent").

Weekly, on the last session of each week (Friday close, like the live decision): take the agent's top 10 ranked stocks
(do-not-buy and bad-data stocks are already excluded from its ranking), equal weight. Each pick is bought at the NEXT
session's open and sold at the close of its best hold period (entry + h - 1 sessions), or earlier at its target / stop
when its exit style is target_stop (checked on daily highs/lows; a gap through the level fills at the open; if both are
touched on one day the stop is assumed first). Paper only: reads rank_agent/data and bars_daily, writes only the
forward-test tables through forward_test.update_strategies. Never places orders.

History before the agent's first saved ranking is a reconstruction: the picks are rebuilt from the walk-forward
out-of-sample predictions (rank_agent/data/oos_predictions.parquet), which never saw their own future."""
import numpy as np
import pandas as pd

from rank_agent import config as C
from rank_agent import outcomes as O

NAME = "AI Rank Agent"
COST = C.COST_SIDE


def _rankings():
    """{decision date: DataFrame(symbol, rank, best_horizon, entry_style, exit_style)} from saved ranking files."""
    out = {}
    for p in sorted(C.RANKINGS_DIR.glob("*.csv")):
        r = pd.read_csv(p)
        out[pd.Timestamp(p.stem)] = r
    return out


def _reconstructed(start, end):
    """Weekly picks rebuilt from walk-forward OOS predictions for decision days without a saved ranking."""
    if not C.OOS_PRED.exists():
        return {}
    from rank_agent import model as Mdl
    W, syms, df, dates = Mdl.load_dataset()
    oos = pd.read_parquet(C.OOS_PRED)
    d = df.join(oos, how="inner")
    stats = pd.read_csv(C.STOCK_STATS) if C.STOCK_STATS.exists() else pd.DataFrame()
    st = {(r.Symbol, int(r.horizon)): r for r in stats.itertuples(index=False)} if len(stats) else {}
    excl = set(D_excluded())
    out = {}
    dd = [x for x in dates if pd.Timestamp(start) - pd.Timedelta(days=7) <= x <= pd.Timestamp(end)]
    wk = pd.Series(dd, index=dd).groupby(pd.DatetimeIndex(dd).to_period("W")).max().tolist()
    for day in wk:
        x = d.xs(day, level="Date", drop_level=False)
        if x.empty:
            continue
        rows = []
        for (dt, s), r in x.iterrows():
            if s in excl:
                continue
            best = None
            for h in C.HORIZONS:
                ok = (s, h) in st and st[(s, h)].n_pos >= C.MIN_STOCK_SAMPLES and st[(s, h)].ret_pos > 0
                er = r[f"pred_ex_{h}"] + Mdl.drift(df, int(r["dpos"]), h)
                sc = er / (max(float(r["vol_21"]), 0.01) * np.sqrt(h))
                key = (ok, sc)
                if best is None or key > best[0]:
                    best = (key, h, er)
            (_, h, er) = best
            sc = er / (max(float(r["vol_21"]), 0.01) * np.sqrt(h))
            ss = st.get((s, h))
            rows.append({"symbol": s, "score": sc, "best_horizon": h, "close": float(r["close"]), "atr": float(r["atr_r"]),
                         "entry_style": ss.entry_style if ss is not None else "market",
                         "exit_style": ss.exit_style if ss is not None else "time"})
        rr = pd.DataFrame(rows).sort_values("score", ascending=False).head(10).reset_index(drop=True)
        rr["rank"] = np.arange(1, len(rr) + 1)
        rr["high"] = [float(W["High"].loc[day, s]) for s in rr["symbol"]]
        out[pd.Timestamp(day)] = rr
    return out


def D_excluded():
    from rank_agent import data as D
    return D.excluded()


def weekly_picks(start, end):
    saved = _rankings()
    picks = _reconstructed(start, end)
    src = {k: "reconstructed" for k in picks}
    for k, v in saved.items():
        picks[k] = v
        src[k] = "saved ranking"
    return picks, src


def simulate(bars, start, end=None):
    """bars: long bars (Symbol, Date, Open, High, Low, Close). Returns (values DataFrame[Date, Value, Cash],
    holdings list of dicts, trades list). Values are marked at each close."""
    b = bars.copy()
    b["Date"] = pd.to_datetime(b["Date"])
    px = {c: b.pivot_table(index="Date", columns="Symbol", values=c, aggfunc="last").sort_index() for c in ("Open", "High", "Low", "Close")}
    days = px["Close"].index
    start = pd.Timestamp(start)
    end = pd.Timestamp(end) if end is not None else days[-1]
    picks, src = weekly_picks(start, end)
    sim_days = days[(days >= start) & (days <= end)]
    if not len(sim_days):
        return pd.DataFrame(columns=["Date", "Value", "Cash"]), [], []
    # cohorts: decided on day t (a pick day), bought at open of t+1
    decisions = {}
    for t, r in picks.items():
        if t < sim_days[0] - pd.Timedelta(days=7) or t > end:
            continue
        nxt = days[days > t]
        if len(nxt):
            decisions.setdefault(nxt[0], []).append((t, r))
    cash, value0 = C_START, C_START
    pos = {}          # id -> dict
    values, holds, trades = [], [], []
    last_close = {}
    for d in sim_days:
        O_, H_, L_, Cl_ = (px[k].loc[d] for k in ("Open", "High", "Low", "Close"))
        # 1) exits at the open: gaps through stop/target from earlier? handled intraday; time exits happen at close
        # 2) entries at the open
        for t, r in decisions.get(d, []):
            equity = cash + sum(p["shares"] * last_close.get(p["sym"], p["entry"]) for p in pos.values())
            n = max(len(r), 1)
            alloc = min(equity / 10.0, cash / n) if n else 0
            for row in r.head(10).itertuples(index=False):
                s = row.symbol
                o = O_.get(s, np.nan)
                if not np.isfinite(o) or alloc <= 0:
                    continue
                h = int(row.best_horizon)
                i0 = days.get_loc(d)
                exit_i = i0 + h - 1
                atr = float(getattr(row, "atr", np.nan)) if hasattr(row, "atr") else np.nan
                if not np.isfinite(atr):
                    atr = _atr(px, s, t)
                fill = o                                   # enter at the next session open
                ref = float(getattr(row, "close", o))
                spend = min(alloc, cash)
                shares = spend / (fill * (1 + COST))
                cash -= shares * fill * (1 + COST)
                atrp = atr / ref if ref > 0 else 0.02
                tp_, sp_ = O.band_pcts(atrp, h)               # same capped robust-ATR levels as rank.py / the style simulation
                pid = f"{t.date()}:{s}"
                pos[pid] = {"sym": s, "shares": shares, "entry": fill, "cost": shares * fill * (1 + COST), "exit_i": exit_i,
                            "target": fill * (1 + tp_), "stop": fill * (1 - sp_),
                            "exit_style": getattr(row, "exit_style", "time"), "decided": t, "h": h, "source": src.get(t)}
                trades.append({"decided": str(t.date()), "symbol": s, "entry_date": str(d.date()), "entry": fill, "h": h})
        # 3) intraday target / stop, then time exit at the close
        i = days.get_loc(d)
        for pid in list(pos):
            p = pos[pid]
            s = p["sym"]
            o, hi_, lo_, c = O_.get(s, np.nan), H_.get(s, np.nan), L_.get(s, np.nan), Cl_.get(s, np.nan)
            sell = None
            if p["exit_style"] == "target_stop" and np.isfinite(hi_) and np.isfinite(lo_):
                if lo_ <= p["stop"]:
                    sell = min(o, p["stop"]) if np.isfinite(o) else p["stop"]
                elif hi_ >= p["target"]:
                    sell = max(o, p["target"]) if np.isfinite(o) else p["target"]
            if sell is None and i >= p["exit_i"] and np.isfinite(c):
                sell = c
            if sell is not None:
                cash += p["shares"] * sell * (1 - COST)
                p["exit"] = sell
                del pos[pid]
        for s, c in Cl_.items():
            if np.isfinite(c):
                last_close[s] = c
        val = cash + sum(p["shares"] * last_close.get(p["sym"], p["entry"]) for p in pos.values())
        values.append({"Date": d, "Value": val, "Cash": cash})
        agg = {}
        for p in pos.values():
            a = agg.setdefault(p["sym"], {"shares": 0.0, "cost": 0.0})
            a["shares"] += p["shares"]
            a["cost"] += p["cost"]
        for s, a in agg.items():
            pr = last_close.get(s, np.nan)
            holds.append({"Date": d, "Strategy": NAME, "Symbol": s, "Weight": a["shares"] * pr / val if val else 0.0,
                          "Shares": a["shares"], "Price": pr, "Cost": a["cost"], "PnL_$": a["shares"] * pr - a["cost"]})
    return pd.DataFrame(values), holds, trades


def _atr(px, s, t, n=14):
    if s not in px["Close"].columns:
        return 0.02 * float(px["Close"].loc[:t].iloc[-1].mean())
    h, l, c = px["High"][s].loc[:t], px["Low"][s].loc[:t], px["Close"][s].loc[:t]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    v = tr.rolling(C.ATR_WINDOW).median().iloc[-1]       # robust ATR, same as the ranking
    return float(v) if np.isfinite(v) else float(c.iloc[-1]) * 0.02


C_START = 185_000.0


def line_rows(bars, start, todo_days):
    """Rows for forward_test.update_strategies: strategy rows and holdings rows for the days in todo_days."""
    vals, holds, _ = simulate(bars, start)
    keep = set(pd.Timestamp(x) for x in todo_days)
    rows = [{"Date": r.Date, "Strategy": NAME, "Value": float(r.Value), "Cash": float(r.Cash)}
            for r in vals.itertuples(index=False) if r.Date in keep]
    hrows = [h for h in holds if h["Date"] in keep]
    return rows, hrows


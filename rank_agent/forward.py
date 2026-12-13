"""AI Rank Agent as a paper forward-test line (forward_test.STRATEGIES entry "AI Rank Agent").

A 10-slot paper book. Every week, on the last session of the week (Friday close, like the live decision), the agent's top 10
ranked stocks (rank = fill probability x expected return from the pick's own entry price; do-not-buy and bad-data stocks are
already excluded) are the candidates. Each slot is 1/10 of the account: the candidates are walked in rank order, a stock that
is already held is skipped, and each free slot buys while cash lasts (at least half a slot of cash is needed). Entry follows
the stock's own entry style on the next session: next open, a pullback limit (fills only if the day's Low reaches the limit,
at the open when that is lower), or a breakout stop (fills only if the day's High reaches it, at the open when that is
higher); an order that does not fill is skipped and its cash stays free. Each position is sold at the close of its best hold
period (5, 10, 15 or 20 sessions: entry + h - 1), or earlier at its capped target / stop when its exit style is target_stop
(daily highs / lows; a gap through a level fills at the open; if both are touched on one day the stop is assumed first).
Cost 0.1% per side. Paper only: reads rank_agent/data and bars_daily, writes only the forward-test tables through
forward_test.update_strategies. Never places orders.

History before the agent's first saved ranking is a reconstruction: the picks are rebuilt from the walk-forward out-of-sample
predictions (rank_agent/data/oos_predictions.parquet) with point-in-time stock stats (stock_stats_pit.csv: each year uses only
results settled before that year), so the picks never saw their own future. The same engine runs the production backtest
(rank_agent/backtest.py)."""
import numpy as np
import pandas as pd

from rank_agent import config as C
from rank_agent import outcomes as O

NAME = "AI Rank Agent"
COST = C.COST_SIDE
SLOTS = 10
MIN_SLOT_FRACTION = 0.5          # a free slot buys only when cash covers at least half a slot
C_START = 185_000.0


def _rankings():
    """{decision date: DataFrame} from saved ranking files made for the CURRENT hold periods (older files are ignored)."""
    out = {}
    for p in sorted(C.RANKINGS_DIR.glob("*.csv")):
        r = pd.read_csv(p)
        if "best_horizon" in r and set(r["best_horizon"].astype(int)) <= set(C.HORIZONS):
            out[pd.Timestamp(p.stem)] = r
    return out


def _stats_by_year(path=None):
    """{year: {(symbol, horizon): row}} from the point-in-time stats; a year with no block uses the latest earlier block, a year
    before the first block gets {} (no history yet: market entries, every horizon allowed)."""
    path = path or C.STOCK_STATS_PIT
    if not path.exists():
        return {}
    s = pd.read_csv(path)
    if s.empty:
        return {}
    return {int(y): {(r.Symbol, int(r.horizon)): r._asdict() for r in g.itertuples(index=False)} for y, g in s.groupby("Year")}


def _stats_for(by_year, year):
    ys = [y for y in by_year if y <= year]
    return by_year[max(ys)] if ys else {}


def reconstruct_picks(days, df, W, oos, by_year, excl=(), key=None, top=10, vol_col=None, vol_drop=None):
    """Top-10 candidates for each decision day in days, rebuilt from out-of-sample predictions exactly the way rank.daily builds
    them (expected return per horizon = predicted excess + trailing universe drift; entry plan and best horizon from
    rank.entry_plan / rank.best_horizon with the stats known at that time; sorted by rank_score).
    key: "rank_score" (fill x return from entry), "per_day" (rank_score / hold days) or "risk_adj" (the old per-volatility score).
    vol_drop: drop the most volatile fraction of that day's stocks (by vol_col, measured on that day only) before taking the top."""
    from rank_agent import model as Mdl
    from rank_agent import rank as R
    key = key or ("per_day" if C.RANK_PER_DAY else "rank_score")
    vol_col = vol_col or C.VOL_EXCLUDE_COL
    vol_drop = C.VOL_EXCLUDE_FRAC if vol_drop is None else vol_drop
    d = df.join(oos, how="inner")
    drift = {h: Mdl.drift_series(df, h) for h in C.HORIZONS}
    out = {}
    for day in days:
        try:
            x = d.xs(day, level="Date", drop_level=True)
        except KeyError:
            continue
        if x.empty:
            continue
        st = _stats_for(by_year, pd.Timestamp(day).year)
        hi = W["High"].loc[day]
        rows = []
        for s, r in x.iterrows():
            if s in excl:
                continue
            close, atr = float(r["close"]), float(r["atr_r"])
            if not (np.isfinite(close) and np.isfinite(atr)):
                continue
            er = {h: float(r[f"pred_ex_{h}"]) + float(np.nan_to_num(drift[h].get(int(r["dpos"]), 0.0))) for h in C.HORIZONS}
            plans = {h: R.entry_plan(s, h, close, float(hi[s]), atr, er[h], st) for h in C.HORIZONS}
            h, _ = R.best_horizon(plans, s, st)
            p = plans[h]
            sc = p["plan_ret"]
            if key == "per_day":
                sc = sc / h
            elif key == "risk_adj":
                sc = sc / (max(float(r["vol_21"]), 0.01) * np.sqrt(h))
            rows.append({"symbol": s, "rank_score": sc, "best_horizon": h, "close": close, "atr": atr, "high": float(hi[s]),
                         "entry_style": p["entry_style"], "exit_style": p["exit_style"], "entry_price": p["entry_price"],
                         "expected_return": p["er_entry"], "fill_prob": p["fill_prob"], "vol": float(r[vol_col])})
        if not rows:
            continue
        rr = pd.DataFrame(rows)
        if vol_drop > 0:
            rr = rr[rr["vol"] <= rr["vol"].quantile(1 - vol_drop)]
        rr = rr.sort_values("rank_score", ascending=False).head(top).reset_index(drop=True)
        rr["rank"] = np.arange(1, len(rr) + 1)
        out[pd.Timestamp(day)] = rr
    return out


def decision_days(dates, start, end):
    """The last session of every week between start (a week earlier) and end."""
    dd = [x for x in dates if pd.Timestamp(start) - pd.Timedelta(days=7) <= x <= pd.Timestamp(end)]
    return pd.Series(dd, index=dd).groupby(pd.DatetimeIndex(dd).to_period("W")).max().tolist()


def D_excluded():
    from rank_agent import data as D
    return D.excluded()


def weekly_picks(start, end):
    """Saved rankings where they exist, otherwise picks rebuilt from the walk-forward predictions."""
    saved = _rankings()
    picks, src = {}, {}
    if C.OOS_PRED.exists():
        from rank_agent import model as Mdl
        W, syms, df, dates = Mdl.load_dataset()
        oos = pd.read_parquet(C.OOS_PRED)
        days = [x for x in decision_days(dates, start, end) if pd.Timestamp(x) not in saved]
        picks = reconstruct_picks(days, df, W, oos, _stats_by_year(), excl=set(D_excluded()))
        src = {k: "reconstructed" for k in picks}
    for k, v in saved.items():
        picks[k] = v
        src[k] = "saved ranking"
    return picks, src


def _px_from_bars(bars):
    b = bars.copy()
    b["Date"] = pd.to_datetime(b["Date"])
    return {c: b.pivot_table(index="Date", columns="Symbol", values=c, aggfunc="last").sort_index() for c in ("Open", "High", "Low", "Close")}


def _fill_price(style, level, o, hi, lo):
    """Entry fill on the entry session, or None when the order does not fill (same rules as outcomes.style_returns)."""
    if style == "pullback":
        return min(o, level) if lo <= level else None
    if style == "breakout":
        return max(o, level) if hi >= level else None
    return o


def simulate(bars=None, start=None, end=None, picks=None, src=None, px=None):
    """bars: long bars (Symbol, Date, Open, High, Low, Close) or px = {"Open","High","Low","Close"} wide frames. picks: {decision day:
    ranked DataFrame} (default: weekly_picks). Returns (values DataFrame[Date, Value, Cash], holdings list of dicts, trades list
    of dicts incl. unfilled orders and, once closed, exit / ret / reason). Values are marked at each close."""
    px = px if px is not None else _px_from_bars(bars)
    days = px["Close"].index
    start = pd.Timestamp(start)
    end = pd.Timestamp(end) if end is not None else days[-1]
    if picks is None:
        picks, src = weekly_picks(start, end)
    src = src or {}
    sim_days = days[(days >= start) & (days <= end)]
    if not len(sim_days):
        return pd.DataFrame(columns=["Date", "Value", "Cash"]), [], []
    decisions = {}                    # decided on day t (a pick day), bought at the open of the next session
    for t, r in picks.items():
        if t < sim_days[0] - pd.Timedelta(days=7) or t > end:
            continue
        nxt = days[days > t]
        if len(nxt):
            decisions.setdefault(nxt[0], []).append((t, r))
    cash = C_START
    pos = {}
    values, holds, trades = [], [], []
    last_close = {}
    for d in sim_days:
        O_, H_, L_, Cl_ = (px[k].loc[d] for k in ("Open", "High", "Low", "Close"))
        i = days.get_loc(d)
        for t, r in decisions.get(d, []):
            equity = cash + sum(p["shares"] * last_close.get(p["sym"], p["entry"]) for p in pos.values())
            slot = equity / SLOTS
            held = {p["sym"] for p in pos.values()}
            for row in r.head(SLOTS).itertuples(index=False):
                s = row.symbol
                if s in held or cash < MIN_SLOT_FRACTION * slot:
                    continue
                o = O_.get(s, np.nan)
                if not np.isfinite(o):
                    continue
                h = int(row.best_horizon)
                style = getattr(row, "entry_style", "market")
                level = float(getattr(row, "entry_price", o)) if style != "market" else o
                fill = _fill_price(style, level, float(o), float(H_.get(s, np.nan)), float(L_.get(s, np.nan)))
                tr = {"decided": str(t.date()), "symbol": s, "entry_date": str(d.date()), "h": h, "style": style, "filled": fill is not None,
                      "source": src.get(t)}
                trades.append(tr)
                if fill is None or not np.isfinite(fill):
                    tr["filled"] = False
                    continue
                atr = float(getattr(row, "atr", np.nan)) if hasattr(row, "atr") else np.nan
                if not np.isfinite(atr):
                    atr = _atr(px, s, t)
                ref = float(getattr(row, "close", o))
                spend = min(slot, cash)
                shares = spend / (fill * (1 + COST))
                cash -= shares * fill * (1 + COST)
                atrp = atr / ref if ref > 0 else 0.02
                tp_, sp_ = O.band_pcts(atrp, h)               # same capped robust-ATR levels as rank.py / the style simulation
                pid = f"{t.date()}:{s}"
                pos[pid] = {"sym": s, "shares": shares, "entry": fill, "cost": shares * fill * (1 + COST), "exit_i": i + h - 1,
                            "target": fill * (1 + tp_), "stop": fill * (1 - sp_),
                            "exit_style": getattr(row, "exit_style", "time"), "decided": t, "h": h, "trade": tr}
                tr["entry"] = fill
                held.add(s)
        for pid in list(pos):          # intraday target / stop, then the time exit at the close
            p = pos[pid]
            s = p["sym"]
            o, hi_, lo_, c = O_.get(s, np.nan), H_.get(s, np.nan), L_.get(s, np.nan), Cl_.get(s, np.nan)
            sell, why = None, None
            if p["exit_style"] == "target_stop" and np.isfinite(hi_) and np.isfinite(lo_):
                if lo_ <= p["stop"]:
                    sell, why = (min(o, p["stop"]) if np.isfinite(o) else p["stop"]), "stop"
                elif hi_ >= p["target"]:
                    sell, why = (max(o, p["target"]) if np.isfinite(o) else p["target"]), "target"
            if sell is None and i >= p["exit_i"] and np.isfinite(c):
                sell, why = c, "time"
            if sell is not None:
                cash += p["shares"] * sell * (1 - COST)
                p["trade"].update(exit=float(sell), exit_date=str(d.date()), reason=why,
                                  ret=p["shares"] * sell * (1 - COST) / p["cost"] - 1)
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


def line_rows(bars, start, todo_days):
    """Rows for forward_test.update_strategies: strategy rows and holdings rows for the days in todo_days."""
    vals, holds, _ = simulate(bars, start)
    keep = set(pd.Timestamp(x) for x in todo_days)
    rows = [{"Date": r.Date, "Strategy": NAME, "Value": float(r.Value), "Cash": float(r.Cash)}
            for r in vals.itertuples(index=False) if r.Date in keep]
    hrows = [h for h in holds if h["Date"] in keep]
    return rows, hrows


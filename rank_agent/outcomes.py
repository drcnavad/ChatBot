"""Forward outcomes (labels) and entry/exit style simulation. Labels at t use only bars AFTER t: entry at the next
session's open (t+1), exit at the close of t+h, minus a 0.1% cost per side."""
import numpy as np
import pandas as pd

from rank_agent import config as C

ENTRY_STYLES = {"market": "Buy next open", "pullback": "Limit at close - 0.5 ATR (pullback)",
                "breakout": "Buy stop above today's high (breakout)"}
EXIT_STYLES = {"time": "Sell at close after the hold period",
               "target_stop": "Target / stop (robust ATR x sqrt(h), capped per horizon), else time"}


def band_pcts(atrp, h):
    """(target %, stop %) distance from the entry price for hold period h: robust-ATR formula, floored and capped per
    horizon (config.TARGET_CAP / STOP_CAP). atrp = robust ATR / close; scalar or array. Shared by rank, the style
    simulation below and forward.py so every number uses the same levels."""
    tc, sc = C.target_cap(h), C.stop_cap(h)
    t = np.clip(C.TARGET_ATR * atrp * np.sqrt(h), C.BAND_FLOOR * tc, tc)
    s = np.clip(C.STOP_ATR * atrp * np.sqrt(h), C.BAND_FLOOR * sc, sc)
    return t, s


def fwd_max(x, h):
    return x.shift(-h).rolling(h).max()


def fwd_min(x, h):
    return x.shift(-h).rolling(h).min()


def labels(W, symbols, horizons=C.HORIZONS):
    """Long frame (Date, Symbol): ret_h (net), win_h, ex_h (net minus same-day universe mean), mfe_h, mae_h."""
    O, H, L, Cl = (W[k][symbols] for k in ("Open", "High", "Low", "Close"))
    entry = O.shift(-1)
    cols = {}
    for h in horizons:
        r = Cl.shift(-h) / entry - 1 - C.ROUND_TRIP
        cols[f"ret_{h}"] = r
        cols[f"win_{h}"] = (r > 0).astype(float).where(r.notna())
        cols[f"ex_{h}"] = r.sub(r.mean(axis=1), axis=0)
        cols[f"mfe_{h}"] = fwd_max(H, h) / entry - 1
        cols[f"mae_{h}"] = fwd_min(L, h) / entry - 1
    out = pd.DataFrame({k: v.stack(future_stack=True) for k, v in cols.items()})
    out.index.names = ["Date", "Symbol"]
    return out


def style_returns(W, symbols, h, entry_style, exit_style):
    """Date x Symbol net return of one entry/exit style over horizon h (NaN = not filled / not known yet)."""
    O, H, L, Cl = (W[k][symbols].to_numpy() for k in ("Open", "High", "Low", "Close"))
    idx = W["Close"].index
    prev = np.vstack([np.full((1, Cl.shape[1]), np.nan), Cl[:-1]])
    tr = np.nanmax(np.stack([H - L, np.abs(H - prev), np.abs(L - prev)]), axis=0)
    atr = pd.DataFrame(tr).rolling(C.ATR_WINDOW).median().to_numpy()   # robust ATR (median true range)
    T = Cl.shape[0]

    def sh(a, k):  # a[t+k]
        out = np.full_like(a, np.nan)
        if k < T:
            out[:T - k] = a[k:]
        return out
    o1, h1, l1 = sh(O, 1), sh(H, 1), sh(L, 1)
    if entry_style == "market":
        px = o1.copy()
    elif entry_style == "pullback":
        lim = Cl - C.PULLBACK_ATR * atr
        px = np.where(l1 <= lim, np.minimum(o1, lim), np.nan)
    else:
        stop_in = H
        px = np.where(h1 >= stop_in, np.maximum(o1, stop_in), np.nan)
    exit_px = sh(Cl, h)
    if exit_style == "target_stop":
        atrp = atr / Cl
        tp, sp = band_pcts(atrp, h)
        tgt = px * (1 + tp)
        stp = px * (1 - sp)
        done = np.zeros_like(px, dtype=bool)
        res = np.full_like(px, np.nan)
        for j in range(1, h + 1):
            hj, lj = sh(H, j), sh(L, j)
            hit_s = ~done & (lj <= stp)
            hit_t = ~done & ~hit_s & (hj >= tgt)
            res = np.where(hit_s, stp, res)
            res = np.where(hit_t, tgt, res)
            done |= hit_s | hit_t
        exit_px = np.where(done, res, exit_px)
        exit_px = np.where(np.isnan(sh(Cl, h)), np.nan, exit_px)   # outcome only once the horizon has elapsed
    r = exit_px / px - 1 - C.ROUND_TRIP
    return pd.DataFrame(r, index=idx, columns=symbols)


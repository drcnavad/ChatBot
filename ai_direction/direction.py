"""Build the daily AI Direction table and the walk-forward validation."""
import json
from datetime import datetime

import numpy as np
import pandas as pd

from ai_direction import config as C
from ai_direction import data as D
from ai_direction import features as F
from ai_direction import model as M

CT = "America/Chicago"
BINS = [0, .40, .45, .50, .55, .60, .65, 1.0]


def call_of(p):
    return np.where(p >= C.UP_TH, "Up", np.where(p <= C.DOWN_TH, "Down", "No clear call"))


def _brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def validate(oos):
    """Per horizon: base rate, Brier (raw, calibrated, constant base rate), AUC, calibration tables, call outcomes."""
    from sklearn.metrics import roc_auc_score
    res = {"oos_from": str(oos.index.get_level_values(0).min().date()),
           "oos_to": str(oos.index.get_level_values(0).max().date()), "horizons": {}}
    for h in C.HORIZONS:
        d = oos[oos[f"up_{h}"].notna()]
        y, raw, cal, ret = d[f"up_{h}"], d[f"raw_{h}"], d[f"cal_{h}"], d[f"ret_{h}"]
        base = float(y.mean())
        tabs = {}
        for name, p in (("raw", raw), ("calibrated", cal)):
            g = pd.DataFrame({"p": p.to_numpy(), "y": y.to_numpy()}).groupby(pd.cut(p.to_numpy(), BINS), observed=False)
            t = g.agg(n=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))
            tabs[name] = [{"bin": str(i), "n": int(r.n), "predicted": None if r.n == 0 else round(r.predicted, 3),
                           "actual": None if r.n == 0 else round(r.actual, 3)} for i, r in t.iterrows()]
        ece = sum(b["n"] * abs(b["predicted"] - b["actual"]) for b in tabs["calibrated"] if b["n"]) / len(d)
        calls = pd.DataFrame({"call": call_of(cal.to_numpy()), "ret": ret.to_numpy(), "y": y.to_numpy(), "p": cal.to_numpy()})
        ct = calls.groupby("call").agg(n=("y", "size"), mean_p=("p", "mean"), up_rate=("y", "mean"), mean_ret=("ret", "mean"))
        call_rows = {k: {"n": int(r.n), "share": round(r.n / len(d), 3), "mean_p": round(r.mean_p, 3),
                         "up_rate": round(r.up_rate, 3), "mean_ret": round(r.mean_ret, 4)} for k, r in ct.iterrows()}
        yr = d.index.get_level_values(0).year
        by_year = {int(k): round(float(roc_auc_score(g[f"up_{h}"], g[f"raw_{h}"])), 3) for k, g in d.groupby(yr)
                   if g[f"up_{h}"].nunique() == 2}
        res["horizons"][str(h)] = {
            "n": int(len(d)), "base_up": round(base, 4),
            "brier_raw": round(_brier(raw, y), 4), "brier_calibrated": round(_brier(cal, y), 4),
            "brier_constant_base": round(_brier(np.full(len(y), base), y), 4),
            "auc_raw": round(float(roc_auc_score(y, raw)), 4),
            "raw_share_above_50": round(float((raw > 0.5).mean()), 3),
            "calibrated_share_above_50": round(float((cal > 0.5).mean()), 3),
            "ece_calibrated": round(float(ece), 4), "auc_by_year": by_year,
            "calibration": tabs, "calls": call_rows}
    return res


def reliability_note(v, h):
    """Short note on how reliable this horizon's probabilities were out of sample."""
    x = v["horizons"][str(h)]
    better = x["brier_calibrated"] < x["brier_constant_base"]
    calls = x["calls"]
    up = calls.get("Up", {}).get("up_rate")
    dn = calls.get("Down", {}).get("up_rate")
    sep = up is not None and dn is not None and up > dn
    txt = (f"{h}d test {v['oos_from'][:4]}-{v['oos_to'][:4]}: Brier {x['brier_calibrated']:.3f} vs "
           f"{x['brier_constant_base']:.3f} for always guessing the base rate ({'better' if better else 'no better'})")
    if up is not None and dn is not None:
        txt += f"; Up calls rose {up * 100:.0f}% of the time, Down calls {dn * 100:.0f}%"
        if not sep:
            txt += " (Down calls did not fall more often)"
    return txt


def reliability_label(v, h):
    x = v["horizons"][str(h)]
    calls = x["calls"]
    up, dn = calls.get("Up", {}).get("up_rate"), calls.get("Down", {}).get("up_rate")
    if x["brier_calibrated"] < x["brier_constant_base"] and up is not None and dn is not None and up > dn:
        return "some edge"
    return "no proven edge"


def range_multipliers(df, asof_pos, h):
    """Per stock: median over its own history (labels settled by asof_pos) of (highest high / entry - 1) and
    (lowest low / entry - 1), each divided by robust ATR% x sqrt(h) at the signal day. Falls back to the universe."""
    z = df["atr_r"] / df["close"] * np.sqrt(h)
    d = df[(df["dpos"] <= asof_pos - h) & df[f"hi_{h}"].notna()]
    hi, lo = d[f"hi_{h}"] / z.loc[d.index], d[f"lo_{h}"] / z.loc[d.index]
    g = pd.DataFrame({"hi": hi, "lo": lo}).groupby(level="Symbol")
    m = g.median()
    m["n"] = g.size()
    u_hi, u_lo = float(hi.median()), float(lo.median())
    few = m["n"] < C.RANGE_MIN_SAMPLES
    m.loc[few, "hi"], m.loc[few, "lo"] = u_hi, u_lo
    return m[["hi", "lo"]], (u_hi, u_lo)


def expected_return_map(oos, h):
    """Expected net return for a calibrated probability = mean realized net return of past out-of-sample predictions
    whose calibrated P(up) fell in the same bin (edges BINS)."""
    d = oos[oos[f"up_{h}"].notna()]
    g = d.groupby(pd.cut(d[f"cal_{h}"], BINS), observed=False)[f"ret_{h}"].mean()
    return g, float(d[f"ret_{h}"].mean())


def stop_pct(atrp, h):
    cap = C.STOP_CAP[h]
    return np.clip(C.STOP_ATR * atrp * np.sqrt(h), C.STOP_FLOOR * cap, cap)


def build_table(W, syms, df, dates, models, oos, val):
    import sector_mapping as sm
    from backtest_engine import next_sessions
    last = dates[-1]
    today = df[df["dpos"] == int(df["dpos"].max())].copy()
    today = today[today.index.get_level_values("Symbol").isin(syms)]
    nxt = next_sessions(last, C.HORIZONS[-1] + 1)
    entry_date = nxt[0]
    O = W["Open"]
    have_open = entry_date in O.index
    rows = pd.DataFrame(index=today.index.get_level_values("Symbol"))
    rows.index.name = "symbol"
    atrp = (today["atr_r"] / today["close"]).to_numpy()
    close = today["close"].to_numpy()
    buy = close.copy()
    src = "last close (estimate until the open)"
    if have_open:
        o = O.loc[entry_date].reindex(rows.index).to_numpy()
        ok = np.isfinite(o)
        buy = np.where(ok, o, buy)
        src = "next-day open" if ok.all() else "next-day open where known, else last close"
    per_h = {}
    for h in C.HORIZONS:
        m, platt = models[h]
        raw = M.raw_prob(m, today)
        p = platt.predict(raw)
        er_map, er_all = expected_return_map(oos, h)
        er = pd.cut(p, BINS)
        exp_ret = np.array([er_map.get(b, np.nan) for b in er], dtype=float)
        exp_ret = np.where(np.isfinite(exp_ret), exp_ret, er_all)
        mult, uni = range_multipliers(df, int(df["dpos"].max()), h)
        mh = mult["hi"].reindex(rows.index).fillna(uni[0]).to_numpy()
        ml = mult["lo"].reindex(rows.index).fillna(uni[1]).to_numpy()
        z = atrp * np.sqrt(h)
        hi_pct = np.clip(mh * z, 0.002, C.HIGH_CAP[h])
        lo_pct = np.clip(ml * z, -C.LOW_CAP[h], -0.002)
        strength = np.abs(p - 0.5) * np.abs(exp_ret) / h
        per_h[h] = dict(raw=raw, p=p, exp_ret=exp_ret, hi_pct=hi_pct, lo_pct=lo_pct, strength=strength)
    S = np.vstack([per_h[h]["strength"] for h in C.HORIZONS])
    best = np.argmax(S, axis=0)
    hs = np.array(C.HORIZONS)[best]
    stops = np.array([stop_pct(a, h) for a, h in zip(atrp, hs)])
    pick = lambda key: np.array([per_h[h][key][i] for i, h in enumerate(hs)])
    p = pick("p")
    out = pd.DataFrame({
        "Symbol": rows.index,
        "Entry date": str(entry_date.date()),
        "Buy price": np.round(buy, 2),
        "Buy price source": src,
        "Projected high": np.round(buy * (1 + pick("hi_pct")), 2),
        "Projected low": np.round(buy * (1 + pick("lo_pct")), 2),
        "Hold (days)": hs,
        "Sell date": [str(nxt[int(h) - 1].date()) for h in hs],
        "Stop-loss": np.round(buy * (1 - stops), 2),
        "Stop %": np.round(-np.array([stop_pct(a, h) for a, h in zip(atrp, hs)]) * 100, 1),
        "Up %": np.round(p * 100, 1),
        "Down %": np.round((1 - p) * 100, 1),
        "Call": call_of(p),
        "Expected return %": np.round(pick("exp_ret") * 100, 2),
        "Confidence note": [f"{reliability_label(val, h)} | {reliability_note(val, h)}" for h in hs],
        "Raw model Up %": np.round(pick("raw") * 100, 1),
        "Signal strength": np.round(S.max(axis=0) * 1e4, 3),
        "Do-not-buy": [s in sm.do_not_buy for s in rows.index],
        "As of": str(last.date()),
    })
    for h in C.HORIZONS:
        out[f"Up % ({h}d)"] = np.round(per_h[h]["p"] * 100, 1)
    out = out.sort_values(["Up %", "Symbol"], ascending=[False, True]).reset_index(drop=True)
    return out


def run(validate_too=True, log=print):
    t0 = datetime.now()
    W, syms, df, dates = F.dataset()
    log(f"data: {len(syms)} stocks, last bar {dates[-1].date()}, {len(df)} rows")
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if validate_too or not (C.OOS_FILE.exists() and C.VALIDATION.exists()):
        log("walk-forward validation ...")
        oos = M.walk_forward(df, dates, log=log)
        oos.to_csv(C.OOS_FILE)
        val = validate(oos)
        val["generated_ct"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        C.VALIDATION.write_text(json.dumps(val, indent=1))
    else:
        oos = pd.read_csv(C.OOS_FILE, index_col=[0, 1], parse_dates=[0])
        val = json.loads(C.VALIDATION.read_text())
    log("training production models ...")
    models = M.production_models(df)
    table = build_table(W, syms, df, dates, models, oos, val)
    C.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = C.TABLES_DIR / f"{dates[-1].date()}.csv"
    table.to_csv(path, index=False)
    table.to_csv(C.LATEST, index=False)
    log(f"wrote {path} ({len(table)} rows) in {(datetime.now() - t0).seconds}s")
    return table, val

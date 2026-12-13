"""Prediction journal + scorer. Every ranking appends one row per stock x horizon (is_best marks the chosen hold period);
score() fills the actual net return once the horizon has elapsed and summarises hit rate, calibration and realized EV."""
import json

import numpy as np
import pandas as pd

from rank_agent import config as C
from rank_agent import outcomes as O
from rank_agent.log import log

COLS = ["pred_date", "symbol", "horizon", "is_best", "rank", "win_prob", "expected_return", "entry_style", "exit_style",
        "entry_price", "target", "stop", "model_id", "actual_return", "actual_win", "style_return", "scored_on",
        "expected_return_entry", "expected_exit_price", "fill_prob"]


def load():
    if C.JOURNAL.exists():
        return pd.read_csv(C.JOURNAL).reindex(columns=COLS)       # older journals lack the newest columns
    return pd.DataFrame(columns=COLS)


def save(j):
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = C.JOURNAL.with_suffix(".tmp")
    j[COLS].to_csv(tmp, index=False)
    tmp.replace(C.JOURNAL)


def record(R):
    """Append (replace if re-run) one day's ranking."""
    rows = []
    for r in R.itertuples(index=False):
        for h in C.HORIZONS:
            best = int(r.best_horizon) == h
            rows.append({"pred_date": r.as_of, "symbol": r.symbol, "horizon": h, "is_best": best, "rank": r.rank,
                         "win_prob": getattr(r, f"win_prob_{h}"), "expected_return": getattr(r, f"exp_ret_{h}"),
                         "entry_style": r.entry_style if best else "market", "exit_style": r.exit_style if best else "time",
                         "entry_price": r.entry_price if best else np.nan, "target": r.target if best else np.nan,
                         "stop": r.stop if best else np.nan, "model_id": r.model_id,
                         "expected_return_entry": r.expected_return if best else np.nan,
                         "expected_exit_price": r.expected_exit_price if best else np.nan,
                         "fill_prob": r.fill_prob if best else np.nan})
    new = pd.DataFrame(rows, columns=COLS)
    j = load()
    j = j[j["pred_date"].astype(str) != str(R["as_of"].iloc[0])]
    save(pd.concat([j, new], ignore_index=True) if len(j) else new)


def score(W, today=None):
    """Fill outcomes for rows whose horizon has elapsed in the bars. Returns number of newly scored rows."""
    j = load()
    if j.empty:
        return 0
    idx = W["Close"].index
    need = j["actual_return"].isna()
    if not need.any():
        return 0
    syms = sorted(set(j.loc[need, "symbol"]) & set(W["Close"].columns))
    O_, Cl = W["Open"], W["Close"]
    style_cache = {}
    n = 0
    for i in j.index[need]:
        r = j.loc[i]
        d = pd.Timestamp(r["pred_date"])
        if r["symbol"] not in syms or d not in idx:
            continue
        p, h = idx.get_loc(d), int(r["horizon"])
        if p + h >= len(idx):
            continue
        entry, exitp = O_.iloc[p + 1][r["symbol"]], Cl.iloc[p + h][r["symbol"]]
        if not (np.isfinite(entry) and np.isfinite(exitp)):
            continue
        ret = exitp / entry - 1 - C.ROUND_TRIP
        j.loc[i, ["actual_return", "actual_win"]] = [ret, float(ret > 0)]
        key = (h, r["entry_style"], r["exit_style"])
        if key not in style_cache:
            style_cache[key] = O.style_returns(W, syms, h, key[1], key[2])
        sv = style_cache[key].iloc[p][r["symbol"]]
        j.loc[i, "style_return"] = sv if np.isfinite(sv) else np.nan
        j.loc[i, "scored_on"] = str(idx[p + h].date())
        n += 1
    save(j)
    summary = summarize(j)
    C.TRACK_RECORD.write_text(json.dumps(summary, indent=1, default=str))
    if n:
        s = summary.get("best_overall", {})
        log("scored", f"Scored {n} predictions whose hold period ended", new_rows=n,
            best_hit_rate=s.get("hit_rate"), best_avg_return=s.get("avg_return"), best_n=s.get("n"))
    return n


def _block(d):
    if d.empty:
        return {"n": 0}
    return {"n": int(len(d)), "hit_rate": round(float(d["actual_win"].mean()), 4),
            "avg_win_prob": round(float(d["win_prob"].mean()), 4),
            "brier": round(float(((d["win_prob"] - d["actual_win"]) ** 2).mean()), 5),
            "avg_return": round(float(d["actual_return"].mean()), 5),
            "avg_expected": round(float(d["expected_return"].mean()), 5)}


def summarize(j=None):
    j = load() if j is None else j
    s = j[j["actual_return"].notna()].copy()
    if s.empty:
        return {"scored": 0}
    s["is_best"] = s["is_best"].astype(str).str.lower().isin(["true", "1"])
    out = {"scored": int(len(s)), "by_horizon": {int(h): _block(g) for h, g in s.groupby("horizon")}}
    b = s[s["is_best"]]
    out["best_overall"] = _block(b)
    out["by_rank_bucket"] = {f"{lo}-{hi if hi < 999 else '+'}": _block(b[(b["rank"] >= lo) & (b["rank"] <= hi)])
                             for lo, hi in C.RANK_BUCKETS}
    bins = [0, 0.4, 0.45, 0.5, 0.55, 0.6, 1.0]
    s["bin"] = pd.cut(s["win_prob"], bins)
    out["calibration"] = {str(k): _block(g) for k, g in s.groupby("bin", observed=True)}
    return out


def per_symbol(j=None):
    """Realized results of past best-horizon predictions per stock (dashboard)."""
    j = load() if j is None else j
    s = j[j["actual_return"].notna()].copy()
    if s.empty:
        return pd.DataFrame(columns=["symbol", "past_n", "past_hit", "past_avg_return"])
    s = s[s["is_best"].astype(str).str.lower().isin(["true", "1"])]
    g = s.groupby("symbol")
    return pd.DataFrame({"past_n": g.size(), "past_hit": g["actual_win"].mean(),
                         "past_avg_return": g["actual_return"].mean()}).reset_index()


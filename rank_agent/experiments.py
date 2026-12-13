"""Improvement experiments (review pass, Dec 13 2026). Each variant is walk-forward evaluated exactly like the baseline
(expanding window, yearly retrain, h+1 embargo) and compared on rank IC, top-minus-bottom decile spread and top-10 Sharpe
after costs. Results: rank_agent/data/experiments.json; every attempt is logged to actions_log.jsonl.
    python -m rank_agent.experiments            # run all variants
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from rank_agent import config as C
from rank_agent import data as D
from rank_agent import evaluate as E
from rank_agent import features as F
from rank_agent import model as Mdl
from rank_agent.log import log
import sector_mapping as sm

RESULTS = C.DATA_DIR / "experiments.json"
STABLE = ["mom_21", "mom_63", "mom_126", "mom_252", "rs_short", "rs_long", "stretch_10", "dist_ma50", "dist_ma200",
          "rsi_14", "vol_21", "vol_63", "atr_pct", "off_high_252", "mom_21_rank", "sector_rel_21",
          "qqq_above_200", "qqq_ret_21", "breadth_200", "univ_ret_21"]


def add_targets(df):
    """Sector-neutral and volatility-scaled targets (labels only; features unchanged)."""
    sec = pd.Series({s: sm.symbol_sector.get(s) for s in df.index.get_level_values("Symbol").unique()})
    key_sec = df.index.get_level_values("Symbol").map(sec)
    dates = df.index.get_level_values("Date")
    for h in C.HORIZONS:
        secmean = df[f"ret_{h}"].groupby([dates, key_sec]).transform("mean")
        df[f"sx_{h}"] = df[f"ret_{h}"] - secmean
        df[f"vx_{h}"] = df[f"ex_{h}"] / (df["vol_21"].clip(lower=0.005) * np.sqrt(h))
        df[f"rk_{h}"] = df.groupby("dpos")[f"ex_{h}"].rank(pct=True) - 0.5
    return df


def fit_variant(df, feats, v, horizons=C.HORIZONS):
    models = {}
    seeds = v.get("seeds", [0])
    with threadpool_limits(C.N_THREADS):
        for h in horizons:
            d = df[df[f"ret_{h}"].notna()]
            X = d[feats].to_numpy(np.float32)
            y = d[v.get("target", "ex") + f"_{h}"].to_numpy()
            regs = [HistGradientBoostingRegressor(**Mdl.PARAMS, random_state=s).fit(X, Mdl._clip(y)) for s in seeds]
            clf = HistGradientBoostingClassifier(**Mdl.PARAMS, random_state=0).fit(X, d[f"win_{h}"].to_numpy().astype(int))
            models[h] = (regs, clf)
    return models


def predict_variant(models, feats, X):
    out = pd.DataFrame(index=X.index)
    A = X[feats].to_numpy(np.float32)
    with threadpool_limits(C.N_THREADS):
        for h, (regs, clf) in models.items():
            out[f"pred_ex_{h}"] = np.mean([r.predict(A) for r in regs], axis=0)
            out[f"win_prob_{h}"] = clf.predict_proba(A)[:, 1]
    return out


def walk_forward_variant(df, dates, feats, v):
    first = int(dates.searchsorted(pd.Timestamp(C.WF_FIRST_TEST)))
    parts = []
    for s in range(first, len(dates), C.WF_STEP):
        e = min(s + C.WF_STEP, len(dates))
        te = df[(df["dpos"] >= s) & (df["dpos"] < e)]
        pr = pd.DataFrame(index=te.index)
        for h in C.HORIZONS:
            tr = df[df["dpos"] <= s - h - 1]
            m = fit_variant(tr, feats, v, horizons=(h,))
            pr = pr.join(predict_variant(m, feats, te))
        parts.append(pr)
    oos = pd.concat(parts).sort_index()
    if v.get("regime_switch"):
        oos = regime_switch(df, oos)
    return oos


def regime_switch(df, oos):
    """Regime-aware: in each test year use, per horizon, the prediction sign that had the better IC in the PRIOR OOS year
    (momentum as predicted, or reversed = mean reversion). Uses only earlier out-of-sample results."""
    d = df.join(oos, how="inner")
    years = sorted(d.index.get_level_values("Date").year.unique())
    out = oos.copy()
    flips = {}
    for h in C.HORIZONS:
        for i, y in enumerate(years):
            if i == 0:
                continue
            prev = d[d.index.get_level_values("Date").year == years[i - 1]]
            ic = Mdl._daily_ic(prev[prev[f"ret_{h}"].notna()], f"pred_ex_{h}", f"ex_{h}").mean()
            if ic < 0:
                m = out.index.get_level_values("Date").year == y
                out.loc[m, f"pred_ex_{h}"] = -out.loc[m, f"pred_ex_{h}"]
                flips.setdefault(h, []).append(int(y))
    out.attrs["flips"] = flips
    return out


VARIANTS = {
    "baseline": dict(groups=None),
    "sector-neutral target": dict(target="sx"),
    "volatility-scaled target": dict(target="vx"),
    "rank target (percentile of excess)": dict(target="rk"),
    "fewer stable features (20)": dict(feats=STABLE),
    "bagging over 3 seeds": dict(seeds=[0, 1, 2]),
    "regime-aware sign switch": dict(regime_switch=True),
}


def run(names=None):
    W, syms, df, dates = Mdl.load_dataset()
    df = add_targets(df)
    champ = Mdl.current_entry()
    base_groups = champ["config"]["groups"] if champ else list(F.GROUPS)
    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    for name, v in VARIANTS.items():
        if names and name not in names:
            continue
        t = time.time()
        feats = v.get("feats") or F.all_features(base_groups)
        if name == "baseline":
            oos = pd.read_parquet(C.OOS_PRED)
        else:
            oos = walk_forward_variant(df, dates, feats, v)
        m = E.metrics(df, oos, W)
        res[name] = {"metrics": m, "features": len(feats), "seconds": round(time.time() - t),
                     "flips": {str(k): v_ for k, v_ in oos.attrs.get("flips", {}).items()} if hasattr(oos, "attrs") else {}}
        oos.to_parquet(C.DATA_DIR / f"exp_{name.split()[0].replace('-', '_')}.parquet")
        RESULTS.write_text(json.dumps(res, indent=1, default=str))
        print(f"{name:36s} {E.fmt(m)}  ({time.time() - t:.0f}s)", flush=True)
    return res


if __name__ == "__main__":
    run(sys.argv[1:] or None)


"""Model: walk-forward (expanding window) gradient boosting, champion/challenger promotion, model registry.

Per horizon h two sklearn HistGradientBoosting models (LightGBM/XGBoost are not installed on the Mac mini):
  regressor  -> expected EXCESS net return vs the same-day universe mean (what ranks the stocks)
  classifier -> probability the trade wins after costs (net return > 0)
expected_return = predicted excess + the universe's trailing average h-day net return (drift, known at t)."""
import json
import uuid
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from rank_agent import config as C
from rank_agent import data as D
from rank_agent import features as F
from rank_agent import outcomes as O
from rank_agent.log import CT, log

PARAMS = dict(max_iter=150, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=300, l2_regularization=1.0)


# ------------------------------------------------------------------ dataset
def load_dataset(W=None, fund=None, earn=None, symbols=None):
    W = W if W is not None else D.load_wide()
    syms = [s for s in (symbols or D.universe()) if s in W["Close"].columns]
    fund = D.load_fundamentals() if fund is None else fund
    earn = D.load_earnings() if earn is None else earn
    X = F.build_features(W, fund, earn, symbols=syms)
    Y = O.labels(W, syms)
    df = X.join(Y, how="left")
    df = df[df["eligible"]].copy()
    dates = pd.Index(sorted(df.index.get_level_values("Date").unique()))
    df["dpos"] = dates.get_indexer(df.index.get_level_values("Date"))
    return W, syms, df, dates


def _clip(y):
    lo, hi = np.nanpercentile(y, [1, 99])
    return np.clip(y, lo, hi)


def fit(df, feats, params=PARAMS, horizons=C.HORIZONS):
    models = {}
    with threadpool_limits(C.N_THREADS):
        for h in horizons:
            d = df[df[f"ret_{h}"].notna()]
            X = d[feats].to_numpy(np.float32)
            reg = HistGradientBoostingRegressor(**params, random_state=0).fit(X, _clip(d[f"ex_{h}"].to_numpy()))
            clf = HistGradientBoostingClassifier(**params, random_state=0).fit(X, d[f"win_{h}"].to_numpy().astype(int))
            models[h] = (reg, clf)
    return models


def predict(models, feats, X):
    out = pd.DataFrame(index=X.index)
    A = X[feats].to_numpy(np.float32)
    with threadpool_limits(C.N_THREADS):
        for h, (reg, clf) in models.items():
            out[f"pred_ex_{h}"] = reg.predict(A)
            out[f"win_prob_{h}"] = clf.predict_proba(A)[:, 1]
    return out


def train_cutoff(test_start, h):
    """Last dataset position a training row may have for a test block that starts at test_start. A row at position p has its
    h-day label settled at the close of p + h, so p <= test_start - h - 1 keeps every training label closed at least one
    session before the first test day: the purge / embargo gap is h + 1 sessions, never less than the hold period."""
    return test_start - h - 1


def drift_series(df, h, window=252):
    """drift() for every position at once: Series (position -> trailing mean of the universe's h-day net return, using only
    trades already closed at that position). Used by the production backtest."""
    m = df.groupby("dpos")[f"ret_{h}"].mean().reindex(range(int(df["dpos"].max()) + 1))
    return m.rolling(window, min_periods=1).mean().shift(h)


def drift(df, asof_pos, h, window=252):
    """Trailing mean of the universe's average h-day net return, using only trades already closed at asof_pos."""
    known = df[(df["dpos"] <= asof_pos - h) & (df["dpos"] > asof_pos - h - window)]
    v = known.groupby("dpos")[f"ret_{h}"].mean().mean()
    return float(v) if np.isfinite(v) else 0.0


# ------------------------------------------------------------------ evaluation helpers
def _daily_ic(d, pred, actual):
    g = d.groupby("dpos")
    ic = g.apply(lambda x: x[pred].rank().corr(x[actual].rank()) if len(x) > 10 else np.nan, include_groups=False)
    return ic.dropna()


def eval_frame(d, h):
    """Metrics of OOS predictions d (needs pred_ex_h, win_prob_h, ret_h, ex_h, win_h)."""
    d = d[d[f"ret_{h}"].notna()]
    if d.empty:
        return {}
    ic = _daily_ic(d, f"pred_ex_{h}", f"ex_{h}")
    top = d.sort_values(f"pred_ex_{h}", ascending=False).groupby("dpos").head(C.TOP_N)
    p, y = d[f"win_prob_{h}"], d[f"win_{h}"]
    return {"n": int(len(d)), "ic": round(float(ic.mean()), 4), "ic_t": round(float(ic.mean() / ic.std() * np.sqrt(len(ic) / h)), 2) if len(ic) > 2 else None,
            "top10_ret": round(float(top[f"ret_{h}"].mean()), 5), "univ_ret": round(float(d[f"ret_{h}"].mean()), 5),
            "top10_hit": round(float((top[f"ret_{h}"] > 0).mean()), 4), "hit_rate": round(float(((p > 0.5) == (y > 0.5)).mean()), 4),
            "brier": round(float(((p - y) ** 2).mean()), 5), "avg_win_prob": round(float(p.mean()), 4), "base_win": round(float(y.mean()), 4)}


def holdout_eval(df, dates, feats, params=PARAMS):
    """Train on everything known before the holdout window (h-day embargo), score the last HOLDOUT_DAYS sessions."""
    last = len(dates) - 1
    res, scores = {}, []
    for h in C.HORIZONS:
        end = last - h                       # last date with a known outcome
        start = end - C.HOLDOUT_DAYS + 1
        tr = df[(df["dpos"] <= train_cutoff(start, h))]
        te = df[(df["dpos"] >= start) & (df["dpos"] <= end)]
        m = fit(tr, feats, params, horizons=(h,))
        te = te.join(predict(m, feats, te))
        res[h] = eval_frame(te, h)
        scores.append(res[h].get("ic", 0) + (res[h].get("top10_ret", 0) - res[h].get("univ_ret", 0)) / h)
    return float(np.mean(scores)), res


def walk_forward(df, dates, feats, params=PARAMS):
    """Expanding-window OOS predictions: retrain every WF_STEP sessions from WF_FIRST_TEST; each training set ends h+1
    sessions before its test block (train_cutoff) so no training outcome overlaps the test period."""
    first = int(dates.searchsorted(pd.Timestamp(C.WF_FIRST_TEST)))
    starts = list(range(first, len(dates), C.WF_STEP))
    parts = []
    for s in starts:
        e = min(s + C.WF_STEP, len(dates))
        te = df[(df["dpos"] >= s) & (df["dpos"] < e)]
        pr = pd.DataFrame(index=te.index)
        for h in C.HORIZONS:
            tr = df[df["dpos"] <= train_cutoff(s, h)]
            m = fit(tr, feats, params, horizons=(h,))
            pr = pr.join(predict(m, feats, te))
        parts.append(pr)
    return pd.concat(parts).sort_index()


def stock_stats(df, oos, W, syms):
    """Per symbol x horizon OOS track record (when the model was positive) and the best entry/exit style."""
    d = df.join(oos, how="inner")
    rows = []
    styles = {}
    for h in C.HORIZONS:
        for en in O.ENTRY_STYLES:
            for ex in O.EXIT_STYLES:
                styles[(h, en, ex)] = O.style_returns(W, syms, h, en, ex).stack(future_stack=True)
    for h in C.HORIZONS:
        pos = d[(d[f"pred_ex_{h}"] > 0) & d[f"ret_{h}"].notna()]
        g = d[d[f"ret_{h}"].notna()].groupby(level="Symbol")
        ic = g.apply(lambda x: x[f"pred_ex_{h}"].corr(x[f"ex_{h}"], method="spearman") if len(x) > 30 else np.nan,
                     include_groups=False)
        gp = pos.groupby(level="Symbol")
        st = pd.DataFrame({"n": g.size(), "n_pos": gp.size(), "hit_pos": gp[f"win_{h}"].mean(),
                           "ret_pos": gp[f"ret_{h}"].mean(), "ic": ic}).fillna({"n_pos": 0})
        mret = pos[f"ret_{h}"]                      # the model's own label: buy next open, sell close after h
        best_style = {}
        for sym in st.index:
            ix = pos.xs(sym, level="Symbol", drop_level=False).index if sym in pos.index.get_level_values("Symbol") else []
            cand = []
            for (hh, en, ex), sr in styles.items():
                if hh != h or len(ix) == 0:
                    continue
                v = sr.reindex(ix).dropna()
                fill = len(v) / len(ix)
                if len(v) >= 30 and fill >= C.MIN_FILL:
                    edge = float((v - mret.reindex(v.index)).mean())    # vs buying the next open on the same filled days
                    # pick by return per model-positive signal (an unfilled order earns 0), not only when filled
                    cand.append((fill * float(v.mean()), en, ex, len(v), float((v > 0).mean()), float(v.mean()), fill, edge))
            best_style[sym] = max(cand) if cand else (np.nan, "market", "time", 0, np.nan, np.nan, 1.0, 0.0)
        st["entry_style"] = [best_style[s][1] for s in st.index]
        st["exit_style"] = [best_style[s][2] for s in st.index]
        st["style_ret"] = [best_style[s][5] for s in st.index]       # mean net return when filled
        st["style_n"] = [best_style[s][3] for s in st.index]         # filled trades behind it
        st["style_hit"] = [best_style[s][4] for s in st.index]
        st["style_fill"] = [best_style[s][6] for s in st.index]      # share of signals where the order filled
        st["style_edge"] = [best_style[s][7] for s in st.index]      # style return minus next-open return, same days
        st["horizon"] = h
        rows.append(st.reset_index().rename(columns={"index": "Symbol"}))
    return pd.concat(rows, ignore_index=True)


def pit_stock_stats(df, oos, W, syms, say=print):
    """Point-in-time stock stats for the production backtest: for each test year, stock_stats computed ONLY from out-of-sample
    rows whose label was settled before that year began (so entry-style / hold-period choices never see the future).
    Saved to config.STOCK_STATS_PIT with a Year column; the first test year has no history and no block."""
    dates = pd.Index(sorted(df["dpos"].unique()))
    first_dates = df.reset_index().groupby(df.reset_index()["Date"].dt.year)["dpos"].min()
    blocks = []
    for y, s in first_dates.items():
        if y <= pd.Timestamp(C.WF_FIRST_TEST).year:
            continue
        cut = int(s) - C.MAX_HORIZON - 1
        o = oos[oos.join(df[["dpos"]], how="left")["dpos"] <= cut]
        if len(o) < 25_000:
            continue
        st = stock_stats(df[df["dpos"] <= cut], o, W, syms)
        st["Year"] = int(y)
        blocks.append(st)
        say(f"  point-in-time stock stats for {y}: {len(o):,} OOS rows")
    out = pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame()
    out.to_csv(C.STOCK_STATS_PIT, index=False)
    return out


# ------------------------------------------------------------------ registry
def registry():
    if C.REGISTRY.exists():
        return json.loads(C.REGISTRY.read_text())
    return {"current": None, "models": []}


def save_registry(reg):
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = C.REGISTRY.with_suffix(".tmp")
    tmp.write_text(json.dumps(reg, indent=1, default=str))
    tmp.replace(C.REGISTRY)


LEGACY_HORIZONS = [1, 2, 5, 10]       # registry entries written before the Dec 13, 2026 switch carry no "horizons" field


def entry_horizons(m):
    return [int(x) for x in (m.get("horizons") or LEGACY_HORIZONS)]


def current_entry(reg=None):
    """The champion, but only when it was trained for the CURRENT hold periods: a model with other horizons can neither be
    used to rank nor be compared with a new challenger (its metrics are about different targets)."""
    reg = reg or registry()
    m = next((m for m in reg["models"] if m["id"] == reg.get("current")), None)
    return m if m is not None and entry_horizons(m) == list(C.HORIZONS) else None


def retire_incompatible(reg):
    """Retire every registry entry trained for other hold periods: flagged "retired" with the reason (the entry and its metrics
    stay in the registry as history), its model file deleted, its unscored journal rows dropped, the champion cleared and
    the switch logged in actions_log as a self-improvement action. Returns True when something was retired."""
    old = [m for m in reg["models"] if entry_horizons(m) != list(C.HORIZONS) and not m.get("retired")]
    if not old:
        return False
    when = datetime.now(CT).strftime("%Y-%m-%d %H:%M")
    new_h = "/".join(map(str, C.HORIZONS))
    for m in old:
        m["retired"] = (f"{when}: trained for {'/'.join(map(str, entry_horizons(m)))}-day holds, replaced by {new_h} "
                        "(1- and 2-day holds are noise after costs; longer holds tested better)")
        (C.MODELS_DIR / f"{m['id']}.joblib").unlink(missing_ok=True)
    if reg.get("current") in {m["id"] for m in old}:
        reg["current"] = None
    from rank_agent import journal
    j = journal.load()
    gone = j["model_id"].isin([m["id"] for m in old]) & j["actual_return"].isna()
    if gone.any():
        journal.save(j[~gone])
    log("horizon_switch", f"Hold periods changed from {'/'.join(map(str, entry_horizons(old[-1])))} to {new_h} trading days "
        "(Chirag, Dec 13, 2026): 1- and 2-day holds lose after costs and are noise; a walk-forward test of 5/10/15/20 showed "
        "the longer holds ranking at least as well at every horizon. The old champion is retired (not compared with the new "
        "models) and a fresh champion is trained from scratch.", retired_models=[m["id"] for m in old],
        dropped_unscored_journal_rows=int(gone.sum()), new_horizons=list(C.HORIZONS))
    return True


def load_current():
    e = current_entry()
    if not e:
        return None, None
    return e, joblib.load(C.MODELS_DIR / f"{e['id']}.joblib")


def _prune_model_files(reg):
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    keep = {reg.get("current")} | {m["id"] for m in reg["models"][-C.KEEP_MODELS:]}
    for p in C.MODELS_DIR.glob("*.joblib"):
        if p.stem not in keep:
            p.unlink()


def candidate_configs():
    full = list(F.GROUPS)
    out = {"all features": full}
    for g in F.OPTIONAL_GROUPS:
        out[f"without {g}"] = [x for x in full if x != g]
    return out


def train(backtest=None, W=None, fund=None, earn=None, quiet=False):
    """Champion/challenger retrain. Returns the registry entry of the model now in use."""
    say = (lambda *a: None) if quiet else print
    W, syms, df, dates = load_dataset(W, fund, earn)
    reg = registry()
    switched = retire_incompatible(reg)
    if switched:
        save_registry(reg)
    champ = current_entry(reg)
    data_end = str(dates[-1].date())
    say(f"dataset: {len(df):,} rows, {len(syms)} symbols, {dates[0].date()} .. {data_end}")
    configs = candidate_configs()
    champ_groups = champ["config"]["groups"] if champ else None
    if champ_groups and champ_groups not in configs.values():
        configs["current"] = champ_groups
    scores = {}
    for name, groups in configs.items():
        sc, res = holdout_eval(df, dates, F.all_features(groups))
        scores[name] = {"score": round(sc, 5), "groups": groups, "holdout": res}
        say(f"  holdout {name:24s} score {sc:+.4f}  IC " + " ".join(f"h{h}:{res[h].get('ic', 0):+.3f}" for h in C.HORIZONS))
    best = max(scores, key=lambda k: scores[k]["score"])
    champ_name = next((k for k, v in scores.items() if v["groups"] == champ_groups), None)
    if champ is None:
        chosen, decision, reason = best, "promoted", (f"first model for {'/'.join(map(str, C.HORIZONS))}-day holds"
                                                      f"{' (the old-horizon champion was retired, not compared)' if switched else ''}: "
                                                      f"best holdout score of {len(scores)} feature sets ({best})")
    elif best == champ_name:
        chosen, decision, reason = best, "refreshed", "current feature set still best on the holdout; retrained on the newest data"
    elif scores[best]["score"] > scores[champ_name]["score"] + C.PROMOTE_MARGIN:
        chosen, decision, reason = best, "promoted", (f"challenger '{best}' beat the current set by "
                                                      f"{scores[best]['score'] - scores[champ_name]['score']:+.4f} (margin {C.PROMOTE_MARGIN})")
    else:
        chosen, decision, reason = champ_name, "rejected", (f"challenger '{best}' gained only "
                                                           f"{scores[best]['score'] - scores[champ_name]['score']:+.4f} < margin {C.PROMOTE_MARGIN}; kept current set (retrained)")
    groups = scores[chosen]["groups"]
    feats = F.all_features(groups)
    models = fit(df[df["dpos"] >= 0], feats)
    mid = datetime.now(CT).strftime("%Y%m%d-%H%M") + "-" + uuid.uuid4().hex[:4]
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": models, "features": feats, "groups": groups}, C.MODELS_DIR / f"{mid}.joblib", compress=3)
    entry = {"id": mid, "created_ct": datetime.now(CT).strftime("%Y-%m-%d %H:%M"), "data_end": data_end, "horizons": list(C.HORIZONS),
             "config": {"groups": groups, "params": PARAMS, "n_features": len(feats)}, "decision": decision,
             "reason": reason, "holdout_score": scores[chosen]["score"], "holdout": scores[chosen]["holdout"],
             "candidates": {k: v["score"] for k, v in scores.items()}, "rows": int(len(df))}
    prev_hold = champ.get("holdout") if champ else None
    reg["models"].append(entry)
    reg["current"] = mid
    save_registry(reg)
    _prune_model_files(reg)
    changes = {}
    if prev_hold:
        for h in C.HORIZONS:
            a, b = prev_hold.get(str(h)) or prev_hold.get(h) or {}, entry["holdout"][h]
            changes[f"h{h}"] = {k: [a.get(k), b.get(k)] for k in ("ic", "hit_rate", "brier", "top10_ret")}
    added = sorted(set(feats) - set(F.all_features(champ_groups))) if champ else feats
    dropped = sorted(set(F.all_features(champ_groups)) - set(feats)) if champ else []
    log("retrain", f"Retrained on {len(df):,} rows through {data_end}; tested {len(scores)} feature sets on the last "
        f"{C.HOLDOUT_DAYS} sessions", model_id=mid, candidates=entry["candidates"])
    log(decision, reason, model_id=mid, feature_set=chosen, holdout_score=entry["holdout_score"],
        metrics={f"h{h}": entry["holdout"][h] for h in C.HORIZONS}, metric_changes=changes)
    if champ and (added or dropped):
        log("features_changed", f"Feature groups now {groups}", added=added, dropped=dropped, model_id=mid)
    say(f"model {mid}: {decision} ({reason})")
    need_bt = backtest if backtest is not None else (champ is None or groups != champ_groups or not C.OOS_PRED.exists())
    if need_bt:
        run_backtest(df, dates, feats, W, syms, say)
    return entry


def run_backtest(df, dates, feats, W, syms, say=print):
    say("walk-forward backtest (expanding window, yearly retrain) ...")
    oos = walk_forward(df, dates, feats)
    oos.to_parquet(C.OOS_PRED)
    fit_calibration(df, oos)
    st = stock_stats(df, oos, W, syms)
    st.to_csv(C.STOCK_STATS, index=False)
    say("point-in-time stock stats (for the production backtest) ...")
    pit_stock_stats(df, oos, W, syms, say)
    from rank_agent import report
    report.write_report(df, oos, W, df_full=df)
    res = {f"h{h}": eval_frame(df.join(oos, how="inner"), h) for h in C.HORIZONS}
    log("backtest", f"Walk-forward backtest refreshed ({len(oos):,} OOS predictions)", metrics=res)
    return oos



CALIBRATION = C.DATA_DIR / "calibration.joblib"


def fit_calibration(df, oos):
    """Isotonic map raw classifier probability -> realized win rate, fitted on the walk-forward OOS predictions (the raw
    boosted probabilities are over-confident). rank.daily applies it to win_prob."""
    from sklearn.isotonic import IsotonicRegression
    d = df.join(oos, how="inner")
    cal = {}
    for h in C.HORIZONS:
        x = d[d[f"win_{h}"].notna()]
        cal[h] = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(x[f"win_prob_{h}"], x[f"win_{h}"])
    joblib.dump(cal, CALIBRATION)
    return cal


def calibrate(P):
    if not CALIBRATION.exists():
        return P
    cal = joblib.load(CALIBRATION)
    for h, iso in cal.items():
        if f"win_prob_{h}" in P:
            P[f"win_prob_raw_{h}"] = P[f"win_prob_{h}"]
            P[f"win_prob_{h}"] = iso.predict(P[f"win_prob_{h}"].to_numpy())
    return P

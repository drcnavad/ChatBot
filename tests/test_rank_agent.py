"""rank_agent (AI ranking agent, read-only): no look-ahead in features and labels (truncating the data never changes a
past row), ranking output shape / unique ranks, journal scoring only after the horizon elapses. Synthetic bars and
temp files only: no DB writes, no network, no account."""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ["RANK_AGENT_DATA"] = tempfile.mkdtemp(prefix="rank_agent_test_")
import isolate  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import sector_mapping as sm  # noqa: E402
from rank_agent import config as C  # noqa: E402
from rank_agent import features as F  # noqa: E402
from rank_agent import journal  # noqa: E402
from rank_agent import model as Mdl  # noqa: E402
from rank_agent import outcomes as O  # noqa: E402
from rank_agent import rank  # noqa: E402

FAIL = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAIL.append(name)


rng = np.random.default_rng(0)
SYMS = list(sm.tradable_symbols)[:24]
ALL = SYMS + sorted(set(sm.sector_etfs) | {"SPY", "QQQ"})
dates = pd.bdate_range("2018-01-01", periods=700)
rets = rng.normal(0.0004, 0.015, (len(dates), len(ALL)))
close = pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=ALL)
opn = close.shift(1).fillna(close) * (1 + rng.normal(0, 0.003, close.shape))
W = {"Close": close, "Open": opn, "High": np.maximum(close, opn) * 1.01, "Low": np.minimum(close, opn) * 0.99,
     "Volume": pd.DataFrame(rng.integers(100000, 1000000, close.shape).astype(float), index=dates, columns=ALL)}
fund = pd.DataFrame({"Symbol": SYMS, "FiscalDateEnding": dates[300], "Available": dates[300] + pd.Timedelta(days=60),
                     "rev_ttm": 1000.0, "ni_ttm": rng.normal(100, 50, len(SYMS)), "shares": 10.0,
                     "f_rev_growth": rng.normal(0.1, 0.1, len(SYMS)), "f_net_margin": 0.1, "f_roe": 0.2, "f_de": 1.0})
earn = pd.DataFrame({"Symbol": SYMS[:5], "Date": dates[450], "Time": "PM"})

# 1. no look-ahead: features and labels on data cut at day K equal the full-data values for every date before K
K = 520
cut = {k: v.iloc[:K] for k, v in W.items()}
full = F.build_features(W, fund, earn, symbols=SYMS)
part = F.build_features(cut, fund, earn, symbols=SYMS)
feats = F.all_features()
a = full.loc[part.index, feats].to_numpy(float)
b = part[feats].to_numpy(float)
same = np.isclose(a, b, equal_nan=True, rtol=1e-9, atol=1e-12)
check("features identical when future bars are removed", same.all(),
      str([feats[j] for j in np.where(~same.all(axis=0))[0]]))
lf, lp = O.labels(W, SYMS), O.labels(cut, SYMS)
for h in C.HORIZONS:
    last_ok = dates[K - 1 - h]
    x = lp.xs(last_ok, level="Date")[f"ret_{h}"]
    check(f"label h={h} known exactly h sessions later", x.notna().all() and np.allclose(x, lf.xs(last_ok, level="Date")[f"ret_{h}"]))
    check(f"label h={h} unknown before the horizon ends", lp.xs(dates[K - h], level="Date")[f"ret_{h}"].isna().all())
s = SYMS[0]
t = dates[400]
exp = W["Close"][s].iloc[405] / W["Open"][s].iloc[401] - 1 - C.ROUND_TRIP
check("label = next open to close after h, net of cost", np.isclose(lf.loc[(t, s), "ret_5"], exp))
check("fundamentals hidden until the reporting lag", np.isnan(full.loc[(dates[330], s), "f_net_margin_rk"])
      and not np.isnan(full.loc[(dates[360], s), "f_net_margin_rk"]))
v = full.loc[(dates[450], SYMS[0]), "days_since_earn"]
check("earnings report day is not counted as known on that day", np.isnan(v) or v > 0)

# 2. ranking output: train a tiny model on the synthetic data, rank the last day
Mdl.PARAMS.update(max_iter=10, min_samples_leaf=20)
_, syms, df, ds = Mdl.load_dataset(W, fund, earn, symbols=SYMS)
models = Mdl.fit(df, feats, Mdl.PARAMS)
R = rank.daily(W=W, fund=fund, earn=earn, entry={"id": "test"}, bundle={"models": models, "features": feats}, write=True,
               quiet=True, symbols=SYMS)
n_elig = int(df[df["dpos"] == len(ds) - 1].shape[0])
check("one row per eligible stock", len(R) == n_elig and R["symbol"].is_unique, f"{len(R)} vs {n_elig}")
check("ranks are 1..N unique", sorted(R["rank"]) == list(range(1, len(R) + 1)))
need = {"rank", "symbol", "best_horizon", "win_prob", "expected_return", "entry_price", "target", "stop", "confidence", "top_reasons"}
check("ranking columns", need <= set(R.columns), str(need - set(R.columns)))
check("production hold periods are 5/10/15/20 sessions", C.HORIZONS == (5, 10, 15, 20) and C.MAX_HORIZON == 20)
check("best horizon is one of the configured hold periods", set(R["best_horizon"]) <= set(C.HORIZONS))
ok_rows, hi_vol = R[~R["vol_excluded"]], R[R["vol_excluded"]]
check("ranked by rank_score = fill probability x expected return from entry per hold day, best first; volatile 20% last",
      (ok_rows["rank_score"].diff().dropna() <= 1e-12).all() and (hi_vol["rank_score"].diff().dropna() <= 1e-12).all()
      and R["vol_excluded"].is_monotonic_increasing and np.allclose(R["rank_score"], R["fill_prob"] * R["expected_return"] / R["best_horizon"], atol=2e-5)
      and abs(R["vol_excluded"].mean() - C.VOL_EXCLUDE_FRAC) <= 0.1 and (R.loc[R["vol_excluded"], "vol_63"].min() >= R.loc[~R["vol_excluded"], "vol_63"].max() - 1e-9))
check("risk_adj_score is kept as an information column", "risk_adj_score" in R.columns)
check("sell date for a 20-day hold exists (next_sessions covers the longest hold)",
      (pd.to_datetime(R["sell_date"]).notna()).all() and pd.to_datetime(R["sell_date"]).max() >= pd.to_datetime(R["entry_date"]).iloc[0])
check("target / stop caps scale to 15 and 20 days", C.target_cap(15) > C.target_cap(10) and C.target_cap(20) > C.target_cap(15)
      and C.stop_cap(20) > C.stop_cap(10))
check("target above entry above stop", ((R["target"] > R["entry_price"]) & (R["entry_price"] > R["stop"])).all())
check("expected sell price follows from the plan's own entry price and return",
      np.allclose(R["expected_exit_price"], R["entry_price"] * (1 + R["expected_return"] + C.ROUND_TRIP), rtol=2e-3, atol=0.011))
check("fill probability is a probability; market entries always fill",
      R["fill_prob"].between(0, 1).all() and (R.loc[R["entry_style"] == "market", "fill_prob"] == 1).all())
tcap = R["best_horizon"].map(C.target_cap)
scap = R["best_horizon"].map(C.stop_cap)
check("target / stop distances are within the per-horizon caps and floors",
      ((R["target_pct"] <= tcap + 1e-4) & (R["target_pct"] >= C.BAND_FLOOR * tcap - 1e-4)
       & (R["stop_pct"] <= scap + 1e-4) & (R["stop_pct"] >= C.BAND_FLOOR * scap - 1e-4)).all())
tp_, sp_ = O.band_pcts(np.array([0.001, 0.02, 0.5]), 10)
check("band_pcts: floor for calm stocks, cap for wild ones",
      np.isclose(tp_[0], C.BAND_FLOOR * C.target_cap(10)) and np.isclose(tp_[2], C.target_cap(10))
      and np.isclose(sp_[0], C.BAND_FLOOR * C.stop_cap(10)) and np.isclose(sp_[2], C.stop_cap(10)))
Wg = {k: v.copy() for k, v in W.items()}
Wg["High"].loc[dates[600], SYMS[0]] *= 1.8          # one wild bar must not move the robust ATR much
fg = F.build_features(Wg, fund, earn, symbols=SYMS)
a0, a1 = full.loc[(dates[605], SYMS[0])], fg.loc[(dates[605], SYMS[0])]
check("robust ATR ignores a single wild bar (plain ATR does not)", a1["atr_r"] <= a0["atr_r"] * 1.2 and a1["atr"] > a0["atr"] * 1.5,
      f"{a0['atr_r']:.3f} -> {a1['atr_r']:.3f}, atr {a0['atr']:.3f} -> {a1['atr']:.3f}")
check("ranking file written", (C.RANKINGS_DIR / f"{ds[-1].date()}.csv").exists())

# 3. journal scoring: a prediction is scored only once its horizon has elapsed, with the right return
pd_ = dates[600]
rows = [{"pred_date": str(pd_.date()), "symbol": s, "horizon": h, "is_best": h == 5, "rank": 1, "win_prob": 0.6,
         "expected_return": 0.01, "entry_style": "market", "exit_style": "time", "model_id": "t"} for h in (5, 10, 20)]
journal.save(pd.DataFrame(rows, columns=journal.COLS))
cut2 = {k: v.iloc[:611] for k, v in W.items()}     # bars through t+10 only
n = journal.score(cut2)
j = journal.load()
check("scores only elapsed horizons (5 and 10, not 20)", n == 2 and j.loc[j["horizon"] == 20, "actual_return"].isna().all(), str(n))
e5 = W["Close"][s].iloc[605] / W["Open"][s].iloc[601] - 1 - C.ROUND_TRIP
check("scored return = next open to close after h, net", np.isclose(j.loc[j["horizon"] == 5, "actual_return"].iloc[0], e5))
check("rescoring is idempotent", journal.score(cut2) == 0)
summ = journal.summarize()
check("summary has hit rate by horizon and rank bucket", "by_horizon" in summ and "by_rank_bucket" in summ)
# 4. bad-wick repair, exclusions, entry/sell dates
from rank_agent import data as D  # noqa: E402
bb = pd.DataFrame({"Symbol": ["AAA"] * 4, "Date": dates[:4], "Open": [10, 10, 10, 10.0], "High": [10.2, 10.3, 10.2, 10.3],
                   "Low": [9.8, 2.0, 9.9, 9.8], "Close": [10, 10.1, 10, 10.1], "Volume": 1e6})
cb = D.clean_bad_wicks(bb)
check("bad low print repaired, normal bars untouched", cb["Low"].iloc[1] == 10.0 and cb["Low"].iloc[0] == 9.8 and bb["Low"].iloc[1] == 2.0)
ex = D.excluded()
check("do-not-buy names are excluded from the agent universe", set(sm.do_not_buy) & set(sm.tradable_symbols) <= set(ex)
      and not (set(D.universe()) & set(sm.do_not_buy)))
check("ranking has entry and planned sell dates", {"entry_date", "sell_date"} <= set(R.columns)
      and (pd.to_datetime(R["sell_date"]) >= pd.to_datetime(R["entry_date"])).all())
wk = R[R["best_horizon"] == 5]
if len(wk):
    from backtest_engine import next_sessions
    nxt = next_sessions(ds[-1], 6)
    check("weekly planned sell = entry + 4 sessions", (pd.to_datetime(wk["sell_date"]) == nxt[4]).all())

# 5. purge gap, registry horizon switch, production paper-book fills
check("purge gap between training and test is at least h + 1 sessions for every horizon",
      all(Mdl.train_cutoff(s_, h_) + h_ < s_ and s_ - Mdl.train_cutoff(s_, h_) >= h_ + 1 for s_ in (300, 552, 2000) for h_ in C.HORIZONS))
reg_old = {"current": "old1", "models": [{"id": "old1", "decision": "promoted", "config": {"groups": ["technical"]}},        # legacy: no horizons field
            {"id": "new1", "decision": "promoted", "horizons": list(C.HORIZONS), "config": {"groups": ["technical"]}}]}
check("a champion trained for other horizons is not the champion", Mdl.current_entry(reg_old) is None)
changed = Mdl.retire_incompatible(reg_old)
check("old-horizon entries are retired (kept as history), champion cleared, switch logged",
      changed and reg_old["current"] is None and "retired" in reg_old["models"][0] and "retired" not in reg_old["models"][1]
      and any(e["event"] == "horizon_switch" for e in __import__("rank_agent.log", fromlist=["read"]).read()))
reg_old["current"] = "new1"
check("a current-horizon champion is kept", Mdl.current_entry(reg_old) is not None and not Mdl.retire_incompatible(reg_old))
from rank_agent import forward as FW  # noqa: E402
bd = pd.bdate_range("2026-01-05", periods=12)
Z = pd.DataFrame(100.0, index=bd, columns=["AAA", "BBB", "CCC"])
pxs = {"Open": Z.copy(), "High": Z * 1.01, "Low": Z * 0.99, "Close": Z.copy()}
pxs["Low"]["BBB"] = 99.0            # BBB never trades down to a 97 pullback limit; AAA does on the entry day
pxs["Low"].loc[bd[1], "AAA"] = 96.0
pk = {bd[0]: pd.DataFrame({"symbol": ["AAA", "BBB", "CCC"], "best_horizon": [5, 5, 5], "entry_style": ["pullback", "pullback", "market"],
                           "entry_price": [97.0, 97.0, 100.0], "exit_style": ["time"] * 3, "close": [100.0] * 3, "atr": [1.0] * 3})}
vals_, holds_, tr_ = FW.simulate(px=pxs, start=bd[0], picks=pk)
fill = {t["symbol"]: t["filled"] for t in tr_}
check("paper book: a pullback limit fills only when the day's Low reaches it", fill == {"AAA": True, "BBB": False, "CCC": True}, str(fill))
sold = [t for t in tr_ if t.get("exit_date")]
check("paper book: time exit at the close of entry + h - 1 sessions", all(t["exit_date"] == str(bd[1 + 4].date()) for t in sold) and len(sold) == 2)

check("agent never imports order code", not any(m in sys.modules for m in ("paper_trade", "manual_trade", "alpaca_paper", "sleeves")))

print(f"\n{len(FAIL)} failures" if FAIL else "\nall rank_agent checks passed")
sys.exit(1 if FAIL else 0)


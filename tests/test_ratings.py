"""Stock ratings (ratings.py, dashboard/rating_view.py): percentile direction, thresholds, missing-factor reweighting,
no look-ahead (later bars / unreported quarters change nothing), split-adjusted per-share data, trend guard, ATR risk
band, the rationale text, and that no strategy / trading module imports the ratings. Synthetic data only.
Run: python tests/test_ratings.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import pandas as pd

import ratings as R

FAIL = []

def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({info})" if info and not ok else ""))
    if not ok:
        FAIL.append(name)

# ---- thresholds
check("90 -> Strong Buy", R.rating_for(90) == "Strong Buy")
check("70 -> Buy, 69.9 -> Hold", R.rating_for(70) == "Buy" and R.rating_for(69.9) == "Hold")
check("30 -> Hold, 29.9 -> Sell", R.rating_for(30) == "Hold" and R.rating_for(29.9) == "Sell")
check("10 -> Sell, 9.9 -> Strong Sell", R.rating_for(10) == "Sell" and R.rating_for(9.9) == "Strong Sell")
check("NaN -> Not rated", R.rating_for(float("nan")) == "Not rated")
check("weights sum to 1", abs(sum(R.WEIGHTS.values()) - 1) < 1e-9)
check("every metric has a weighted factor", all(v[0] in R.WEIGHTS for v in R.METRICS.values()))

# ---- synthetic market: 12 stocks in 2 sectors, 400 business days, distinct drifts / vols
rng = np.random.default_rng(7)
dates = pd.bdate_range("2025-01-01", periods=400)
syms = [f"S{i:02d}" for i in range(12)]
sectors = {s: ("Tech" if i < 6 else "Energy") for i, s in enumerate(syms)}
etf_of = {s: ("XLK" if sectors[s] == "Tech" else "XLE") for s in syms}
rows = []
def path(drift, vol):
    return 100 * np.exp(np.cumsum(rng.normal(drift, vol, len(dates))))
series = {s: path(0.002 - 0.0003 * i, 0.01 + 0.002 * i) for i, s in enumerate(syms)}
series.update({"QQQ": path(0.0005, 0.01), "XLK": path(0.0005, 0.012), "XLE": path(0.0002, 0.012)})
for s, c in series.items():
    rows.append(pd.DataFrame({"Symbol": s, "Date": dates, "Close": c, "High": c * 1.01, "Low": c * 0.99,
                              "Open": c, "Volume": 1e6}))
bars = pd.concat(rows, ignore_index=True)
close, high, low = R.wide(bars, "Close"), R.wide(bars, "High"), R.wide(bars, "Low")

asof = dates[350]
pm = R.price_metrics(close, high, low, syms, etf_of, asof=asof)
check("price metrics for every stock", set(pm.index) == set(syms))
check("12-1 momentum = close[t-21] / close[t-252] - 1",
      abs(pm.loc["S00", "mom_12_1"] - (close["S00"].iloc[350 - 21] / close["S00"].iloc[350 - 252] - 1)) < 1e-12)

# no look-ahead: scrambling every bar after asof changes nothing
bars2 = bars.copy()
bars2.loc[bars2["Date"] > asof, ["Close", "High", "Low"]] *= 3.0
c2, h2, l2 = R.wide(bars2, "Close"), R.wide(bars2, "High"), R.wide(bars2, "Low")
pm2 = R.price_metrics(c2, h2, l2, syms, etf_of, asof=asof)
check("no look-ahead in price metrics", np.allclose(pm.fillna(-9).values, pm2.fillna(-9).values))

# direction: higher volatility -> lower risk percentile
raw = pm.copy()
for m in R.METRICS:
    if m not in raw:
        raw[m] = np.nan
scores = R.percentile_scores(raw, sectors)
v = raw["vol_63"].astype(float)
check("lowest vol gets the best vol score", scores.loc[v.idxmin(), "vol_63"] > scores.loc[v.idxmax(), "vol_63"])
check("scores are 0-100", scores.stack().between(0, 100).all())

# missing factors: composite = weighted mean over the factors present
fac, comp, cov = R.combine(scores)
s0 = fac.loc["S00"].dropna()
w = pd.Series(R.WEIGHTS)[s0.index]
check("composite reweights over present factors", abs(comp["S00"] - (s0 * w).sum() / w.sum()) < 1e-9)
check("coverage = price-factor weight only (0.55)", abs(cov["S00"] - 0.55) < 1e-9, cov["S00"])

# ---- fundamentals: point in time + split adjustment
hist = pd.DataFrame({
    "Symbol": ["S00"] * 3, "FiscalDateEnding": pd.to_datetime(["2025-06-30", "2025-09-30", "2025-12-31"]),
    "CommonStockSharesOutstanding": [100.0, 1000.0, 1000.0],     # 10:1 split between Q2 and Q3
    "TTM_EPS": [10.0, 1.2, 1.3], "TTM_RevenuePerShare": [50.0, 5.0, 5.0], "BVPS": [20.0, 2.0, 2.0],
    "TTM_ROE": [10.0, 11.0, 12.0], "TTM_OperatingMargin": [20.0, 21.0, 22.0], "TTM_GrossMargin": [50.0, 50.0, 50.0],
    "Debt_to_Equity": [0.5, 0.5, 0.5], "TotalShareholderEquity": [1.0, 1.0, 1.0],
    "RevenueGrowth_YoY": [5.0, 6.0, 7.0], "EPSGrowth_YoY": [1.0, 2.0, 3.0]})
adj = R.split_adjusted(hist)
check("pre-split EPS restated to the post-split basis", abs(adj["TTM_EPS"].iloc[0] - 1.0) < 1e-12, adj["TTM_EPS"].tolist())
check("post-split rows unchanged", list(adj["TTM_EPS"].iloc[1:]) == [1.2, 1.3])
earn = pd.DataFrame({"Symbol": ["S00", "S00"], "Earnings Date": pd.to_datetime(["2025-10-28", "2026-02-05"])})
known = R.report_dates(adj, earn)
check("quarter known on its earnings date", known["Known"].iloc[1] == pd.Timestamp("2025-10-28"))
check("no earnings date -> quarter end + 75 days", known["Known"].iloc[0] == pd.Timestamp("2025-06-30") + pd.Timedelta(days=75))
px = pd.Series({"S00": 10.0})
f_before = R.fundamental_metrics(known, px, "2026-02-04")
f_after = R.fundamental_metrics(known, px, "2026-02-05")
check("unreported quarter not used (look-ahead)", f_before.loc["S00", "roe"] == 11.0)
check("reported quarter used from its report day", f_after.loc["S00", "roe"] == 12.0)
neg = hist.assign(TotalShareholderEquity=[-1.0, -1.0, -1.0])
fneg = R.fundamental_metrics(R.report_dates(R.split_adjusted(neg), earn), px, "2026-03-01")
check("negative equity ranks as most levered", np.isinf(fneg.loc["S00", "debt_eq"]))

# ---- end to end + guard + band + text
res = R.build_ratings(bars[bars["Date"] <= asof], syms, sectors, etf_of)
t = res["table"]
check("every stock rated", set(t.index) == set(syms) and t["Rating"].isin(R.RATINGS).all(), t["Rating"].value_counts().to_dict())
check("as of = last bar", res["asof"] == asof)
check("missing factors listed", "Value" in R.missing_factors(t.iloc[0]))
for sym in t.index:
    r = res["raw"].loc[sym]
    if t.loc[sym, "Rating"] in ("Strong Buy", "Buy"):
        check(f"{sym}: no Buy in a downtrend", not (r["px_vs_200"] < 0 and r["mom_12_1"] < 0))
    if t.loc[sym, "Rating"] in ("Sell", "Strong Sell"):
        check(f"{sym}: no Sell in an uptrend", not (r["px_vs_200"] > 0 and r["ma50_vs_200"] > 0))
b = R.risk_band(100.0, 2.0, "Buy")
check("buy band: stop 2.5 ATR, target 5 ATR", b["stop"] == 95.0 and b["target"] == 110.0 and b["entry_lo"] == 98.0)
sb = R.risk_band(100.0, 2.0, "Sell")
check("sell band: invalidation 2.5 ATR above", sb["invalidate"] == 105.0 and sb["downside"] == 90.0)
check("no ATR -> no band", R.risk_band(100.0, float("nan"), "Buy") is None)
pos, negs = R.rationale(t.index[0], res["raw"].loc[t.index[0]], res["scores"])
check("rationale gives at most 3 + 3", len(pos) <= 3 and len(negs) <= 3)
top = t["Score"].idxmax()
pos, _ = R.rationale(top, res["raw"].loc[top], res["scores"])
check("top stock has positives", len(pos) > 0)

from dashboard import rating_view as RV  # noqa: E402
rep = RV.stock_report(top, res)
txt = RV.report_text(rep)
check("report text: rating, as-of, disclaimer", rep["rating"] in txt and "as of" in txt and "Not financial advice" in txt)
check("report text escapes $ for markdown", "$" not in txt.replace("\\$", ""))
check("unrated stock -> plain message", "not rated" in RV.report_text(None))
check("ranked list sorted by score", RV.ranked_frame(res)["Score"].is_monotonic_decreasing)

# ---- analyst data: used when fresh, ignored when stale
snap = pd.DataFrame([{"Symbol": s, "Kind": "rec", "Period": "2025-08-01", "As_Of": f"{asof:%Y-%m-%d}", "strongBuy": i,
                      "buy": 5, "hold": 3, "sell": 1, "strongSell": 0} for i, s in enumerate(syms)])
fresh = R.build_ratings(bars[bars["Date"] <= asof], syms, sectors, etf_of, analyst=snap)["table"]
check("fresh analyst data -> Analysts factor present", fresh["Analysts"].notna().all())
stale = snap.assign(As_Of=f"{asof - pd.Timedelta(days=60):%Y-%m-%d}")
st_t = R.build_ratings(bars[bars["Date"] <= asof], syms, sectors, etf_of, analyst=stale)["table"]
check("stale analyst data -> left out", st_t["Analysts"].isna().all())

# ---- the ratings stay out of the strategy and trading code
for mod in ("backtest_engine.py", "paper_trade.py", "forward_test.py", "forward_combos.py", "sleeves.py", "run_all.py",
            "earnings_stop.py", "target_sells.py", "manual_trade.py", "sector_mapping.py"):
    src = open(os.path.join(ROOT, mod)).read()
    check(f"{mod} does not import ratings", "import ratings" not in src and "from ratings" not in src)

print(f"\n{'ALL PASS' if not FAIL else f'{len(FAIL)} FAILED: ' + ', '.join(FAIL)}")
sys.exit(1 if FAIL else 0)

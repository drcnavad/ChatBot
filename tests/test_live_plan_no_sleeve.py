"""Live plan without the tech rebound sleeve (removed Nov 30, 2026, Chirag: "remove that half buy sleeve"): the live
book is the top 10 at equal weight, halved while QQQ is below its 200-day average (~4.95% each, ~49.5%) and ~9.9% each
(~99%) when the regime is on. An old ledger that still carries a "rebound" list is ignored. Mon-Thu runs do nothing,
the early-close decision time and decision-bar sizing are unchanged. No broker calls; temp ledger."""
import copy
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ["STOCK_ANALYSIS_SLEEVE_LEDGER"] = os.path.join(tempfile.mkdtemp(), "sleeve_ledger.json")

import pandas as pd  # noqa: E402
import backtest_engine as be  # noqa: E402
import forward_test as ft  # noqa: E402
import sleeves  # noqa: E402

FAIL = []

def check(ok, what, got=""):
    print(("PASS " if ok else "FAIL ") + what + ("" if ok else f"  ({got})"))
    if not ok:
        FAIL.append(what)

check("tech_rebound" not in be.WINNER and not hasattr(be, "TECH_REBOUND"), "live rules have no tech rebound sleeve")
check(not any(hasattr(sleeves, x) for x in ("rebound_targets", "rebound_config", "rebound_prev", "REBOUND_KEY")),
      "sleeves.py has no sleeve code left")
check(be.WINNER.get("sleeves") == {"rs_short": 1.0} and sleeves.HALVES == ("rs_short",), "one rs_short book")
live = next(c for c in ft.STRATEGIES if c["name"] == ft.LIVE_COOL)
check(not live.get("rebound") and not live.get("weekday"), "the paper line that mirrors live has no sleeve, Fridays")

inp = sleeves.inputs()
d, inp = sleeves.rebalance_inputs(None, inp)
px = {s: float(inp["close"].at[d, s]) for s in inp["close"].columns if pd.notna(inp["close"].at[d, s])}
EQ = 100000.0

def tw(orders):
    o = orders[pd.to_numeric(orders["Target_Weight_%"], errors="coerce").fillna(0) > 0]
    return dict(zip(o["Symbol"], o["Target_Weight_%"] / 100))

def with_regime(on):
    reg = inp["regime"].copy()
    reg.loc[d] = bool(on)
    known = inp["regime_known"].copy()
    known.loc[d] = True
    return {**inp, "regime": reg, "regime_known": known}

# regime off: top 10 at ~4.95% (~49.5%); regime on: top 10 at ~9.9% (~99%)
o_off, i_off = sleeves.plan(d, {}, EQ, px, ledger=None, inp=with_regime(False), rebalance=True)
o_on, i_on = sleeves.plan(d, {}, EQ, px, ledger=None, inp=with_regime(True), rebalance=True)
w_off, w_on = tw(o_off), tw(o_on)
check(len(w_off) == 10 and 0.48 <= sum(w_off.values()) <= 0.50 and max(w_off.values()) <= 0.0496,
      "regime off: 10 names, ~49.5% invested", (len(w_off), sum(w_off.values())))
check(len(w_on) == 10 and 0.97 <= sum(w_on.values()) <= 0.99 + 1e-6 and max(w_on.values()) <= 0.0991,
      "regime on: 10 names, ~99% invested (buys back to full)", (len(w_on), sum(w_on.values())))
check("rebound" not in i_off and "rebound" not in i_off["ledger"], "plan info / new ledger carry no sleeve list")

# an old ledger with a "rebound" list (written Nov 27, 2026) is ignored
led = copy.deepcopy(i_off["ledger"])
led["day"] = (d - pd.Timedelta(days=7)).date().isoformat()
held = {s: float(q) for s, q in led["halves"]["rs_short"]["shares"].items()}
o_a, i_a = sleeves.plan(d, held, EQ, px, ledger=copy.deepcopy(led), inp=with_regime(False), rebalance=True)
o_b, i_b = sleeves.plan(d, held, EQ, px, ledger={**copy.deepcopy(led), "rebound": sorted(held)[:2]},
                        inp=with_regime(False), rebalance=True)
check(tw(o_a) == tw(o_b) and "rebound" not in i_b["ledger"], "an old ledger's 'rebound' list changes nothing", (tw(o_a), tw(o_b)))

# a Mon-Thu run does nothing (not a rebalance day)
raw = sleeves.inputs()
mid = next((x for x in reversed(raw["close"].index) if not sleeves.full_day("rs_short", x)), None)
prev_fri = next((x for x in reversed(raw["close"].index) if mid is not None and x <= mid and sleeves.full_day("rs_short", x)), None)
assert mid is not None and prev_fri is not None, "no Mon-Thu session / earlier Friday in the saved data"
px_mid = {s: float(raw["close"].at[mid, s]) for s in raw["close"].columns if pd.notna(raw["close"].at[mid, s])}
led0 = copy.deepcopy(i_off["ledger"])
led0["day"] = prev_fri.date().isoformat()
held0 = {s: float(q) for s, q in led0["halves"]["rs_short"]["shares"].items()}
o_mid, i_mid = sleeves.plan(mid, held0, EQ, px_mid, ledger=copy.deepcopy(led0), inp=raw, rebalance=False)
check(not i_mid["traded"]["rs_short"] and not o_mid["Side"].isin(["BUY", "SELL"]).any(),
      "a Mon-Thu run: no orders", str(mid.date()))

# early-close decision time and Fri Dec 4, 2026 at 2:30 PM CT
check(be.is_early_close(pd.Timestamp("2026-11-27")) and be.decision_time_ct(pd.Timestamp("2026-11-27")) == (11, 0),
      "Fri Nov 27, 2026: early close, decision at 11:00 AM CT")
check(not be.is_early_close(pd.Timestamp("2026-12-04")) and be.decision_time_ct(pd.Timestamp("2026-12-04")) == (14, 30),
      "Fri Dec 4, 2026: decision at 2:30 PM CT")

# share counts use the decision-bar close even if a later live quote is passed in
live_px = {s: px[s] * 1.10 for s in px}
o_hi, _ = sleeves.plan(d, {}, EQ, live_px, ledger=None, inp=with_regime(False), rebalance=True)
def _tgt(o):
    m = o[o["Target_Weight_%"].fillna(0) > 0]
    return {r.Symbol: (round(float(r.Target_Shares), 4), round(float(r.Price), 4)) for r in m.itertuples()}
check(_tgt(o_off) == _tgt(o_hi), "plan() sizes shares at the decision-bar close, ignoring a 10% higher live quote")

print("LIVE PLAN (NO SLEEVE) OK" if not FAIL else f"FAILURES ({len(FAIL)}): {FAIL}")
sys.exit(1 if FAIL else 0)

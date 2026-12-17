"""Live plan (from Fri Dec 4, 2026; Chirag, Nov 30): the live book is always the top 10 at equal weight (~9.9% each,
~99% invested) whatever QQQ does - no half-cash mode, a missing Regime_On does not hold the book. The stretch rule is
more than 15% above the 10-day average (held ones kept, not topped up; leftover target weight stays cash). An extra key in an older ledger is ignored. Mon-Thu runs do
nothing, the early-close decision time and decision-bar sizing are unchanged. No broker calls; temp ledger."""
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

check(be.WINNER.get("sleeves") == {"rs_short": 1.0} and sleeves.HALVES == ("rs_short",), "one rs_short book")
live = next(c for c in ft.STRATEGIES if c["name"] == ft.LIVE_COOL)
check(all(live.get(k) == v for k, v in ft.LIVE_CFG_DEC18.items()), "the paper line that mirrors live = LIVE_CFG_DEC18 (equal 10/21/63, no sector cap; Dec 17, 2026)")
check(live.get("score") == "rs_short" and live["select"]["sector_cap"] == 1.0 and live.get("regime") is None      and live.get("stretch") == "stretched_live", "live mirror: rs_short (equal 10/21/63), no sector cap, no QQQ filter, 10-day stretch")

inp = sleeves.inputs()
d, inp = sleeves.rebalance_inputs(None, inp)
px = {s: float(inp["close"].at[d, s]) for s in inp["close"].columns if pd.notna(inp["close"].at[d, s])}
EQ = 100000.0

def tw(orders):
    o = orders[pd.to_numeric(orders["Target_Weight_%"], errors="coerce").fillna(0) > 0]
    return dict(zip(o["Symbol"], o["Target_Weight_%"] / 100))

def with_regime(on):
    """The decision day with QQQ above (True), below (False) or missing (None) - the live plan must not care."""
    reg = inp["regime"].copy().astype(object)
    reg.loc[d] = on
    return {**inp, "regime": reg}

check("use_regime" not in be.WINNER and "regime_scale" not in be.WINNER, "WINNER has no market filter")
check(not hasattr(sleeves, "regime_scale") and not hasattr(sleeves, "regime_flag_known"),
      "sleeves has no regime scaling / regime-unknown hold")
check(live.get("regime", "regime") is None, "the live paper line has no QQQ filter", live.get("regime"))
check(be.WINNER.get("stretch_ma") == 10 and be.WINNER.get("stretch_max") == 0.15, "stretch rule: 15% over the 10-day average",
      (be.WINNER.get("stretch_ma"), be.WINNER.get("stretch_max")))

# always full: QQQ below, above or unknown -> the same top 10 at ~9.9% (~99%)
o_off, i_off = sleeves.plan(d, {}, EQ, px, ledger=None, inp=with_regime(False), rebalance=True)
o_on, i_on = sleeves.plan(d, {}, EQ, px, ledger=None, inp=with_regime(True), rebalance=True)
o_unk, i_unk = sleeves.plan(d, {}, EQ, px, ledger=None, inp=with_regime(None), rebalance=True)
w_off, w_on, w_unk = tw(o_off), tw(o_on), tw(o_unk)
check(len(w_off) == 10 and 0.97 <= sum(w_off.values()) <= 0.99 + 1e-6 and max(w_off.values()) <= 0.0991,
      "QQQ below its 200-day: still 10 names, ~99% invested", (len(w_off), sum(w_off.values())))
check(w_on == w_off and w_unk == w_off, "QQQ above / Regime_On missing: the identical book (no hold, no halving)",
      (w_on, w_unk))
check(i_unk["traded"]["rs_short"], "a missing Regime_On still trades the Friday rebalance")
check(set(i_off["ledger"]) == {"version", "day", "cash_at", "halves"}, "new ledger keys", sorted(i_off["ledger"]))

# the 10-day stretch rule (inputs): close / 10-day mean > 1.15, not the 20-day mean
c = inp["close"]
exp10 = (c / c.rolling(10).mean()).gt(1.15)
exp20 = (c / c.rolling(20).mean()).gt(1.15)
check(inp["stretched_live"].equals(exp10), "stretched_live = more than 15% over the 10-day average")
check(inp["stretched_live20"].equals(exp20), "stretched_live20 (paper variants) = the old 20-day rule")
# a stock stretched over its 10-day average is not newly bought; held, it is kept (not topped up)
r = sleeves.ranking("rs_short", d, inp)
pick = r.index[0]
inp_s = {**inp, "stretched_live": inp["stretched_live"].copy()}
inp_s["stretched_live"].loc[d] = False
inp_s["stretched_live"].loc[d, pick] = True
sleeves._TARGETS.clear()
o_s, _ = sleeves.plan(d, {}, EQ, px, ledger=None, inp={**inp_s, "held": set()}, rebalance=True)
check(pick not in tw(o_s) and len(tw(o_s)) == 10, f"new buy: rank-1 {pick} stretched over its 10-day average is skipped, slot refilled",
      sorted(tw(o_s)))
book = sleeves.finalize_book(list(tw(o_off)), {pick}, {s: i + 1 for i, s in enumerate(r.index)}, {}, {pick}, set(),
                             set(px), 10, 0.99)
check(pick in book, f"held: a stretched {pick} is kept", sorted(book))
sleeves._TARGETS.clear()

# BIIB-like: a held stretched name that is underweight stays in the book but is not topped up
# (leftover target weight stays cash). An overweight held stretched name is still trimmed.
held_sym = "BIIB" if "BIIB" in px else r.index[0]
px_h = float(px[held_sym])
qty_under = round((0.05 * EQ) / px_h, 2)   # ~5% vs a 9.9% slot, outside the 1-point band
qty_over = round((0.14 * EQ) / px_h, 2)    # ~14% vs 9.9%
assert qty_under * px_h / EQ < 0.089 and qty_over * px_h / EQ > 0.109, "BIIB-like fixture is outside the 1-point band"
inp_h = {**inp, "stretched_live": inp["stretched_live"].copy(), "held": {held_sym}}
inp_h["stretched_live"].loc[d] = False
inp_h["stretched_live"].loc[d, held_sym] = True
note = sleeves.held_stretch_note()
check("15%" in note and "10-day" in note and "not topped up" in note, "held-stretch block reason names the 15% / 10-day rule", note)

def _led(qty):
    led = copy.deepcopy(i_off["ledger"])
    led["day"] = (d - pd.Timedelta(days=7)).date().isoformat()
    cash = EQ - qty * px_h
    led["halves"]["rs_short"] = {"shares": {held_sym: qty}, "cash": cash, "tags": [held_sym],
                                 "value": EQ, "rebalanced": True}
    return led

sleeves._TARGETS.clear()
o_under, i_under = sleeves.plan(d, {held_sym: qty_under}, EQ, px, ledger=_led(qty_under),
                                inp=inp_h, rebalance=True)
row_u = o_under[o_under["Symbol"] == held_sym]
check(len(row_u) == 1 and float(row_u.iloc[0]["Target_Weight_%"]) > 0,
      f"BIIB-like: held stretched {held_sym} stays in the book at a target weight",
      None if row_u.empty else (row_u.iloc[0]["Side"], row_u.iloc[0]["Target_Weight_%"]))
check(len(row_u) == 1 and row_u.iloc[0]["Side"] == "HOLD" and float(row_u.iloc[0]["Shares"]) == 0,
      f"BIIB-like: held stretched {held_sym} underweight is not topped up (no BUY)",
      None if row_u.empty else (row_u.iloc[0]["Side"], row_u.iloc[0]["Shares"],
                                row_u.iloc[0]["Current_Shares"], row_u.iloc[0]["Target_Shares"]))
# leftover target weight stays cash: nobody inherits the unfilled 9.9% - 5% gap
bought = o_under[o_under["Side"] == "BUY"]["Est_Value"].sum() if (o_under["Side"] == "BUY").any() else 0.0
sold = o_under[o_under["Side"] == "SELL"]["Est_Value"].sum() if (o_under["Side"] == "SELL").any() else 0.0
end_val = qty_under * px_h - sold + bought
check(end_val / EQ <= 0.99 - 0.03,  # at least ~4 points of the skipped top-up stays cash (plus normal 1%)
      "BIIB-like: leftover target weight stays cash (not redistributed)",
      (end_val / EQ, bought, sold))

sleeves._TARGETS.clear()
o_over, _ = sleeves.plan(d, {held_sym: qty_over}, EQ, px, ledger=_led(qty_over),
                         inp=inp_h, rebalance=True)
row_o = o_over[o_over["Symbol"] == held_sym]
check(len(row_o) == 1 and row_o.iloc[0]["Side"] == "SELL",
      f"BIIB-like: held stretched {held_sym} overweight is still trimmed",
      None if row_o.empty else row_o.iloc[0]["Side"])
sleeves._TARGETS.clear()

# an extra key in an older ledger is ignored (and dropped on the next save)
led = copy.deepcopy(i_off["ledger"])
led["day"] = (d - pd.Timedelta(days=7)).date().isoformat()
held = {s: float(q) for s, q in led["halves"]["rs_short"]["shares"].items()}
o_a, i_a = sleeves.plan(d, held, EQ, px, ledger=copy.deepcopy(led), inp=inp, rebalance=True)
o_b, i_b = sleeves.plan(d, held, EQ, px, ledger={**copy.deepcopy(led), "old_list": sorted(held)[:2]},
                        inp=inp, rebalance=True)
check(tw(o_a) == tw(o_b) and "old_list" not in i_b["ledger"], "an extra old ledger key changes nothing", (tw(o_a), tw(o_b)))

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

print("LIVE PLAN OK" if not FAIL else f"FAILURES ({len(FAIL)}): {FAIL}")
sys.exit(1 if FAIL else 0)

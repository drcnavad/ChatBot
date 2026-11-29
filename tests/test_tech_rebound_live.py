"""Live tech rebound sleeve (sleeves.py, Chirag Nov 26, 2026; live from the Fri Nov 27, 2026 decision): WINNER settings
match the paper line, the sleeve only uses the cash the QQQ filter leaves idle (5 Technology names, max
15% each, combined book <= 99%), its names are kept out of the main book on the next Friday, it is sold when the trigger
turns off, and an error in the sleeve leaves the main book exactly as without it (fail safe). No broker calls; temp ledger."""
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
import sector_mapping as sm  # noqa: E402
import sleeves  # noqa: E402

FAIL = []

def check(ok, what, got=""):
    print(("PASS " if ok else "FAIL ") + what + ("" if ok else f"  ({got})"))
    if not ok:
        FAIL.append(what)

W = be.WINNER.get("tech_rebound") or {}
check(W.get("n") == 5 and W.get("arm") == 0.15 and W.get("ma") == 10 and W.get("max_weight") == 0.15
      and tuple(W.get("sectors")) == ("Technology",),
      "WINNER['tech_rebound'] = 5 names, 15% fall, 10-day average, 15% cap, Technology only", W)
check(all(W.get(k) == ft.REBOUND.get(k) for k in ("n", "arm", "ma", "max_weight", "sectors")),
      "live settings = the paper line 'Live rules + tech rebound sleeve'", (W, ft.REBOUND))
check(be.WINNER.get("sleeves") == {"rs_short": 1.0} and sleeves.HALVES == ("rs_short",),
      "main live book unchanged: one rs_short half (the sleeve lives inside it)")

inp = sleeves.inputs()
d, inp = sleeves.rebalance_inputs(None, inp)
px = {s: float(inp["close"].at[d, s]) for s in inp["close"].columns if pd.notna(inp["close"].at[d, s])}
EQ = 100000.0
orig_trigger = ft.rebound_trigger

def run(led, force=None, positions=None):
    ft.rebound_trigger = orig_trigger if force is None else (lambda i, **k: pd.Series(force, index=i["close"].index))
    try:
        return sleeves.plan(d, positions or {}, EQ, px, ledger=copy.deepcopy(led), inp=inp, rebalance=True)
    finally:
        ft.rebound_trigger = orig_trigger

def tw(orders):
    o = orders[pd.to_numeric(orders["Target_Weight_%"], errors="coerce").fillna(0) > 0]
    return dict(zip(o["Symbol"], o["Target_Weight_%"] / 100))

# 1) trigger off: identical to the plan without the sleeve setting
o_off, i_off = run(None, force=False)
saved = be.WINNER.pop("tech_rebound")
try:
    o_none, i_none = run(None)
finally:
    be.WINNER["tech_rebound"] = saved
check(tw(o_off) == tw(o_none) and i_off["rebound"] == [] and i_off["ledger"]["rebound"] == [],
      "trigger off: the same orders as with no sleeve at all", (tw(o_off), tw(o_none)))

# 2) forced on: regime halving leaves ~49.5% idle; the sleeve takes it in 5 tech / comm names, <= 15% each, total <= 99%
o_on, i_on = run(None, force=True)
w_on = tw(o_on)
sl = i_on["rebound"]
main = {s: w for s, w in w_on.items() if s not in sl}
regime_off = sleeves.regime_scale(d, inp) < 1
if regime_off:
    check(len(sl) == 5 and all(sm.symbol_sector.get(s) == "Technology" for s in sl),
          "forced on: 5 Technology names", sl)
    check(all(s not in sm.do_not_buy for s in sl) and not (set(sl) & set(tw(o_off))), "sleeve: no do_not_buy, not in the main book", sl)
    check(max(w_on.values()) <= 0.15 + 1e-9 and sum(w_on.values()) <= 0.99 + 1e-6, "combined book: <= 15% each, <= 99% total",
          (max(w_on.values()), sum(w_on.values())))
    check(main == tw(o_off), "forced on: the main book is unchanged", (main, tw(o_off)))
    check(i_on["ledger"]["rebound"] == sorted(sl), "ledger lists the sleeve names", i_on["ledger"].get("rebound"))
else:
    check(sl == [] or sum(w_on.values()) <= 0.99 + 1e-6, "regime on today: no idle cash to use (sleeve <= nothing)", sl)

# 3) next Friday with the sleeve held: its names stay out of the main book; trigger off -> they are sold
if regime_off and sl:
    led = i_on["ledger"]
    held = {s: float(q) for s, q in led["halves"]["rs_short"]["shares"].items()}
    o_next, i_next = run(led, force=False, positions=held)
    w_next = tw(o_next)
    check(not (set(sl) & set(w_next)), "trigger off next Friday: every sleeve name is sold (no target)", w_next)
    sells = set(o_next.loc[o_next["Side"] == "SELL", "Symbol"])
    check(set(sl) <= sells, "trigger off next Friday: SELL orders for the sleeve names", sells)
    check({s: round(w, 4) for s, w in w_next.items()} == {s: round(w, 4) for s, w in tw(o_off).items()} or set(w_next) == set(tw(o_off)),
          "trigger off next Friday: the main book is the normal book", (w_next, tw(o_off)))
    o_keep, i_keep = run(led, force=True, positions=held)
    check(set(i_keep["rebound"]) == set(sl) and set(tw(o_keep)) == set(w_on),
          "trigger still on next Friday: the same sleeve kept, main book not absorbing it", (i_keep["rebound"], sl))
    check(not (set(sl) & sleeves.rebound_prev(None)) and sleeves.rebound_prev({"rebound": ["x"]}) == {"X"}, "rebound_prev helper")

# 4) fail safe: an error in the sleeve code skips the sleeve, main book and orders unchanged
orig_rt = sleeves.rebound_targets
def boom(*a, **k):
    raise RuntimeError("test failure")
sleeves.rebound_targets = boom
try:
    o_err, i_err = run(None, force=True)
finally:
    sleeves.rebound_targets = orig_rt
check(tw(o_err) == tw(o_off) and i_err["rebound"] == [], "fail safe: a sleeve error -> the normal book, no sleeve", tw(o_err))

# 5) a Mon-Thu run does nothing (not a rebalance day): the sleeve is not evaluated even with the trigger forced on
raw = sleeves.inputs()
mid = next((x for x in reversed(raw["close"].index) if not sleeves.full_day("rs_short", x)), None)
assert mid is not None, "no Mon-Thu session in the saved data"
# Ledger day must not be after the session being planned (plan() refuses a newer ledger).
prev_fri = next((x for x in reversed(raw["close"].index) if x <= mid and sleeves.full_day("rs_short", x)), None)
assert prev_fri is not None, "no Friday session before the Mon-Thu test day"
px_mid = {s: float(raw["close"].at[mid, s]) for s in raw["close"].columns if pd.notna(raw["close"].at[mid, s])}
led0 = copy.deepcopy(i_off["ledger"])
led0["day"] = prev_fri.date().isoformat()
held0 = {s: float(q) for s, q in led0["halves"]["rs_short"]["shares"].items()}
ft.rebound_trigger = lambda i, **k: pd.Series(True, index=i["close"].index)
try:
    o_mid, i_mid = sleeves.plan(mid, held0, EQ, px_mid, ledger=copy.deepcopy(led0), inp=raw, rebalance=False)
finally:
    ft.rebound_trigger = orig_trigger
check(not sleeves.half_day("rs_short", mid) and not i_mid["traded"]["rs_short"] and i_mid["rebound"] == []
      and not (o_mid["Side"].isin(["BUY", "SELL"])).any(),
      "a Mon-Thu run: no orders and no sleeve even with the trigger forced on", (str(mid.date()), i_mid["rebound"]))
if regime_off and sl:                                    # sleeve held midweek: kept as is (listed, not sold, nothing else traded)
    held_sl = {s: float(q) for s, q in i_on["ledger"]["halves"]["rs_short"]["shares"].items()}
    ft.rebound_trigger = lambda i, **k: pd.Series(False, index=i["close"].index)
    try:
        led_mid = copy.deepcopy(i_on["ledger"])
        led_mid["day"] = prev_fri.date().isoformat()
        o_mid2, i_mid2 = sleeves.plan(mid, held_sl, EQ, px_mid, ledger=led_mid, inp=raw, rebalance=False)
    finally:
        ft.rebound_trigger = orig_trigger
    check(i_mid2["rebound"] == sorted(sl) and not (o_mid2["Side"] == "SELL").any(),
          "a Mon-Thu run with the sleeve held: names stay in the ledger list, nothing sold (even with the trigger off)", i_mid2["rebound"])
check("Tech rebound sleeve" not in sleeves.summary_text(i_off) and "tech rebound sleeve:" in sleeves.summary_text(i_on if regime_off else {**i_off, "rebound": ["X"]}),
      "summary text names the sleeve only when it holds names")

# 6) early-close decision time is unchanged (11:00 AM CT on Fri Nov 27, 2026); the sleeve is part of the same plan()
check(be.is_early_close(pd.Timestamp("2026-11-27")) and be.decision_time_ct(pd.Timestamp("2026-11-27")) == (11, 0),
      "Fri Nov 27, 2026: early close, decision at 11:00 AM CT")

# 7) stretched-buy block on the sleeve (same as the main book)
if regime_off and sl:
    stretch = inp["stretched_live"].copy()
    main_off = set(tw(o_off))
    cands = ft.rebound_names(inp, d, exclude=main_off, n=sleeves.REBOUND_CANDIDATES,
                             sectors=tuple(W.get("sectors") or ("Technology",)))
    # Prefer a name that the unstretched forced-on plan actually bought.
    victim = next((s for s in sl if s in cands), cands[0] if cands else None)
    if victim is not None and d in stretch.index and victim in stretch.columns:
        stretch.at[d, victim] = True
        inp_st = {**inp, "stretched_live": stretch}
        ft.rebound_trigger = lambda i, **k: pd.Series(True, index=i["close"].index)
        try:
            o_st, i_st = sleeves.plan(d, {}, EQ, px, ledger=copy.deepcopy(None), inp=inp_st, rebalance=True)
        finally:
            ft.rebound_trigger = orig_trigger
        sl_st = i_st["rebound"]
        check(victim not in sl_st,
              "new sleeve buy that is stretched is skipped", (victim, sl_st))
        check(len(sl_st) == 5,
              "skipping a stretched new sleeve buy fills the slot with the next eligible name (no idle cash left unused)",
              sl_st)
        check(all(sm.symbol_sector.get(s) == "Technology" for s in sl_st),
              "replacement sleeve names are still Technology", sl_st)
        # Held stretched name is kept.
        led_held = i_on["ledger"]
        held_sh = {s: float(q) for s, q in led_held["halves"]["rs_short"]["shares"].items()}
        kept = sl[0]
        stretch2 = inp["stretched_live"].copy()
        if kept in stretch2.columns and d in stretch2.index:
            stretch2.at[d, kept] = True
        inp_kept = {**inp, "stretched_live": stretch2}
        ft.rebound_trigger = lambda i, **k: pd.Series(True, index=i["close"].index)
        try:
            o_k, i_k = sleeves.plan(d, held_sh, EQ, px, ledger=copy.deepcopy(led_held), inp=inp_kept, rebalance=True)
        finally:
            ft.rebound_trigger = orig_trigger
        check(kept in i_k["rebound"],
              "held sleeve name that goes stretched is kept (same as the main book)",
              (kept, i_k["rebound"]))

# 8) share counts use the decision-bar close even if a later live quote is passed in
if sl or tw(o_off):
    live_px = {s: (px[s] * 1.10 if s in px else 0.0) for s in px}
    ft.rebound_trigger = lambda i, **k: pd.Series(False, index=i["close"].index)
    try:
        o_dec, i_dec = sleeves.plan(d, {}, EQ, px, ledger=None, inp=inp, rebalance=True)
        o_hi, i_hi = sleeves.plan(d, {}, EQ, live_px, ledger=None, inp=inp, rebalance=True)
    finally:
        ft.rebound_trigger = orig_trigger
    def _tgt(o):
        m = o[o["Target_Weight_%"].fillna(0) > 0]
        return {r.Symbol: (round(float(r.Target_Shares), 4), round(float(r.Price), 4)) for r in m.itertuples()}
    check(_tgt(o_dec) == _tgt(o_hi),
          "plan() sizes shares at the decision-bar close, ignoring a 10% higher live quote",
          (_tgt(o_dec), _tgt(o_hi)))

# 9) display-only next-Friday preview includes sleeve names when the sleeve would be on
if regime_off and sl:
    saved_to_csv = sleeves.db.to_csv
    captured = []
    def _capture(df, path=None, *a, **k):
        captured.append(df)
        return df  # never write the live SQLite table
    sleeves.db.to_csv = _capture
    ft.rebound_trigger = lambda i, **k: pd.Series(True, index=i["close"].index)
    try:
        sleeves.write_strategy_picks(d, path=os.path.join(tempfile.mkdtemp(), "preview_picks.csv"),
                                     inp=inp, led=i_on["ledger"])
    finally:
        sleeves.db.to_csv = saved_to_csv
        ft.rebound_trigger = orig_trigger
    picks = captured[0] if captured else pd.DataFrame()
    prev = set(picks.loc[picks["Provisional_Weight"] > 0, "Symbol"].astype(str)) if len(picks) else set()
    check(set(sl) <= prev,
          "dashboard next-Friday preview (Provisional_Weight) includes sleeve names",
          (sorted(sl), sorted(prev)))

print("TECH REBOUND LIVE OK" if not FAIL else f"TECH REBOUND LIVE FAILURES ({len(FAIL)}): {FAIL}")
sys.exit(1 if FAIL else 0)

"""Missing Regime_On: the live main book fail-closes (hold, no rebalance) until the next
Friday with a known flag, which then resumes including a buy-back (Chirag t125u)."""
import copy
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ["STOCK_ANALYSIS_SLEEVE_LEDGER"] = os.path.join(tempfile.mkdtemp(), "sleeve_ledger.json")

import pandas as pd  # noqa: E402
import sleeves  # noqa: E402

FAIL = []

def check(ok, what, got=""):
    print(("PASS " if ok else "FAIL ") + what + ("" if ok else f"  ({got})"))
    if not ok:
        FAIL.append(what)

inp0 = sleeves.inputs()
d, inp0 = sleeves.rebalance_inputs(None, inp0)
check(sleeves.regime_flag_known(d, inp0),
      "the latest decision day in the live inputs has a known Regime_On (baseline)", d.date())

# Self-contained ~49.5% book (what a known regime-off Friday leaves): 10 names, 4.95% each.
px = {s: float(inp0["close"].at[d, s]) for s in inp0["close"].columns if pd.notna(inp0["close"].at[d, s])}
w = sleeves.half_weights(sleeves.HALVES[0], d, inp0)
names = [s for s in w[w > 0].index if s in px][:10]
assert len(names) >= 8, f"not enough priced names to build a test book: {names}"
equity = 100000.0
pos = {s: (equity * 0.0495) / px[s] for s in names}
held_v = sum(pos[s] * px[s] for s in pos)
cash = equity - held_v
led = {"version": 4, "day": (d - pd.Timedelta(days=7)).date().isoformat(),
       "halves": {"rs_short": {"shares": dict(pos), "cash": cash, "value": equity,
                               "tags": sorted(pos), "rebalanced": True}},
       "rebound": []}

def plan_with(inp, **k):
    return sleeves.plan(d, pos, equity, px, ledger=copy.deepcopy(led), inp=inp, rebalance=True, **k)

# --- unknown flag: hold, no rebalance, sleeve state unchanged ---
known = inp0["regime_known"].copy()
known.loc[d] = False
inp_unk = {**inp0, "regime_known": known}
# Even if the boolean regime series is True (would look "on" after fillna), missing flag must hold.
reg_on = inp0["regime"].copy()
reg_on.loc[d] = True
inp_unk_on = {**inp_unk, "regime": reg_on}

import io
from contextlib import redirect_stdout
buf = io.StringIO()
with redirect_stdout(buf):
    o_unk, i_unk = plan_with(inp_unk_on)
log = buf.getvalue()
traded = (i_unk.get("traded") or {}).get("rs_short")
sides = set(o_unk.loc[o_unk["Side"].isin(["BUY", "SELL"]), "Symbol"]) if len(o_unk) else set()
held_after = (i_unk["ledger"]["halves"]["rs_short"]["shares"] if i_unk.get("ledger") else {})
check(traded is False and not sides,
      "missing Regime_On: no rebalance (no BUY/SELL), even if the filled regime series says on",
      (traded, sorted(sides), log[-300:]))
check("REGIME UNKNOWN" in log and "main book held" in log,
      "missing Regime_On is logged clearly", log)
# Ledger keeps the same names/shares (hold). Allow tiny float rounding on copy.
check(set(held_after) == set(pos) and all(round(float(held_after[s]), 4) == round(pos[s], 4) for s in pos),
      "missing Regime_On: holdings unchanged (no bad state, no silent halve or buy-up)",
      (held_after, pos))
check((i_unk["ledger"].get("rebound") or []) == (led.get("rebound") or []),
      "missing Regime_On: sleeve list unchanged", i_unk["ledger"].get("rebound"))
check(i_unk["ledger"].get("halves", {}).get("rs_short", {}).get("rebalanced") is False,
      "missing Regime_On: ledger is not marked rebalanced")

# --- next Friday with a known ON flag: resumes and buys back toward a full book ---
inp_on = {**inp0, "regime": reg_on, "regime_known": inp0["regime_known"]}
# Ensure known is True for d (it is in the live baseline; set explicitly).
k_on = inp_on["regime_known"].copy()
k_on.loc[d] = True
inp_on = {**inp_on, "regime_known": k_on}
o_on, i_on = plan_with(inp_on)
traded_on = (i_on.get("traded") or {}).get("rs_short")
tgt = o_on[o_on["Target_Weight_%"].fillna(0) > 0]
invested_on = float(tgt["Target_Weight_%"].sum()) if len(tgt) else 0.0
buys = o_on[o_on["Side"] == "BUY"] if len(o_on) else o_on
# Current book is ~50% when the real regime was off; a known ON day should target ~99%.
# If the snapshot were already a full book, there may be no buys — still must be marked traded
# and invested near 99%.
check(traded_on is True,
      "next Friday with a known regime-on flag resumes (rebalanced=True)", traded_on)
check(invested_on > 80.0,
      "known regime-on: main book buys back toward a full ~99% book (not left at the halved size)",
      invested_on)
if held_v / equity < 0.7:
    check(len(buys) > 0 or invested_on >= 90.0,
          "known regime-on after a halved book: buy-back orders or a ~99% target",
          (len(buys) if len(o_on) else 0, invested_on))

# --- known OFF still halves (or stays halved); does not get stuck ---
reg_off = inp0["regime"].copy()
reg_off.loc[d] = False
k_off = inp0["regime_known"].copy()
k_off.loc[d] = True
o_off, i_off = plan_with({**inp0, "regime": reg_off, "regime_known": k_off})
tgt_off = o_off[o_off["Target_Weight_%"].fillna(0) > 0]
invested_off = float(tgt_off["Target_Weight_%"].sum()) if len(tgt_off) else 0.0
check(sleeves.regime_flag_known(d, {**inp0, "regime_known": k_off}) and 40.0 <= invested_off <= 60.0,
      "known regime-off still targets a halved book (~49.5%)", invested_off)

print("REGIME UNKNOWN OK" if not FAIL else f"REGIME UNKNOWN FAILURES ({len(FAIL)}): {FAIL}")
sys.exit(1 if FAIL else 0)

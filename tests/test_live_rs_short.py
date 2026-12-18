"""Live rules (current: Fri Dec 18, 2026 Dec 18 equal 10/21/63 + no sector cap; skip-stretched from Fri Nov 6):
100% "Short-term relative strength, skip stretched buys", exactly its forward_test line
(+ the no-idle-cash fill). Mocked: no broker calls, the ledger is a temp file."""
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
import paper_trade as pt  # noqa: E402
import sleeves  # noqa: E402

FAIL = []
def check(ok, what, got=""):
    print(("PASS " if ok else "FAIL ") + what + ("" if ok else f"  ({got})"))
    if not ok:
        FAIL.append(what)

W = be.WINNER
check(W.get("halves") and W.get("sleeves") == {"rs_short": 1.0}, "WINNER = one sleeve, RS short-term 100%", W.get("sleeves"))
check(be.winner_label(90)[0] == "RS-S-U90" and be.winner_label(90)[1].startswith("Live: Short-term relative strength"), "tag / name", be.winner_label(90))
names = {c["name"] for c in ft.STRATEGIES}
check(ft.LIVE == sleeves.STRATEGY["rs_short"] and {ft.LIVE, ft.RS_FRIDAYS, ft.BLEND} <= names,
      "the live line is RS short-term; RS Fridays and the 50/50 stay as paper lines")
check(pt.MAX_ORDER_PCT == 0.15, "order backstop = 15% of equity (matches MAX_WEIGHT)")
check(sleeves.LEDGER_JSON.startswith(tempfile.gettempdir()) or "tmp" in sleeves.LEDGER_JSON, "test ledger is a temp file")

days = pd.date_range("2026-10-26", "2026-12-04")
kinds = {d.date().isoformat(): be.decision_kind(d) for d in days if be.decision_kind(d)}
fulls = sorted(k for k, v in kinds.items() if v == "full rebalance")
check(fulls[:6] == ["2026-10-30", "2026-11-06", "2026-11-13", "2026-11-20", "2026-11-27", "2026-12-04"],
      "full rebalance every Friday (Thanksgiving week: Fri Nov 27)", fulls)
check(set(kinds.values()) == {"full rebalance"} and "2026-11-10" not in kinds and "2026-10-31" not in kinds,
      "Friday only (Nov 8, 2026): Mon-Thu and weekends are no decision", kinds)

inp = sleeves.inputs()
d = inp["close"].index[-1]
px = {s: float(inp["close"].at[d, s]) for s in inp["close"].columns if pd.notna(inp["close"].at[d, s])}
orders, info = sleeves.plan(d, {}, 100000.0, px, ledger=None, inp=inp)
check(abs(info["values"]["rs_short"] - 100000) < 1, "switch: the sleeve = the whole equity", info["values"])
# Oct 29, 2026: live line has no defensive sleeve — top 10 only (~9.9% each after 99% scale)
import sector_mapping as sm
cfg = next(c for c in ft.STRATEGIES if c["name"] == ft.LIVE)
check(cfg.get("sleeve") is False, "live RS short-term sleeve=False (no defensive)", cfg.get("sleeve"))
_d, preview_inp = sleeves.rebalance_inputs(d, inp)
w = sleeves.half_weights("rs_short", _d, preview_inp)
forced = [s for s in sm.defensive if s in w.index and float(w[s]) > 0]
# a defensive name may still appear if it ranks in the top 10 on its own
top = set(sleeves.ranking("rs_short", _d, preview_inp).index[:20])
check(all(s in top for s in forced), "defensive names in targets only if they rank top 10 (or fill a stretched pick)", forced)
check(len(w[w > 0]) <= 10 and abs(float(w[w > 0].sum()) - 0.99) < 0.02,
      "at most 10 targets, ~99% invested whatever QQQ does (no half-cash mode from Dec 4, 2026)", (len(w[w > 0]), float(w[w > 0].sum())))
# A midweek first-run plan re-finalizes the carried Friday book; the next-Friday preview starts from a
# fresh winner_targets row, so membership can differ. Buys must follow the plan's own targets, and
# replace_blocked must be idempotent on that Friday preview (live and FT share finalize_book).
buys = orders[orders["Side"] == "BUY"].set_index("Symbol")
tw = info["targets"]["rs_short"]
check(set(buys.index) == set(tw) and all(abs(buys.at[s, "Est_Value"] - 100000 * tw[s]) < 0.02 * 100000 * 0.15
      for s in buys.index), "buys follow the plan targets x equity", buys["Est_Value"].to_dict())
# Idempotence is on the preview *book*: re-running finalize_book with those names treated as held
# (the FT path's prev_held) must return the same names and weights. The live ledger can differ from
# the FT historical book; an unheld stretched name (e.g. BIIB after a jump) is dropped only when it
# is not in that held set, which is not an idempotence failure.
held_book = set(w[w > 0].index)
rb = sleeves.replace_blocked_new_slots("rs_short", _d, list(w[w > 0].index), held_book, {}, px, preview_inp,
                                       10, float(w[w > 0].sum()))
check(set(rb) == set(w[w > 0].index) and all(abs(rb[s] - float(w[s])) < 1e-9 for s in rb),
      "replace_blocked is idempotent on the FT Friday preview (live and FT match)", (sorted(rb), sorted(w[w > 0].index)))
led = info["ledger"]
check(led["version"] == 4 and list(led["halves"]) == ["rs_short"] and led["halves"]["rs_short"]["cash"] >= -1, "v4 ledger, not overspent", led["halves"])
# do_not_sell / do_not_buy
o2, _ = sleeves.plan(d, {"ZZZ": 3.0}, 100000.0, {**px, "ZZZ": 10.0}, ledger=None, inp=inp, no_sell={"ZZZ": "x"})
check(o2.set_index("Symbol").at["ZZZ", "Side"] == "HOLD", "do_not_sell: an unclaimed holding is kept")
blk = next(iter(buys.index))
o3, _ = sleeves.plan(d, {}, 100000.0, px, ledger=None, inp=inp, no_buy={blk: "x"})
check(blk not in set(o3[o3["Side"] == "BUY"]["Symbol"]), "do_not_buy: never bought")

# Blocked new pick is replaced (not left as idle cash for that slot); total buy notional stays near the unblocked plan.
# Stretch leftover is different: held-stretched no-top-up leaves cash (see test_live_plan / band tests).
o4, i4 = sleeves.plan(d, {}, 100000.0, px, ledger=None, inp=inp, no_buy={blk: "x"})
b4 = o4[o4["Side"] == "BUY"]["Est_Value"].sum()
check(abs(b4 - orders[orders["Side"] == "BUY"]["Est_Value"].sum()) < 300,
      "blocked pick: replaced so buy notional stays near the unblocked plan", b4)
# equal-weight slot, then the 15% per-stock cap (excess stays cash)
from unittest import mock as _mock
_fake = __import__("pandas").Series([3.0, 2.0, 1.0], index=["A", "B", "D"])
with _mock.patch.object(sleeves, "ranking", return_value=_fake):
    slot = sleeves.replace_blocked_new_slots(
        "rs_short", d, ["A", "B", "C"], set(), {"C": "x"},
        {"A": 1, "B": 1, "C": 1, "D": 1}, inp, 3, 0.99)
check("C" not in slot and "D" in slot, "blocked new replaced", slot)
check(len(slot) == 3 and all(abs(v - 0.15) < 1e-12 for v in slot.values()),
      "replace_blocked: equal slots capped at MAX_WEIGHT 15%", slot)
check(not hasattr(sleeves, "fill_idle"), "fill_idle removed")

print("LIVE RS SHORT-TERM OK" if not FAIL else f"LIVE RS SHORT-TERM FAILURES ({len(FAIL)}): {FAIL}")
sys.exit(1 if FAIL else 0)

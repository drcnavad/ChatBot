"""Kill switch (trading_pause.py, Chirag Dec 17, 2026): with Reports/TRADING_PAUSED present no order path sends anything."""
import os
import sys
import tempfile
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import isolate  # noqa: F401,E402
_d = tempfile.mkdtemp(prefix="sa_pause_")
os.environ["STOCK_ANALYSIS_PAUSE_FILE"] = os.path.join(_d, "TRADING_PAUSED")
import trading_pause as tp  # noqa: E402

fails = []
def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)

class NoOrders:
    """A client that fails the test if anything tries to place an order."""
    def submit_order(self, *a, **k):
        raise AssertionError("an order was sent while paused")
    def get_clock(self):
        class C: is_open = True
        return C()

check("not paused without the file", not tp.is_paused())
tp.main(["on", "test pause"])
check("paused after 'on'", tp.is_paused() and "test pause" in tp.paused_reason())

import run_all  # noqa: E402
CT = run_all.CT
now = datetime(2026, 12, 18, 14, 35, tzinfo=CT)                      # a Friday decision slot
D, how, why = run_all.decision_gate(now, {}, scheduled=True)
check("run_all --trade: no decision while paused", D is None and how is None and "PAUSED" in why)
ok, reason, inv = run_all.fill_check_allowed(datetime(2026, 12, 18, 10, 0, tzinfo=CT))
check("run_all --fill-check: not allowed while paused", ok is False and "PAUSED" in reason and inv is False)

import paper_trade  # noqa: E402
for fn, args in ((paper_trade.auto_trade, ()), (paper_trade.complete_unfilled_orders, ()),
                 (paper_trade.submit_paper, ([],)), (paper_trade.submit_paper_extended, ([],))):
    try:
        fn(*args)
        check(f"paper_trade.{fn.__name__} raises", False)
    except tp.TradingPaused:
        check(f"paper_trade.{fn.__name__} raises", True)

import target_sells  # noqa: E402
o, note = target_sells._submit(NoOrders(), "ZZZ", 1, 10.0, "cid", dry_run=False)
check("target_sells._submit sends nothing", o is None and "paused" in note)

import manual_trade  # noqa: E402
e = manual_trade.run("BUY", "ZZZ", amount=100, client=NoOrders(), quote=lambda s, side: {"limit": 10.0, "ask": 10.0})
check("manual_trade.run refused", str(e.get("status", "")).startswith("refused") and "PAUSED" in e["status"])

from chatbot import core  # noqa: E402
ok, msg = core.execute({"kind": "order", "side": "buy", "symbol": "ZZZ", "qty": 1}, "0000", client=NoOrders(),
                       verify=lambda pin: (True, ""))
check("chat order refused", ok is False and "PAUSED" in msg)

tp.main(["off"])
check("resumed after 'off'", not tp.is_paused())
ok, reason, inv = run_all.fill_check_allowed(datetime(2026, 12, 18, 10, 0, tzinfo=CT))
check("fill check back to normal after 'off'", "PAUSED" not in reason)

print(f"{len(fails)} failed" if fails else "ALL PASSED")
sys.exit(1 if fails else 0)

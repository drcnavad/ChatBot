"""Friday limit buys + Monday cancel (place_ah_buys / cancel_ah_buys) and auto_trade sells_only / buys_only - fake broker
only (no Alpaca account, no network).

Covered: limit = ref x (1 - discount) rounded down to the cent, whole shares, GTC + extended hours, a deterministic client
id; the batch is cut to buying power (1% cushion); dry run sends and saves nothing; cancel_due cancels only rows past
cancel_at, keeps a filled row as filled, and keeps a row whose cancel is not confirmed for the next run; sells_only
hands the planned BUYs back in meta['deferred_buys']; buys_only drops the SELLs and does not count their proceeds.

Run: cd <folder> && python3 tests/test_friday_limit_buys.py"""
import isolate  # noqa: E402,F401  first: every Reports/ file a test writes goes to temp paths
import json
import os
import sys
import tempfile
import types
from datetime import datetime
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]
os.chdir(ROOT)
sys.modules["dotenv"] = types.SimpleNamespace(load_dotenv=lambda *a, **k: None)   # .env is never read

import pandas as pd
from alpaca.trading.enums import OrderSide, TimeInForce

import cancel_ah_buys
import paper_trade as pt
import place_ah_buys

CT = ZoneInfo("America/Chicago")
PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(("PASS " if cond else "FAIL ") + name + (f" ({detail})" if detail and not cond else ""))


class Broker:
    def __init__(self, bp=100_000.0, cancel_works=True):
        self.bp, self.orders, self.submitted, self.canceled, self.cancel_works = bp, {}, [], [], cancel_works

    def get_account(self): return types.SimpleNamespace(buying_power=str(self.bp))
    def get_order_by_id(self, oid): return self.orders[oid]

    def submit_order(self, req):
        self.submitted.append(req)
        o = types.SimpleNamespace(id=f"o{len(self.submitted)}", status="new", filled_qty="0")
        self.orders[o.id] = o
        return o

    def cancel_order_by_id(self, oid):
        self.canceled.append(oid)
        if self.cancel_works:
            self.orders[oid].status = "canceled"


pt._wait_terminal = lambda client, oid, **k: client.orders[oid].status in pt.TERMINAL_STATUSES
FRI = datetime(2026, 12, 18, 14, 45, tzinfo=CT)
MON_830 = datetime(2026, 12, 21, 8, 30, tzinfo=CT)

# ------------------------------------------------------------------ place_limit_buys
state = os.path.join(tempfile.mkdtemp(), "ah.json")
b = Broker()
rows = place_ah_buys.place_limit_buys(b, [{"symbol": "aaa", "qty": 10.7, "ref": 100.0},
                                          {"symbol": "BBB", "qty": 3, "ref": 33.337}],
                                      0.01, MON_830, "live-gtc", path=state)
r0 = b.submitted[0]
check("limit = ref x 0.99 rounded down (100 -> 99.00, 33.337 -> 33.00)",
      [r.limit_price for r in b.submitted] == [99.0, 33.0], [r.limit_price for r in b.submitted])
check("whole shares (10.7 -> 10)", r0.qty == 10, r0.qty)
check("GTC + extended hours BUY", r0.time_in_force == TimeInForce.GTC and r0.extended_hours is True
      and r0.side == OrderSide.BUY)
check("client id live-gtc-YYYYMMDD-BUY-SYM", r0.client_order_id.startswith("live-gtc-") and
      r0.client_order_id.endswith("-BUY-AAA"), r0.client_order_id)
saved = json.load(open(state))["orders"]
check("both saved with cancel_at", len(saved) == 2 and all(o["cancel_at"] == MON_830.isoformat() for o in saved))

b = Broker(bp=1400.0)
rows = place_ah_buys.place_limit_buys(b, [{"symbol": "AAA", "qty": 10, "ref": 100.0},
                                          {"symbol": "BBB", "qty": 10, "ref": 100.0}],
                                      0.01, MON_830, "live-gtc", path=os.path.join(tempfile.mkdtemp(), "ah.json"))
check("buying power cut: $1,400/1.01 fits 14 x $99 -> AAA 10, BBB 4",
      [r["qty"] for r in rows] == [10, 4], [r["qty"] for r in rows])
b = Broker(bp=50.0)
rows = place_ah_buys.place_limit_buys(b, [{"symbol": "AAA", "qty": 3, "ref": 100.0}], 0.01, MON_830, "live-gtc",
                                      path=os.path.join(tempfile.mkdtemp(), "ah.json"))
check("not one share fits -> SKIP, nothing sent", rows[0]["status"].startswith("SKIP") and not b.submitted)
dry = os.path.join(tempfile.mkdtemp(), "ah.json")
b = Broker()
place_ah_buys.place_limit_buys(b, [{"symbol": "AAA", "qty": 3, "ref": 100.0}], 0.01, MON_830, "x", dry_run=True, path=dry)
check("dry run: nothing sent, nothing saved", not b.submitted and not os.path.exists(dry))

# ------------------------------------------------------------------ cancel_due
b = Broker()
place_ah_buys.place_limit_buys(b, [{"symbol": "AAA", "qty": 1, "ref": 100.0}, {"symbol": "BBB", "qty": 1, "ref": 100.0}],
                               0.01, MON_830, "live-gtc", path=state)
st = json.load(open(state))
st["orders"].append({"symbol": "LATER", "order_id": "x", "qty": 1, "cancel_at": "2026-12-28T08:30:00-06:00"})
json.dump(st, open(state, "w"))
b.orders["o2"].status, b.orders["o2"].filled_qty = "filled", "1"
res, still = cancel_ah_buys.cancel_due(b, now=FRI, path=state)
check("before cancel_at: nothing touched", res == [] and not b.canceled)
res, still = cancel_ah_buys.cancel_due(b, now=MON_830, path=state)
check("at cancel_at: open AAA canceled, filled BBB not canceled", b.canceled == ["o1"] and not still, b.canceled)
done = {o["symbol"]: o for o in json.load(open(state))["orders"]}
check("rows marked done with final status", done["AAA"]["final"] == "canceled" and done["BBB"]["final"] == "filled"
      and done["BBB"]["filled_qty"] == 1.0)
check("a later batch stays open", not done["LATER"].get("done"))
check("re-run: nothing more due", cancel_ah_buys.cancel_due(b, now=MON_830, path=state) == ([], []))

b = Broker(cancel_works=False)
s2 = os.path.join(tempfile.mkdtemp(), "ah.json")
place_ah_buys.place_limit_buys(b, [{"symbol": "AAA", "qty": 1, "ref": 100.0}], 0.01, MON_830, "live-gtc", path=s2)
res, still = cancel_ah_buys.cancel_due(b, now=MON_830, path=s2)
check("cancel not confirmed -> still open, row kept for the next run",
      still == ["AAA"] and not json.load(open(s2))["orders"][0].get("done"))

# ------------------------------------------------------------------ auto_trade sells_only / buys_only (past 7 PM: staged)
def plan():
    return pd.DataFrame([{"Symbol": "AAA", "Side": "SELL", "Shares": 10, "Price": 100.0, "Est_Value": 1000.0, "Target_Shares": 0},
                         {"Symbol": "BBB", "Side": "BUY", "Shares": 5, "Price": 50.0, "Est_Value": 250.0, "Target_Shares": 5}])

seen_bp, seen_rank = [], []
for k, v in dict(check_signal_freshness=lambda **k: "2026-12-18",
                 get_live_positions_and_equity=lambda: ({"AAA": 10}, 100000.0, 5000.0, 5000.0),
                 _past_evening_cutoff=lambda: True, current_prices=lambda s: {},
                 plan_orders=lambda *a, **k: (seen_rank.append(k.get("live_rank")), plan(),
                                              {"source": "auto", "as_of": "2026-12-18"}, pd.DataFrame())[1:],
                 apply_buying_power_guard=lambda o, bp, **k: (seen_bp.append(bp), o)[1],
                 _todays_recorded_orders=lambda *a, **k: set(), log_event=lambda *a, **k: None,
                 reconcile_positions=lambda *a, **k: (pd.DataFrame(), True)).items():
    setattr(pt, k, v)
pt.PENDING_ORDERS_JSON = os.path.join(tempfile.mkdtemp(), "live_pending_orders.json")
_o, meta, res = pt.auto_trade(log_csv=None, decision=pd.Timestamp("2026-12-18"), sells_only=True)
check("sells_only: BUYs handed back in meta['deferred_buys']",
      meta.get("deferred_buys") == [{"symbol": "BBB", "qty": 5.0, "price": 50.0}], meta.get("deferred_buys"))
check("sells_only: only the SELL staged",
      set(res.loc[res["Status"].str.contains("STAGED"), "Symbol"]) == {"AAA"}, res.to_string())
check("sells_only: sell proceeds count for the BUY sizing", seen_bp[-1] == 6000.0, seen_bp)

pt.PENDING_ORDERS_JSON = os.path.join(tempfile.mkdtemp(), "live_pending_orders.json")
_o, meta, res = pt.auto_trade(log_csv=None, decision=pd.Timestamp("2026-12-18"), buys_only=True, defer_buys=False)
check("buys_only: SELL skipped, BUY staged",
      res.set_index("Symbol").loc["AAA", "Status"].startswith("SKIPPED: Monday buys only")
      and "STAGED" in res.set_index("Symbol").loc["BBB", "Status"], res.to_string())
check("buys_only: sized on cash only (no sell proceeds)", seen_bp[-1] == 5000.0, seen_bp)
check("buys_only: no deferred_buys", "deferred_buys" not in meta)
check("only the Monday buys re-rank on live prices (live_rank)", seen_rank == [False, True], seen_rank)
staged = json.load(open(pt.PENDING_ORDERS_JSON))["orders"]
check("Monday BUY rows carry rerank (the fill check re-checks the live top 10)",
      [(o["symbol"], o.get("rerank")) for o in staged] == [("BBB", True)], staged)

print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
sys.exit(1 if FAIL else 0)

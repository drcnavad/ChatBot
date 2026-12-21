"""GTC + extended-hours limit buys below a reference price, canceled at a set CT time (REAL MONEY unless --dry-run).

Two users:
  * run_all Friday decision (WINNER buy_after): after the sells, every planned BUY goes out WINNER['buy_limit_discount']
    below the live price; unfilled ones are canceled at the next session's 8:30 AM CT, before the 8:35 Monday rebalance.
  * manual weekend batches (~9.9% of equity per name, limit = last close x (1 - discount%)):
      python place_ah_buys.py APP CVNA META --discount 1.5 --cancel 2026-12-21T08:30
      python place_ah_buys.py --from-picks --discount 1.5 --cancel 2026-12-21T08:30 [--dry-run]

Whole shares (Alpaca fractional orders must be DAY). Rows -> Reports/manual_ah_buys.json, each with its cancel_at;
launchd com.stockanalysis.cancel-ah-buys (cancel_ah_buys.py, Mon-Fri 8:30 AM CT + every 30 min) cancels what is due.
"""
import argparse
import json
import math
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.abspath(__file__))
REPORTS = os.path.join(ROOT, "Reports")
STATE = os.environ.get("STOCK_ANALYSIS_AH_BUYS") or os.path.join(REPORTS, "manual_ah_buys.json")
CT = ZoneInfo("America/Chicago")
DEFAULT_SLOT = 0.099


def load_state(path=None):
    path = path or STATE
    if not os.path.exists(path):
        return {"orders": []}
    with open(path) as f:
        return json.load(f)


def save_state(state, path=None):
    path = path or STATE
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, path)


def place_limit_buys(client, rows, discount, cancel_at, source, dry_run=False, path=None):
    """rows [{symbol, qty, ref}]: one GTC + extended-hours BUY each at ref x (1 - discount), rounded down to the cent, in
    whole shares, cut so the batch fits buying power (1% cushion). Placed rows are saved with cancel_at. Returns all rows."""
    import paper_trade as pt
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import LimitOrderRequest
    now = datetime.now(CT)
    free = float(client.get_account().buying_power) / (1 + pt.CASH_CUSHION)
    out = []
    for r in rows:
        sym = str(r["symbol"]).upper()
        limit = math.floor(float(r["ref"]) * (1 - discount) * 100) / 100
        qty = min(int(float(r["qty"])), int(free // limit))
        row = {"symbol": sym, "ref": round(float(r["ref"]), 4), "limit": limit, "qty": qty, "value": round(qty * limit, 2),
               "client_order_id": f"{source}-{now:%Y%m%d}-BUY-{pt._id_symbol(sym)}"[:48], "order_id": None,
               "source": source, "placed_at": now.isoformat(timespec="seconds"),
               "cancel_at": cancel_at.isoformat(timespec="seconds")}
        if qty < 1:
            row["status"] = "SKIP: not one whole share fits the cash"
        elif dry_run:
            row["status"] = "dry run: not sent"
        else:
            try:
                o = client.submit_order(LimitOrderRequest(
                    symbol=sym, qty=qty, limit_price=limit, side=OrderSide.BUY, time_in_force=TimeInForce.GTC,
                    extended_hours=True, client_order_id=row["client_order_id"]))
                row.update(order_id=str(o.id), status=f"submitted ({getattr(o.status, 'value', o.status)})")
                free -= qty * limit
            except Exception as e:
                row["status"] = f"FAILED: {str(e)[:200]}"
        out.append(row)
        print(f"  {sym}: ref ${row['ref']:,.2f} limit ${limit:,.2f} x {qty} = ${row['value']:,.2f} -> {row['status']}")
    if not dry_run:
        state = load_state(path)
        state["orders"] = [o for o in state.get("orders", []) if not o.get("done")] + [r for r in out if r["order_id"]]
        save_state(state, path)
    return out


def _from_picks(n=10):
    import db
    p = db.read_csv(os.path.join(REPORTS, "strategy_picks.csv"))
    w = "Provisional_Weight" if "Provisional_Weight" in p.columns else "Strategy_Weight"
    t = p.loc[p[w].fillna(0) > 0]
    return [str(s).upper() for s in t["Symbol"].head(n)]


def _closes(symbols):
    import yfinance as yf
    return {s: float(yf.Ticker(s).history(period="5d")["Close"].iloc[-1]) for s in symbols}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("symbols", nargs="*", help="tickers (or use --from-picks)")
    ap.add_argument("--from-picks", action="store_true", help="provisional top-N from strategy_picks.csv")
    ap.add_argument("--n", type=int, default=10, help="with --from-picks: how many (default 10)")
    ap.add_argument("--discount", type=float, default=1.5, help="percent below the last close (default 1.5)")
    ap.add_argument("--slot", type=float, default=DEFAULT_SLOT, help="fraction of equity per name (default 0.099)")
    ap.add_argument("--cancel", required=True, metavar="YYYY-MM-DDTHH:MM", help="CT time to cancel unfilled orders")
    ap.add_argument("--dry-run", action="store_true", help="plan only; nothing sent or saved")
    a = ap.parse_args(argv)
    symbols = _from_picks(a.n) if a.from_picks else [s.upper() for s in a.symbols]
    if not symbols:
        ap.error("pass symbols or --from-picks")
    cancel_at = datetime.fromisoformat(a.cancel).replace(tzinfo=CT)
    now = datetime.now(CT)
    if cancel_at <= now:
        ap.error(f"cancel time {cancel_at:%a %b %d %H:%M} CT is not in the future")

    import manual_trade as mt
    import paper_trade as pt
    import trading_pause
    if not a.dry_run and trading_pause.is_paused() and not trading_pause.manual_override():
        raise SystemExit(f"paused: {trading_pause.paused_reason()}")
    client = pt.paper_trading_client()
    eq = float(client.get_account().equity)
    closes = _closes(symbols)
    print(f"{now:%a %b %d %-I:%M %p} CT | equity ${eq:,.2f} | GTC+extended at close - {a.discount:g}% | "
          f"cancel {cancel_at:%a %b %d %-I:%M %p} CT" + (" | DRY RUN" if a.dry_run else ""))
    rows = [{"symbol": s, "ref": closes[s], "qty": a.slot * eq / (closes[s] * (1 - a.discount / 100))} for s in symbols]
    placed = place_limit_buys(client, rows, a.discount / 100, cancel_at, "manual-ah", dry_run=a.dry_run)
    for r in placed:
        mt.log({"action": "buy", "dry_run": a.dry_run, **r,
                "note": f"GTC+extended {a.discount:g}% below close; canceled {cancel_at:%Y-%m-%d %H:%M} CT if unfilled"})
    print(f"\n{sum(1 for r in placed if r['order_id'])}/{len(symbols)} submitted. State: {STATE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Cancel the GTC + extended-hours buys in Reports/manual_ah_buys.json whose cancel_at has passed (place_ah_buys.py).

Run by launchd com.stockanalysis.cancel-ah-buys (Mon-Fri 8:30 AM CT + every 30 min) and by run_all before the 8:35 AM
Monday rebalance (so a Friday limit buy can never fill beside Monday's buys). Safe to re-run.
  python cancel_ah_buys.py
"""
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from place_ah_buys import load_state, save_state

CT = ZoneInfo("America/Chicago")


def cancel_due(client=None, now=None, path=None):
    """Cancel every saved buy whose cancel_at has passed and confirm it is terminal. Returns (results, symbols still open):
    a row whose cancel is not confirmed stays in the file for the next run."""
    import paper_trade as pt
    now = now or datetime.now(CT)
    state = load_state(path)
    due = [o for o in state.get("orders", []) if not o.get("done") and datetime.fromisoformat(o["cancel_at"]) <= now]
    results, still_open = [], []
    for row in due:
        client = client or pt.paper_trading_client()
        sym, oid = row["symbol"], row["order_id"]
        o = client.get_order_by_id(oid)
        st = str(getattr(o.status, "value", o.status)).lower()
        if st not in pt.TERMINAL_STATUSES:
            client.cancel_order_by_id(oid)
            if not pt._wait_terminal(client, oid):
                still_open.append(sym)
                results.append({"symbol": sym, "order_id": oid, "status": f"cancel NOT confirmed (was {st})"})
                continue
            o = client.get_order_by_id(oid)
        filled = float(o.filled_qty or 0)
        row.update(done=True, final=str(getattr(o.status, "value", o.status)).lower(), filled_qty=filled)
        results.append({"symbol": sym, "order_id": oid, "status": f"{row['final']} (filled {filled:g} of {row['qty']})"})
    if due:
        save_state(state, path)
    return results, still_open


def main():
    now = datetime.now(CT)
    results, still_open = cancel_due(now=now)
    for r in results:
        print(f"  {r['symbol']}: {r['status']}")
    print(f"{now:%a %b %d %-I:%M %p} CT: {len(results)} due" + (f", NOT confirmed: {', '.join(still_open)}" if still_open else ""))
    return 1 if still_open else 0


if __name__ == "__main__":
    sys.exit(main())

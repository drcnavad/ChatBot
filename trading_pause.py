"""Kill switch for every order the bot sends on the LIVE Alpaca account (Chirag, Dec 17, 2026).

While the flag file Reports/TRADING_PAUSED exists, nothing places orders by itself: the Friday rebalance
(run_all.py --trade), the morning fill check (--fill-check), earnings_stop.py, target_sells.py, manual_trade.py
buy/sell (and its replacement buy) and the dashboard chat's order tool all log and skip. Monitoring keeps running:
signal refresh, forward_test.py --record after the close, paper strategies, leaderboard, trade audit, dashboard.

Pause:   python trading_pause.py on "reason"
Resume:  python trading_pause.py off          (or delete Reports/TRADING_PAUSED)
Status:  python trading_pause.py status
manual_trade.py may still be run on purpose while paused with STOCK_ANALYSIS_ALLOW_PAUSED=1 (explicit request only).
"""
import os
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
PAUSE_FILE = os.environ.get("STOCK_ANALYSIS_PAUSE_FILE") or os.path.join(ROOT, "Reports", "TRADING_PAUSED")


class TradingPaused(RuntimeError):
    """Raised by guard() when an order path runs while trading is paused."""


def paused_reason(path=None):
    """Plain text why trading is paused, or None when it is not."""
    p = path or PAUSE_FILE
    if not os.path.exists(p):
        return None
    try:
        with open(p) as f:
            note = f.read().strip().splitlines()
    except OSError:
        note = []
    note = note[0][:200] if note else "no reason given"
    return f"live trading PAUSED ({os.path.basename(p)}: {note}) - no orders are sent until it is removed"


def is_paused(path=None):
    return paused_reason(path) is not None


def manual_override():
    """True when a manual_trade.py run was explicitly allowed while paused (STOCK_ANALYSIS_ALLOW_PAUSED=1)."""
    return os.environ.get("STOCK_ANALYSIS_ALLOW_PAUSED") == "1"


def guard(source, path=None):
    """Raise TradingPaused (after printing one line) when trading is paused."""
    why = paused_reason(path)
    if why:
        print(f"{source}: {why}", flush=True)
        raise TradingPaused(f"{source}: {why}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "status"
    if cmd == "on":
        note = " ".join(argv[1:]) or "paused by hand"
        os.makedirs(os.path.dirname(PAUSE_FILE), exist_ok=True)
        with open(PAUSE_FILE, "w") as f:
            f.write(f"{note} (since {datetime.now():%Y-%m-%d %H:%M})\n")
    elif cmd == "off":
        if os.path.exists(PAUSE_FILE):
            os.remove(PAUSE_FILE)
    elif cmd != "status":
        print("usage: trading_pause.py on [reason] | off | status")
        return 2
    print(paused_reason() or "live trading is ON (no pause file)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

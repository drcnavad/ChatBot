"""Broker-client helpers shared by target_sells.py and earnings_stop.py (the two live-order jobs). Imports are lazy, so
importing this module never loads or touches Alpaca; each call builds a fresh client exactly as before. Both jobs import
these names, so a test that replaces target_sells.account / earnings_stop.trading_client still works (call sites look the
name up in their own module)."""


def account():
    """Read-only live-account view (alpaca_paper.PaperAccount)."""
    import alpaca_paper as ap
    return ap.PaperAccount()


def trading_client():
    """The live trading client used to send orders (paper_trade.paper_trading_client)."""
    import paper_trade as pt
    return pt.paper_trading_client()

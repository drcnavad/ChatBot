"""_num: float(x), or nan when x is missing, non-numeric or non-finite. The one float parser every account view adapts
(trade_audit, holdings, sleeves, paper_trade._safe_number). It lived in tax_lots.py until the tax view was removed (Dec 12, 2026)."""
import math


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else math.nan
    except (TypeError, ValueError):
        return math.nan

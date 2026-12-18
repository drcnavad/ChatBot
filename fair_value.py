"""Fair-value composite used by the dashboard quarterly charts (and kept in sync with
company_report_processing.ipynb cell 5). Change the formula here first, then mirror any
vectorized notebook export that still computes the latest-quarter columns for Excel."""
from __future__ import annotations

import numpy as np

R_DISC, G_TERM, YEARS = 0.09, 0.025, 5
PROFIT_WEIGHTS = {"pe": 0.25, "growth_pe": 0.15, "pb": 0.15, "graham": 0.15, "dcf": 0.30}
UNPROF_WEIGHTS = {"pb": 0.35, "ps": 0.25, "dcf": 0.40}
NEAR_ZERO_EPS_PCT = 0.5  # EPS under 0.5% of price (P/E > 200) skipped for EPS methods


def _f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def dcf_price(oe_ps, rate):
    if not (oe_ps > 0):
        return np.nan
    fcf, pv = float(oe_ps), 0.0
    for t in range(1, YEARS + 1):
        fcf *= 1 + rate
        pv += fcf / (1 + R_DISC) ** t
    return pv + fcf * (1 + G_TERM) / (R_DISC - G_TERM) / (1 + R_DISC) ** YEARS


def fair_value_quarter(q, price, med_pe, med_pb, med_ps, fx=1.0):
    """(composite, low, high) for one quarter row `q`. NaNs when it cannot be derived.
    Amounts converted to USD with fx; near-zero EPS skips EPS methods; methods outside
    0.25x–4x the median of methods are dropped (price-free)."""
    fx = fx if np.isfinite(fx) and fx > 0 else 1.0
    eps_raw = _f(q.get("TTM_EPS")) * fx
    bvps = _f(q.get("BVPS")) * fx
    eps_g = _f(q.get("EPSGrowth_YoY"))
    rps = _f(q.get("TTM_RevenuePerShare")) * fx
    shares = _f(q.get("CommonStockSharesOutstanding"))
    ni = _f(q.get("TTM_NetIncome")) * fx
    oi = _f(q.get("TTM_OperatingIncome")) * fx
    rev_g = _f(q.get("RevenueGrowth_YoY"))
    near_zero = eps_raw > 0 and eps_raw < NEAR_ZERO_EPS_PCT / 100 * price
    eps = np.nan if near_zero else eps_raw
    m = {
        "pe": eps * med_pe if eps > 0 else np.nan,
        "growth_pe": eps * float(np.clip(np.clip(eps_g, 0, 20) * 2, 8, 35)) if eps > 0 and eps_g > 0 else np.nan,
        "pb": bvps * med_pb,
        "ps": rps * med_ps,
        "graham": float(np.sqrt(max(22.5 * eps * bvps, 0))) if eps > 0 and bvps > 0 else np.nan,
    }
    oe = ni if ni > 0 else (oi * 0.70 if oi > 0 else np.nan)
    g = rev_g if np.isfinite(rev_g) else eps_g
    rate = float(np.clip(g, -5, 15)) / 100 if np.isfinite(g) else 0.03
    m["dcf"] = dcf_price(oe / shares, rate) if shares > 0 and np.isfinite(oe) else np.nan
    profitable = eps > 0
    w = PROFIT_WEIGHTS if profitable else UNPROF_WEIGHTS
    picked = {k: m[k] for k in w if np.isfinite(m[k]) and m[k] > 0}
    if len(picked) >= 3:
        med = float(np.median(list(picked.values())))
        picked = {k: x for k, x in picked.items() if 0.25 * med <= x <= 4.0 * med}
    if not picked:
        mid = low = high = np.nan
    else:
        mid = sum(v * w[k] for k, v in picked.items()) / sum(w[k] for k in picked)
        low, high = min(picked.values()), max(picked.values())
    if not profitable:
        floor = m["pb"] * 0.5 if np.isfinite(m["pb"]) else 0.0
        mid = max(0.0 if not np.isfinite(mid) else mid, floor)
        if mid <= 0:
            return np.nan, np.nan, np.nan
        low = mid if not np.isfinite(low) else min(low, mid)
        high = mid if not np.isfinite(high) else max(high, mid)
    return (round(mid, 2), round(low, 2), round(high, 2)) if np.isfinite(mid) and mid > 0 else (np.nan, np.nan, np.nan)

"""Stock rating panel (Stock Analysis tab) and the ranked list of every stock: ratings.py's multi-factor scorecard.

Display only: for Chirag's own decisions, separate from the trading bot (never feeds signals, picks or orders)."""
import math
import os

import numpy as np
import pandas as pd
import streamlit as st

import db
import ratings as R
from dashboard.style import BAD, CAUTION, GOOD, INK, esc, show_html, table

BADGE = {"Strong Buy": "sa-badge-bull", "Buy": "sa-badge-bull", "Hold": "sa-badge-hold",
         "Sell": "sa-badge-bear", "Strong Sell": "sa-badge-bear"}

def _key():
    """Cache key: changes when bars, the company workbook, earnings dates or analyst data change."""
    xlsx = os.path.join(db.REPORTS, "complete_company_analysis.xlsx")
    return (db.bars_mtime(), os.path.getmtime(xlsx) if os.path.exists(xlsx) else 0.0,
            db.updated_at("analyst_snapshot") or 0.0, db.updated_at("earnings_date") or 0.0)

@st.cache_data(ttl=3600, show_spinner=False)
def _ratings(key):
    return R.current_ratings()

def ratings():
    try:
        return _ratings(_key())
    except Exception as e:            # never break the stock page over the rating panel
        return {"table": pd.DataFrame(), "raw": pd.DataFrame(), "scores": pd.DataFrame(), "asof": None,
                "error": f"{type(e).__name__}: {e}"}

def stock_report(ticker, r=None):
    """Everything about one stock's rating (None when it is not rated)."""
    r = r or ratings()
    t = r["table"]
    if t is None or ticker not in getattr(t, "index", []):
        return None
    row, raw = t.loc[ticker], r["raw"].loc[ticker]
    pos, neg = R.rationale(ticker, raw, r["scores"])
    close, atr = raw.get("close"), raw.get("atr")
    band = R.risk_band(float(close) if pd.notna(close) else None, float(atr) if pd.notna(atr) else None, row["Rating"])
    d = row.get("Days_To_Earnings")
    earn = None
    if d is not None and pd.notna(d) and 0 <= d <= R.EARNINGS_WARN_DAYS:
        earn = f"Earnings on {pd.Timestamp(row['Next_Earnings']):%a %b %-d} (in {int(d)} days): expect a gap; size smaller or wait."
    fq = raw.get("fund_quarter")
    aa = raw.get("analyst_as_of")
    # shown rounded DOWN so the number always sits inside its rating band (29.8 is Sell -> "29", not "30")
    return {"symbol": ticker, "rating": row["Rating"], "score": math.floor(row["Score"]) if pd.notna(row["Score"]) else float("nan"), "confidence": row["Confidence"],
            "coverage": row["Coverage"], "guard": row.get("Guard") or "", "factors": {f: row[f] for f in R.FACTORS},
            "positives": pos, "risks": ([earn] if earn else []) + neg, "band": band, "close": close,
            "missing": R.missing_factors(row), "asof": r["asof"], "earnings": earn,
            "fund_quarter": None if fq is None or pd.isna(fq) else pd.Timestamp(fq),
            "analyst_as_of": None if aa is None or pd.isna(aa) else str(aa), "rank": int(t["Score"].rank(ascending=False).get(ticker, 0)),
            "n": int(t["Score"].notna().sum())}

def _money(v):
    return "—" if v is None else f"${v:,.2f}"

def band_text(b, close, rating=None):
    if not b:
        return "No risk band (not enough price history)."
    pct = lambda v: f"{(v / close - 1) * 100:+.1f}%" if close else ""
    if b["kind"] == "sell":
        return (f"If you own it, trim into {_money(b['trim_lo'])} – {_money(b['trim_hi'])}. The bearish view is wrong above "
                f"{_money(b['invalidate'])} ({pct(b['invalidate'])}); downside marker {_money(b['downside'])} ({pct(b['downside'])}).")
    lead = "Hold: no need to add. If you do buy: " if rating == "Hold" else ""
    return (lead + f"Entry zone {_money(b['entry_lo'])} – {_money(b['entry_hi'])} · stop {_money(b['stop'])} ({pct(b['stop'])}) · "
            f"target {_money(b['target'])} ({pct(b['target'])}), 2:1 reward to risk, from the 14-day ATR {_money(b['atr'])}.")

def report_text(rep):
    """Plain markdown version (the AI Analysis pop-up)."""
    if rep is None:
        return "**Stock rating:** not rated (too little data)."
    lines = [f"**Stock rating: {rep['rating']}** · score {rep['score']:.0f}/100 (#{rep['rank']} of {rep['n']}) · "
             f"{rep['confidence']} confidence · as of {rep['asof']:%b %-d, %Y} close"]
    if rep["guard"]:
        lines.append(f"_{rep['guard']}_")
    lines.append("**Positives:**\n" + ("\n".join(f"- {p}" for p in rep["positives"]) or "- none stand out"))
    lines.append("**Risks:**\n" + ("\n".join(f"- {p}" for p in rep["risks"]) or "- none stand out"))
    lines.append("**Risk band:** " + band_text(rep["band"], rep["close"], rep["rating"]).replace("$", "\\$"))
    if rep["missing"]:
        lines.append(f"_No data for: {', '.join(rep['missing'])} (weights spread over the rest)._")
    lines.append(f"_{R.DISCLAIMER}_")
    return "\n\n".join(lines)

def _bar(v):
    if v is None or pd.isna(v):
        return '<span style="color:#94a3b8">no data</span>'
    c = GOOD if v >= 60 else BAD if v <= 40 else CAUTION
    return (f'<div style="display:flex;align-items:center;gap:0.4rem;">'
            f'<div style="flex:1;background:#f1f5f9;border-radius:4px;height:0.5rem;min-width:4rem;">'
            f'<div style="width:{max(2, min(100, v)):.0f}%;background:{c};height:0.5rem;border-radius:4px;"></div></div>'
            f'<span style="color:{c};font-weight:600;width:2rem;text-align:right;">{v:.0f}</span></div>')

def render_rating(ticker):
    """The rating card under the stock card."""
    r = ratings()
    rep = stock_report(ticker, r)
    if rep is None:
        show_html(f'<div class="sa-card"><div class="sa-card-title">Stock rating<span>not rated: too little data'
                  f'{" (" + esc(r["error"]) + ")" if r.get("error") else ""}</span></div></div>')
        return
    w = pd.Series(R.WEIGHTS)
    frows = "".join(f'<tr><td>{esc(f)}<span style="color:#94a3b8"> · {w[f]:.0%}</span></td><td style="width:60%">{_bar(v)}</td></tr>'
                    for f, v in rep["factors"].items())
    lis = lambda xs, c: "".join(f'<li style="color:{c}">{esc(x)}</li>' for x in xs) or '<li style="color:#94a3b8">none stand out</li>'
    data_note = [f"Prices to {rep['asof']:%b %-d}"]
    if rep["fund_quarter"] is not None:
        data_note.append(f"fundamentals: quarter ended {rep['fund_quarter']:%b %-d, %Y}")
    if rep["analyst_as_of"]:
        data_note.append(f"analysts saved {rep['analyst_as_of']}")
    if rep["missing"]:
        data_note.append(f"no data for {', '.join(rep['missing'])} (weights spread over the rest)")
    show_html(f"""
        <div class="sa-card">
          <div class="sa-ident">
            <div class="sa-card-title" style="margin:0">Stock rating<span>multi-factor scorecard · for you, not the trading bot</span></div>
            <span class="sa-badge {BADGE.get(rep['rating'], 'sa-badge-grey')}" style="font-size:0.95rem">{esc(rep['rating'])}</span>
            <span class="sa-badge sa-badge-grey" title="Composite ranked across the {rep['n']} stocks: 90+ Strong Buy, 70+ Buy, 30-70 Hold, 10-30 Sell, under 10 Strong Sell">Score {rep['score']:.0f}/100 · #{rep['rank']} of {rep['n']}</span>
            <span class="sa-badge sa-badge-grey" title="Data coverage, agreement between factors and distance from a rating threshold">{esc(rep['confidence'])} confidence</span>
          </div>
          {f'<div class="sa-why">{esc(rep["guard"])}</div>' if rep["guard"] else ""}
          <div class="sa-kv-grid">
            <div class="sa-kv"><div class="sa-group-title" title="0-100 percentile vs the universe and the sector; factor weight after the dot">Factors</div><table>{frows}</table></div>
            <div class="sa-kv"><div class="sa-group-title">Top positives</div><ul style="font-size:0.82rem;padding-left:1.1rem;margin:0.3rem 0">{lis(rep['positives'], GOOD)}</ul></div>
            <div class="sa-kv"><div class="sa-group-title">Top risks</div><ul style="font-size:0.82rem;padding-left:1.1rem;margin:0.3rem 0">{lis(rep['risks'], BAD)}</ul>
              <div class="sa-group-title" style="margin-top:0.5rem">Risk band</div><div style="font-size:0.82rem;color:{INK}">{esc(band_text(rep['band'], rep['close'], rep['rating']))}</div></div>
          </div>
          <div class="sa-why">As of {rep['asof']:%a %b %-d, %Y} close · {esc(' · '.join(data_note))}</div>
          <div class="sa-why">{esc(R.DISCLAIMER)}</div>
        </div>""")
    with st.expander("All stocks ranked by rating", expanded=False):
        render_ranked(r)

def ranked_frame(r=None):
    r = r or ratings()
    t = r["table"]
    if t is None or t.empty:
        return pd.DataFrame()
    import sector_mapping as sm
    order = {k: i for i, k in enumerate(R.RATINGS + ("Not rated",))}
    df = t.reset_index().assign(Name=lambda d: d["Symbol"].map(sm.symbol_name).fillna(""))
    df = df.sort_values(["Score"], ascending=False, na_position="last")
    df.insert(0, "Rank", range(1, len(df) + 1))
    df["Next earnings"] = pd.to_datetime(df["Next_Earnings"]).dt.strftime("%b %d").fillna("")
    df["_o"] = df["Rating"].map(order)
    cols = ["Rank", "Symbol", "Name", "Sector", "Rating", "Score", "Confidence", "Close"] + R.FACTORS + ["Next earnings"]
    df["Score"] = np.floor(df["Score"])
    return df[cols].round({c: 0 for c in R.FACTORS}).round({"Close": 2})

def render_ranked(r=None):
    df = ranked_frame(r)
    if df.empty:
        st.caption("No ratings yet.")
        return
    pick = st.multiselect("Rating", list(R.RATINGS), key="rating_filter", placeholder="All ratings", label_visibility="collapsed")
    if pick:
        df = df[df["Rating"].isin(pick)]
    table(df, tone=["Rating"], max_h=560)
    st.caption("Click a column header to sort. Factor columns are 0-100 percentiles (higher = better). " + R.DISCLAIMER)

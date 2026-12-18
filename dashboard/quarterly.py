"""Stock Analysis tab, bottom: quarterly financials line charts for the selected stock (display only, read-only).

Data: sheet 1_Historical_All_Quarters of Reports/complete_company_analysis.xlsx (written by company_report_processing.ipynb from
the Alpha Vantage income statement + balance sheet; about 20 quarters per stock) and the daily closes in SQLite bars_daily.
No API call is made here. Operating / free cash flow are NOT in the company report (the fetch has no cash-flow statement).

Fair value per quarter: the stored fair value (FairValue_Composite) exists only for the latest quarter, so each earlier quarter is
re-derived via `fair_value.fair_value_quarter` (shared with the processing notebook formula) from that quarter's own TTM EPS,
book value/share, growth and share count, priced against the stock's close at that quarter end, using TODAY's sector median
multiples (history of sector multiples is not stored)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import db
from fair_value import _f, fair_value_quarter  # shared with company_report_processing formula
from dashboard.data import _read, mtime, ohlcv
from dashboard.settings import COMPANY_XLSX
from dashboard.style import BAD, CHART_FONT, GOOD, MA_COLORS, TEAL, plotly_chart, section

HIST_SHEET = "1_Historical_All_Quarters"
LATEST_SHEET = "2_Latest_Quarter_Complete"

def _sym_rows(df, ticker):
    if df is None or not len(df) or "Symbol" not in df:
        return pd.DataFrame()
    return df[df["Symbol"].astype(str).str.strip().str.upper() == ticker]

def quarterly_frame(ticker, hist, latest, closes):
    """One row per fiscal quarter for ticker (oldest first), or an empty frame.
    hist = sheet 1, latest = sheet 2, closes = Series of daily closes indexed by date (may be empty)."""
    q = _sym_rows(hist, ticker).copy()
    if q.empty:
        return pd.DataFrame()
    q["Quarter"] = pd.to_datetime(q["FiscalDateEnding"])
    q = q.sort_values("Quarter").drop_duplicates("Quarter", keep="last").reset_index(drop=True)
    for c in ("TotalRevenue", "OperatingIncome", "NetIncome", "GrossProfit"):
        q[c] = pd.to_numeric(q.get(c), errors="coerce")
    q["OperatingCosts"] = q["TotalRevenue"] - q["OperatingIncome"]        # all costs and expenses before interest and tax
    q["GrossMarginPct"] = q["GrossProfit"] / q["TotalRevenue"] * 100
    q["OperatingMarginPct"] = q["OperatingIncome"] / q["TotalRevenue"] * 100
    q["NetMarginPct"] = q["NetIncome"] / q["TotalRevenue"] * 100
    row = _sym_rows(latest, ticker)                                       # today's sector median multiples for this stock
    med = [_f(row.iloc[0].get(n)) if len(row) else np.nan for n in ("Sector_Median_PE", "Sector_Median_PB", "Sector_Median_PS")]
    fx = _f(row.iloc[0].get("FX_to_USD")) if len(row) else np.nan      # reporting currency -> USD (column added Dec 11, 2026)
    fx = fx if np.isfinite(fx) and fx > 0 else 1.0
    if closes is not None and len(closes):
        closes = pd.Series(closes.to_numpy(dtype=float), index=pd.to_datetime(closes.index)).dropna().sort_index()
    else:
        closes = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    px, fv, lo, hi = [], [], [], []
    for _, r in q.iterrows():
        d = r["Quarter"]
        before = closes[closes.index <= d]
        p = float(before.iloc[-1]) if len(before) and (d - before.index[-1]).days <= 7 else np.nan   # close at / just before quarter end
        px.append(p)
        if np.isfinite(p) and np.isfinite(med[0]) and np.isfinite(med[1]):
            a, b, c = fair_value_quarter(r, p, med[0], med[1], med[2], fx)
        else:
            a = b = c = np.nan
        fv.append(a); lo.append(b); hi.append(c)
    q["Price"], q["FairValue"], q["FairLow"], q["FairHigh"] = px, fv, lo, hi
    q["PriceVsFair"] = (q["Price"] / q["FairValue"] - 1) * 100
    return q

@st.cache_data(ttl=3600, show_spinner=False)
def _company_sheet(path, mt, sheet):
    return _read(path, mt, excel_sheet=sheet) if db.exists(path) else pd.DataFrame()

def _closes(ticker):
    try:
        b = ohlcv(ticker)
        return b["Close"] if len(b) else pd.Series(dtype=float)
    except Exception:
        return pd.Series(dtype=float)

def _layout(fig, title, yfmt, h=360):
    fig.update_layout(height=h + 40, margin=dict(l=10, r=10, t=44, b=10),
                      title=dict(text=title, font=dict(size=13), x=0.0, xanchor="left", y=0.98, yanchor="top"),
                      plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", hovermode="x unified",
                      font=dict(family=CHART_FONT, size=11, color="#334155"),
                      xaxis=dict(type="date", tickformat="%b %Y", gridcolor="#eef2f7"),
                      yaxis=dict(tickformat=yfmt, gridcolor="#eef2f7"),
                      legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5, bgcolor="#f8fafc",
                                  bordercolor="#e2e8f0", borderwidth=1))
    return fig

def _line(fig, x, y, name, color, width=2, dash=None):
    if y.notna().any():
        fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines+markers", line=dict(color=color, width=width, dash=dash),
                                 marker=dict(size=5), connectgaps=False))

def render_quarterly_financials(ticker):
    """Section at the bottom of the Stock Analysis tab: quarter-over-quarter line charts for the selected stock."""
    section("Quarterly financials")
    mt = mtime(COMPANY_XLSX)
    latest = _company_sheet(COMPANY_XLSX, mt, LATEST_SHEET)
    q = quarterly_frame(ticker, _company_sheet(COMPANY_XLSX, mt, HIST_SHEET), latest, _closes(ticker))
    if q.empty:
        st.info(f"No quarterly data yet for {ticker}: it is not in the company report. Financials for a new stock arrive on the next "
                "support run (weekdays 1 PM CT); it can take a few days.")
        return
    last = q.iloc[-1]
    _lr = _sym_rows(latest, ticker)
    stored = _f(_lr.iloc[0].get("FairValue_Composite")) if len(_lr) else np.nan
    if np.isfinite(stored) and stored > 0:
        q.loc[q.index[-1], "FairValue"] = stored          # the latest point is exactly the fair value shown on the stock card
        q["PriceVsFair"] = (q["Price"] / q["FairValue"] - 1) * 100
        last = q.iloc[-1]
    st.caption(f"{len(q)} fiscal quarters, {q['Quarter'].iloc[0]:%b %Y} to {last['Quarter']:%b %Y}. Source: company report "
               "(Alpha Vantage income statement and balance sheet). Operating / free cash flow are not in the company report, so "
               "they are not shown.")
    x = q["Quarter"]
    big = q[["TotalRevenue", "NetIncome"]].abs().max().max()
    div, unit = (1000.0, "B") if big >= 1000 else (1.0, "M")             # company report amounts are in $ millions
    # Order by relevance (Dec 11, 2026, Chirag): fair value, revenue; EPS, margins; cash/debt, income vs expenses; assets.
    r1a, r1b = st.columns(2)
    with r1a:
            if q["FairValue"].notna().any():
                fig = go.Figure()
                _line(fig, x, q["Price"], "Price (quarter-end close)", "#0f172a", width=2.5)
                _line(fig, x, q["FairValue"], "Fair value", TEAL, width=2.5)
                plotly_chart(_layout(fig, "Price vs fair value, per quarter", "$,.0f"), width="stretch", key=f"qf_fair_{ticker}")
                fv_last, px_last, px_now = last["FairValue"], last["Price"], _f(_lr.iloc[0].get("CurrentPrice")) if len(_lr) else np.nan
                if np.isfinite(fv_last):
                    txt = f"Fair value {fv_last:,.2f} (same as the stock card)"
                    if np.isfinite(px_now):
                        txt += f"; latest close {px_now:,.2f} is {(px_now / fv_last - 1) * 100:+.1f}% vs fair value"
                    elif np.isfinite(px_last):
                        txt += f"; quarter-end close {px_last:,.2f} is {(px_last / fv_last - 1) * 100:+.1f}% vs fair value"
                    st.caption(txt + ".")
                st.caption("Earlier quarters: fair value recomputed with the report's formula from that quarter's results, at the quarter-end close.")
            else:
                st.info("Price vs fair value: not available for this stock (needs quarterly EPS / book value and price history).")
    with r1b:
            fig = go.Figure()
            for col, name, color, dash in [("TotalRevenue", "Revenue", TEAL, None),
                                           ("NetIncome", "Net income", MA_COLORS[1], None)]:
                _line(fig, x, q[col] / div, name, color, dash=dash)
            plotly_chart(_layout(fig, "Revenue & net income ($" + unit + ")", "$,.1f"), width="stretch", key=f"qf_dollars_{ticker}")
    r2a, r2b = st.columns(2)
    with r2a:
            eps = pd.to_numeric(q.get("EPS"), errors="coerce")
            if eps.notna().any():
                fig = go.Figure()
                _line(fig, x, eps, "EPS (quarter)", TEAL)
                _line(fig, x, pd.to_numeric(q.get("TTM_EPS"), errors="coerce"), "EPS (trailing 12 months)", MA_COLORS[2], dash="dot")
                plotly_chart(_layout(fig, "Earnings per share ($)", "$,.2f", h=300), width="stretch", key=f"qf_eps_{ticker}")
    with r2b:
            fig = go.Figure()
            for col, name, color in [("OperatingMarginPct", "Operating margin", MA_COLORS[2]),
                                     ("NetMarginPct", "Net margin", MA_COLORS[1])]:
                _line(fig, x, q[col], name, color)
            if fig.data:
                plotly_chart(_layout(fig, "Margins (% of revenue)", ".0f"), width="stretch", key=f"qf_margin_{ticker}")
    r3a, r3b = st.columns(2)
    with r3a:
            cash = pd.to_numeric(q.get("CashAndEquivalents"), errors="coerce") / div
            debt = pd.to_numeric(q.get("TotalDebt"), errors="coerce") / div
            if cash.notna().any() or debt.notna().any():
                fig = go.Figure()
                _line(fig, x, cash, "Cash & equivalents", GOOD)
                _line(fig, x, debt, "Total debt", BAD)
                plotly_chart(_layout(fig, "Cash and debt ($" + unit + ")", "$,.1f"), width="stretch", key=f"qf_cash_{ticker}")
            else:
                st.info("Cash and debt: not in the company report for this stock.")
    with r3b:
            rev = q["TotalRevenue"]
            exp = q["OperatingCosts"]
            if rev.notna().any() or exp.notna().any():
                b_ = max(rev.abs().max() if rev.notna().any() else 0, exp.abs().max() if exp.notna().any() else 0)
                d3, u3 = (1000.0, "B") if b_ >= 1000 else (1.0, "M")
                fig = go.Figure()
                _line(fig, x, rev / d3, "Revenue", TEAL)
                _line(fig, x, exp / d3, "Total expenses (revenue − operating income)", BAD)
                plotly_chart(_layout(fig, "Income vs expenses ($" + u3 + ")", "$,.1f"), width="stretch", key=f"qf_incexp_{ticker}")
                st.caption("Total expenses are derived: revenue minus operating income (all costs before interest and tax). "
                           "The company report has no separate total-expenses figure.")
            else:
                st.info("Income vs expenses: not in the company report for this stock.")
    r4a, r4b = st.columns(2)
    with r4a:
            assets = pd.to_numeric(q.get("TotalAssets"), errors="coerce")
            liab = pd.to_numeric(q.get("TotalLiabilities"), errors="coerce")
            if assets.notna().any() or liab.notna().any():
                b_ = max(assets.abs().max() if assets.notna().any() else 0, liab.abs().max() if liab.notna().any() else 0)
                d2, u2 = (1000.0, "B") if b_ >= 1000 else (1.0, "M")
                fig = go.Figure()
                _line(fig, x, assets / d2, "Total assets", TEAL)
                _line(fig, x, liab / d2, "Total liabilities", BAD)
                plotly_chart(_layout(fig, "Total assets vs liabilities ($" + u2 + ")", "$,.1f"), width="stretch", key=f"qf_assets_{ticker}")
            else:
                st.info("Total assets vs liabilities: not in the company report for this stock.")

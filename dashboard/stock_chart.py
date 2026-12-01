"""Stock Analysis tab: the single-stock price chart (price, RSI / MACD, relative strength)."""
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dashboard.data import last_next_earnings, live_quote
from dashboard.history import (RS_COLORS, daily_status,
    relative_strength_lines)
from dashboard.settings import CT
from dashboard.style import (BAD, CHART_FONT, EARN_LINE, GOOD, INK, MA_COLORS, MA_COLS, TEAL)

WINDOW = pd.Timedelta(days=3700)         # chart data: ~10 years (buttons up to 10Y; shorter for later IPOs); MAs / RSI / MACD use the full history
FUTURE = 0.015                           # a small blank margin after the last bar (share of the shown span)
# range buttons 1D..10Y: drawn by the chart component (chart_component/index.html), each with the FUTURE margin

GRID = dict(showgrid=True, gridcolor='#f1f5f9', showline=False, tickfont=dict(size=10, color='#64748b'), zeroline=False)
VOL_UP, VOL_DOWN = "rgba(21,128,61,.45)", "rgba(185,28,28,.45)"

def _new_fig(heights, titles, spacing):
    """Panels stacked on one shared x-axis, small grey panel titles at their top left."""
    fig = make_subplots(rows=len(heights), cols=1, shared_xaxes=True, vertical_spacing=spacing,
                        row_heights=[h / sum(heights) for h in heights], subplot_titles=titles)
    fig.update_annotations(font=dict(size=11, color='#64748b', family=CHART_FONT), xanchor="left", x=0, yshift=-2)
    return fig

def _add_price(fig, x, bars, vol_row, text=None):
    """Close line in row 1, volume bars (green up / red down) in vol_row."""
    fig.add_trace(go.Scatter(x=x, y=bars["Close"], mode="lines", name="Close", text=text,
                             line=dict(color="#0f172a", width=1.6), showlegend=False, hoverinfo="none"),
                  row=1, col=1)
    if "Volume" in bars and bars["Volume"].notna().any():
        fig.add_trace(go.Bar(x=x, y=bars["Volume"], name="Volume", showlegend=False, hoverinfo="none",
                             marker=dict(color=[VOL_UP if u else VOL_DOWN for u in bars["Close"] >= bars["Open"]], line_width=0)),
                      row=vol_row, col=1)

def _style(fig, height, x_range, lo, hi, tickformat, rangebreaks):
    """The shared look: white panels, dates under the price panel, prices on the right with a 6% margin."""
    fig.update_layout(
        height=height, hovermode='closest', margin=dict(l=10, r=70, t=44, b=24),
        plot_bgcolor='#ffffff', paper_bgcolor='#ffffff', dragmode=False, bargap=0.15,
        legend=dict(orientation="h", yanchor="bottom", y=1.005, xanchor="right", x=0.9, font=dict(size=10, color='#334155'),
                    bgcolor="rgba(0,0,0,0)"),
        font=dict(family=CHART_FONT, size=11, color='#334155'),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor="#e2e8f0",
                        font=dict(size=11, family=CHART_FONT, color=INK)))
    fig.update_xaxes(type="date", range=x_range, showspikes=False, rangeslider_visible=False, rangebreaks=rangebreaks,
                     tickformat=tickformat, **(GRID | dict(showgrid=False)))
    fig.update_xaxes(showticklabels=True, ticks="outside", ticklen=3, tickcolor="#e2e8f0", row=1, col=1)
    fig.update_yaxes(side="right", showticklabels=True, ticks="outside", ticklen=3, tickcolor="#e2e8f0", automargin=True,
                     showspikes=False, title_font=dict(size=10, color="#64748b"), **GRID)
    fig.update_yaxes(title_text="Price", tickformat='$,.2f', hoverformat='$,.2f', nticks=8,
                     range=[lo - (hi - lo) * 0.06, hi + (hi - lo) * 0.06], row=1, col=1)
    fig.update_yaxes(title_text="Volume", tickformat="~s", nticks=3, showgrid=False, row=2, col=1)

def _with_bar_history(tdata, bars):
    """The signal rows (from Aug 2024) plus every older cached daily bar. The close and MAs / RSI / MACD come from
    `bars` when provided (raw traded prices on the dashboard), else the signal file (same formulas: simple MAs, Wilder RSI 14, MACD 12/26/9)."""
    chart = tdata.sort_values('Date').drop_duplicates('Date').set_index('Date')
    if bars is None or bars.empty or "Close" not in bars:
        return chart
    chart = chart.reindex(bars.index.union(chart.index))
    # Prefer the OHLCV passed in (raw traded prices on the dashboard) over signal_analysis closes,
    # which come from bars_daily (Alpaca Adjustment.ALL, dividend-adjusted). MAs / RSI / MACD are
    # recomputed from that same close so they sit on the line (same formulas: simple MAs, Wilder RSI 14, MACD 12/26/9).
    close = bars['Close'].reindex(chart.index).fillna(chart['Close']).astype(float)
    chart['Close'] = close
    for n in (10, 30, 50, 100, 200):
        chart[f'ma_{n}'] = close.rolling(n).mean()
    d = close.diff()
    gain, loss = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(), (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    chart['RSI'] = 100 - 100 / (1 + gain / loss)
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    chart['macd'] = macd
    chart['MACD Signal'] = macd.ewm(span=9, adjust=False).mean()
    chart['Symbol'] = chart['Symbol'].fillna(tdata['Symbol'].iloc[0]) if len(tdata) else chart['Symbol']
    return chart

def build_price_chart(ticker, tdata, bars=None):
    """Price line + moving averages + live buy/sell markers, volume, RSI, MACD and performance panels on one shared,
    zoomable x-axis (range buttons 1M..10Y, unified hover). bars = daily OHLCV (data.ohlcv_raw: unadjusted traded prices); missing days are drawn
    from the close alone."""
    chart = _with_bar_history(tdata, bars)
    chart = chart[chart.index >= chart.index.max() - WINDOW]
    bars = (bars if bars is not None else pd.DataFrame()).reindex(chart.index)
    for col in ("Open", "High", "Low", "Close"):
        bars[col] = bars[col].fillna(chart['Close']) if col in bars else chart['Close']
    x_start, x_end = chart.index[0], chart.index[-1]
    rs_lines = relative_strength_lines(chart[chart.index >= tdata["Date"].min()], ticker)   # where SPY / sector bars exist too

    panels = ["price", "vol", "rsi", "macd"] + (["rs"] if rs_lines else [])
    height_of = {"price": 0.46, "vol": 0.09, "rsi": 0.12, "macd": 0.12, "rs": 0.16}
    titles = {"price": "", "vol": "Volume", "rsi": "RSI (14)", "macd": "MACD vs signal",
              "rs": "Performance (% change) · " + " · ".join(
                  f'<span style="color:{RS_COLORS[k]};">━ {name}</span>' for k, (name, _s) in rs_lines.items())}
    row_of = {x: i + 1 for i, x in enumerate(panels)}
    fig = _new_fig([height_of[x] for x in panels], [titles[x] for x in panels], 0.04)

    # Price line (hover shows the day's status), earnings dates, moving averages
    status_txt = []
    for w, r, s in zip(chart['Strategy_Weight'], chart['Strategy_Rank'], chart['Strategy_Score']):
        sig = daily_status(w, s)
        bits = [sig] + ([f"weight {w * 100:.1f}%"] if sig == "Hold" else []) \
            + ([f"rank #{r:.0f}"] if pd.notna(r) else []) + ([f"score {s:.1f}"] if pd.notna(s) else [])
        status_txt.append(" · ".join(bits))
    _add_price(fig, chart.index, bars, row_of["vol"], text=status_txt)
    earnings = chart[chart['is_earnings_date'] == 1]
    fig.add_trace(go.Scatter(x=earnings.index, y=earnings['Close'], name='Earnings date', mode='markers',
                             marker=dict(symbol='circle', size=9, color='#f97316'),
                             hovertemplate='<b>Earnings</b> %{x|%b %d, %Y}<br>$%{y:.2f}<extra></extra>',
                             showlegend=False), row=1, col=1)
    for d in earnings.index:
        fig.add_vline(x=d, line=EARN_LINE, row=1, col=1)
    fig.add_trace(go.Scatter(x=[x_start], y=[None], mode="lines", name="Earnings (dotted line; next one ahead)",
                             line=EARN_LINE, hoverinfo="skip", showlegend=False), row=1, col=1)
    for ma, color in zip(MA_COLS, MA_COLORS):
        name = ma.upper().replace('_', ' ')
        fig.add_trace(go.Scatter(x=chart.index, y=chart[ma], name=name, line=dict(color=color, width=1), mode='lines', opacity=0.4,
                                 hovertemplate=f'<b>{name}</b> $%{{y:.2f}}<extra></extra>'), row=1, col=1)

    # Live-account fills (Reports/live_trade_ledger.csv): green triangle-up on a buy, red triangle-down on a
    # sell; a larger marker is a new buy or a full exit, a smaller one is an add-on or a trim.
    marks = account_trade_markers(ticker)
    if len(marks):
        shown = marks[(marks["Day"] >= x_start) & (marks["Day"] <= x_end + pd.Timedelta(days=1))]
        for side, symbol, color, name in (("BUY", "triangle-up", GOOD, "Bought"),
                                          ("SELL", "triangle-down", BAD, "Sold")):
            e = shown[shown["Side"] == side]
            if e.empty:
                continue
            fig.add_trace(go.Scatter(
                # Date string (YYYY-MM-DD, the CT session of the fill) so Plotly does not shift
                # a midnight timestamp; y is the VWAP fill, not that day's close.
                x=pd.to_datetime(e["Day"]).dt.strftime("%Y-%m-%d"), y=e["Price"],
                mode="markers", name=name,
                marker=dict(symbol=symbol, size=e["Size"].tolist(), color=color,
                            line=dict(width=1.2, color="#ffffff")),
                text=e["Legend"].tolist(),
                hovertext=e["Hover"].tolist(), hovertemplate="%{hovertext}<extra></extra>",
                # Plotly auto-picks a light font for a green/red marker, which vanished on the
                # default white tooltip; pin a contrasting label (green/red bg, white text).
                hoverlabel=dict(bgcolor=color, bordercolor=color,
                                font=dict(size=11, family=CHART_FONT, color="#ffffff")),
                showlegend=False), row=1, col=1)

    # Real account (Reports/live_trade_ledger.csv fills): green dashed entry line + green price, red dashed exit line + red price; dashed entry line from the entry date while held, dashed exit
    # line from the sell date after a full exit
    for kind, (day, price) in account_trade_lines(ticker).items():
        color = GOOD if kind == "Entry" else BAD
        fig.add_trace(go.Scatter(x=[max(pd.Timestamp(day), x_start), x_end], y=[price, price], mode="lines",
                                 line=dict(color=color, width=1.2, dash="dash"), name=f"${price:,.2f}",
                                 hovertemplate=f"${price:,.2f} ({day:%b %-d, %Y})<extra></extra>", showlegend=False),
                      row=1, col=1)
        fig.add_annotation(x=max(pd.Timestamp(day), x_start), y=price, xref="x", yref="y", showarrow=False,
                           text=f"${price:,.2f}", xanchor="left", yanchor="bottom",
                           font=dict(size=10, color=color))

    # Next earnings date (extends the x-axis when it is within ~2 months)
    x_right = x_end
    ned = last_next_earnings([ticker])['Next ED'].iloc[0]
    if ned and pd.Timestamp(ned) - x_end <= pd.Timedelta(days=62):
        ned = pd.Timestamp(ned)
        fig.add_vline(x=ned, line=EARN_LINE | dict(width=1.5), row="all", col=1)
        fig.add_annotation(x=ned, y=0.99, xref="x", yref="y domain", text=f"next earnings {ned:%b %-d}", showarrow=False,
                           yanchor="top", xanchor="right", font=dict(size=10, color='#c2410c'))

    # Live price marker (display only): a single dot at today's date so the price panel reaches the current
    # session. Bars, moving averages, and every strategy panel still end at the last completed bar.
    live = live_quote(ticker)
    if live is not None:
        lp, lts = live
        lts = pd.Timestamp(lts)
        if lts.tzinfo is not None and lts.tz_convert(CT).date() == datetime.now(tz=CT).date():
            live_day = lts.tz_convert(CT).normalize().tz_localize(None)
            fig.add_trace(go.Scatter(
                x=[live_day], y=[lp], name="Live", mode="markers",
                marker=dict(symbol="circle", size=8, color=TEAL, line=dict(width=2, color="#ffffff")),
                hovertemplate="<b>Live</b> $%{y:.2f}<br>%{x|%b %d, %Y} · intraday, display only<extra></extra>",
                showlegend=False),
                row=1, col=1)
            x_right = max(x_right, live_day) + pd.Timedelta(days=2)

    if "rs" in row_of:
        r = row_of["rs"]
        for key, (label, series) in rs_lines.items():
            fig.add_trace(go.Scatter(x=series.index, y=series, name=label, mode='lines',
                                     line=dict(color=RS_COLORS[key], width=2.25 if key == "stock" else 1.5),
                                     showlegend=False, hovertemplate=f'<b>{label}</b> %{{y:+.1f}}%<extra></extra>'), row=r, col=1)
        fig.add_hline(y=0, line=dict(color='rgba(100,116,139,0.5)', width=1, dash='dot'), row=r, col=1)
    if "rsi" in row_of:
        r = row_of["rsi"]
        fig.add_trace(go.Scatter(x=chart.index, y=chart['RSI'], name='RSI', line=dict(color='#0ea5e9', width=1.5), mode='lines',
                                 showlegend=False, hovertemplate='<b>RSI</b> %{y:.1f}<extra></extra>'), row=r, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="rgba(185,28,28,0.35)", row=r, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="rgba(21,128,61,0.35)", row=r, col=1)
        fig.update_yaxes(range=[0, 100], row=r, col=1)
        r = row_of["macd"]
        fig.add_trace(go.Scatter(x=chart.index, y=chart['macd'], name='MACD', line=dict(color='#4f46e5', width=1.5), mode='lines',
                                 showlegend=False, hovertemplate='<b>MACD</b> %{y:.3f}<extra></extra>'), row=r, col=1)
        fig.add_trace(go.Scatter(x=chart.index, y=chart['MACD Signal'], name='MACD signal', line=dict(color='#94a3b8', width=1.5, dash='dash'),
                                 mode='lines', showlegend=False, hovertemplate='<b>Signal</b> %{y:.3f}<extra></extra>'), row=r, col=1)
        fig.add_hline(y=0, line_dash="dot", line_color="rgba(128, 128, 128, 0.4)", row=r, col=1)

    view = chart.index[chart.index >= x_end - pd.Timedelta(days=365)]          # opens on 1 year
    x_right = max(x_right, x_end) + (x_end - view[0]) * FUTURE
    _style(fig, int(620 + 120 * (len(panels) - 2)), [view[0], x_right], bars.loc[view, "Low"].min(),
           bars.loc[view, "High"].max(), '%b %Y', [dict(bounds=["sat", "mon"])])  # 1Y default; JS setRange switches to %b %d, %Y for 1M/3M
    axis = {"rsi": dict(title_text="RSI", tickvals=[30, 50, 70]), "macd": dict(title_text="MACD", tickformat=".2f", nticks=4),
            "rs": dict(title_text="Perf. %", ticksuffix="%", tickformat="+.0f", nticks=5)}
    for name, kw in axis.items():
        if name in row_of:
            fig.update_yaxes(row=row_of[name], col=1, **kw)
    # No floating tooltip for the series: the chart component shows their values in a top-left legend per panel and
    # draws a dotted crosshair with the price at the cursor on the right axis (chart_component/index.html).
    legend_traces = {"Close", "Volume", "RSI", "MACD", "MACD signal"} | {n for n, _s in rs_lines.values()}
    fig.for_each_trace(lambda t: t.update(hoverinfo="none", hovertemplate=None)
                       if t.name in legend_traces or (t.name or "").startswith("MA ") else None)
    return fig

_LEDGER = "live_trade_ledger.csv"
_EPS = 1e-6
# marker sizes: a new buy / full exit is larger than an add-on / trim
_SIZE = {"New buy": 15, "Add-on": 10, "Full sell": 16, "Trim": 10}


def _ledger_path(ledger_csv=None):
    import os
    from dashboard.settings import REPORTS
    return ledger_csv or os.path.join(REPORTS, _LEDGER)


def _ledger_mtime(ledger_csv=None):
    from dashboard.data import mtime
    return mtime(_ledger_path(ledger_csv))


@st.cache_data(ttl=60, show_spinner=False)
def _filled_rows(path, ledger_mtime):   # no leading underscore: st.cache_data must hash it
    """Filled live-account orders (Filled_Qty > 0) from Reports/live_trade_ledger.csv. Cached 60 s, keyed on mtime."""
    from dashboard.data import read_report_csv
    need = {"Filled_CT", "Symbol", "Side", "Filled_Qty", "Fill_Price"}
    t = read_report_csv(path)
    empty = pd.DataFrame(columns=["When", "Day", "Symbol", "Side", "Filled_Qty", "Fill_Price"])
    if t is None or not need <= set(t.columns):
        return empty
    t = t.copy()
    t["Filled_Qty"] = pd.to_numeric(t["Filled_Qty"], errors="coerce")
    t["Fill_Price"] = pd.to_numeric(t["Fill_Price"], errors="coerce")
    t["When"] = pd.to_datetime(t["Filled_CT"], format="mixed", errors="coerce")
    t = t[(t["Filled_Qty"] > 0) & t["When"].notna() & t["Fill_Price"].notna()]
    if t.empty:
        return empty
    # Filled_CT is Chicago time (naive). If a tz is present, convert to CT first so Day is the
    # trading-session calendar date in America/Chicago, then store midnight naive (same as bars).
    if getattr(t["When"].dt, "tz", None) is not None:
        t["When"] = t["When"].dt.tz_convert(CT).dt.tz_localize(None)
    t["Day"] = t["When"].dt.normalize()
    t["Symbol"] = t["Symbol"].astype(str).str.upper().str.strip()
    t["Side"] = t["Side"].astype(str).str.upper().str.strip()
    return t.sort_values("When")[["When", "Day", "Symbol", "Side", "Filled_Qty", "Fill_Price"]]


def _ticker_fills(ticker, ledger_csv=None):
    path = _ledger_path(ledger_csv)
    t = _filled_rows(path, _ledger_mtime(ledger_csv))
    if t.empty:
        return t
    return t[t["Symbol"] == str(ticker).upper().strip()]


def _shares_txt(q):
    q = float(q)
    if abs(q - round(q)) < _EPS:
        return str(int(round(q)))
    return f"{q:.4f}".rstrip("0").rstrip(".")


def _markers_from_fills(fills):
    """One row per side per day: VWAP fill, running-position label (New buy / Add-on / Trim / Full sell)."""
    cols = ["Day", "When", "Side", "Shares", "Price", "Amount", "Label", "Size", "Legend", "Hover"]
    if fills is None or fills.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for (day, side), part in fills.groupby(["Day", "Side"], sort=False):
        sh = float(part["Filled_Qty"].sum())
        amt = float((part["Filled_Qty"] * part["Fill_Price"]).sum())
        rows.append({"Day": day, "When": part["When"].min(), "Side": side,
                     "Shares": sh, "Price": (amt / sh if sh else 0.0), "Amount": amt})
    ev = pd.DataFrame(rows).sort_values("When")
    pos, labels = 0.0, []
    for r in ev.itertuples():
        if r.Side == "BUY":
            labels.append("New buy" if pos <= _EPS else "Add-on")
            pos += r.Shares
        else:
            labels.append("Full sell" if r.Shares >= pos - _EPS else "Trim")
            pos = max(0.0, pos - r.Shares)
    ev["Label"] = labels
    ev["Size"] = ev["Label"].map(_SIZE)
    ev["Legend"] = [f"{'Bought' if s == 'BUY' else 'Sold'} {_shares_txt(sh)} @ ${px:,.2f} · {lab}"
                    for s, sh, px, lab in zip(ev["Side"], ev["Shares"], ev["Price"], ev["Label"])]
    ev["Hover"] = [
        f"<b>{'Bought' if s == 'BUY' else 'Sold'}</b> · {lab}"
        f"<br>{pd.Timestamp(d):%a %b %-d, %Y}"
        f"<br>{_shares_txt(sh)} shares @ ${px:,.2f}"
        f"<br>${amt:,.2f}"
        for s, sh, px, lab, d, amt in zip(
            ev["Side"], ev["Shares"], ev["Price"], ev["Label"], ev["Day"], ev["Amount"])
    ]
    return ev


def account_trade_markers(ticker, ledger_csv=None):
    """Live-account buy/sell markers for `ticker` from Reports/live_trade_ledger.csv (partial fills count).
    Same-side fills on the same day are combined (VWAP). Empty when this ticker was never filled."""
    return _markers_from_fills(_ticker_fills(ticker, ledger_csv))


def account_trade_lines(ticker, ledger_csv=None):
    """{'Entry': (date, avg price of the shares still held)} while the account holds `ticker`, else
    {'Exit': (date, price)} of the sell that closed the position; {} when never traded. FIFO over the filled quantities
    of Reports/live_trade_ledger.csv (partial fills of expired / canceled orders count too)."""
    t = _ticker_fills(ticker, ledger_csv)
    if t.empty:
        return {}
    lots, last_sell = [], None
    for r in t.itertuples():
        q = float(r.Filled_Qty)
        if r.Side == "BUY":
            lots.append([r.When, q, float(r.Fill_Price)])
            continue
        last_sell = (r.When, float(r.Fill_Price))
        while q > 1e-9 and lots:
            used = min(q, lots[0][1])
            lots[0][1] -= used
            q -= used
            if lots[0][1] <= 1e-9:
                lots.pop(0)
    if lots:
        sh = sum(x[1] for x in lots)
        return {"Entry": (lots[0][0].normalize(), round(sum(x[1] * x[2] for x in lots) / sh, 2))}
    return {"Exit": (last_sell[0].normalize(), round(last_sell[1], 2))} if last_sell else {}

def build_intraday_chart(ticker, bars, view):
    """1D / 5D buttons: today's 5-minute or the week's 15-minute close line (data.intraday_ohlcv) with volume; nights and
    weekends left out of the axis. Same look, legend and crosshair as the daily chart."""
    fig = _new_fig([0.78, 0.22], ["", "Volume"], 0.05)
    _add_price(fig, bars.index, bars, 2)
    span = bars.index[-1] - bars.index[0] if len(bars) > 1 else pd.Timedelta(minutes=30)
    _style(fig, 620, [bars.index[0] - span * 0.02, bars.index[-1] + span * 0.03], bars["Low"].min(), bars["High"].max(),
           "%b %d, %Y %H:%M" if view != "1D" else "%H:%M", [dict(bounds=["sat", "mon"]), dict(bounds=[16, 9.5], pattern="hour")])
    return fig

@st.cache_data(ttl=3600, max_entries=8, show_spinner=False)
def _daily_chart(ticker, mtime, _tdata, ledger_mtime=0.0):   # ledger_mtime hashed: a new fill rebuilds
    """(figure, ohlc lists) of the daily chart, built once per stock, signal file, and trade-ledger version
    (the 5 s reruns reuse it; a new fill rebuilds the markers)."""
    from dashboard.data import ohlcv_raw
    bars = ohlcv_raw(ticker)
    b = bars[bars.index >= _tdata['Date'].max() - WINDOW]
    return build_price_chart(ticker, _tdata, bars), {"x": [f"{d:%Y-%m-%d}" for d in b.index], **_ohlc_lists(b)}

@st.fragment(run_every=5)
def render_stock_chart(ticker, tdata):
    """The stock chart with its range buttons (1D / 5D intraday, 1M..10Y daily), all in this one fragment: a click
    reruns only the chart, and 1D / 5D refresh live every 5 s (1D: Alpaca REST bars + the SIP stream). The range is
    kept in the session; your drawings (dashboard/drawings.py) on the daily views."""
    import copy
    from dashboard.data import intraday_ohlcv
    from dashboard.drawings import render_chart
    from dashboard.data import mtime
    from dashboard.settings import SIGNAL_CSV
    view = st.session_state.get(f"chart_view_{ticker}", "1Y")
    if view == "1W":
        view = "5D"
    if view in ("1D", "5D"):
        b = live_1d_bars(ticker) if view == "1D" else intraday_ohlcv(ticker, "5D")
        if len(b):
            fig = build_intraday_chart(ticker, b, view)
            render_chart(fig, ticker, {"x": [f"{d:%Y-%m-%dT%H:%M}" for d in b.index], **_ohlc_lists(b)},
                         view=view, intraday=True)
            if view == "1D":
                from dashboard.live_stream import live_stream
                ls = live_stream()
                st.caption(f"1D live · {ls.status() if ls else 'REST polling'} · last candle {b.index[-1]:%H:%M} ET · "
                           f"close \\${b['Close'].iloc[-1]:,.2f}")
            return
        st.caption("Intraday bars are not available right now; showing the daily chart.")
        view = "1Y"
    fig, ohlc = _daily_chart(ticker, mtime(SIGNAL_CSV), tdata, _ledger_mtime())
    fig, ohlc = with_today(ticker, copy.deepcopy(fig), {k: list(v) for k, v in ohlc.items()})
    render_chart(fig, ticker, ohlc, view=view)

def _values(v):
    """A trace array as a list: plotly keeps cached figures' numbers as {'dtype', 'bdata'} (base64), decoded here."""
    if isinstance(v, dict) and "bdata" in v:
        import base64
        import numpy as np
        return np.frombuffer(base64.b64decode(v["bdata"]), dtype=np.dtype(v["dtype"])).tolist()
    return list(v) if v is not None else []

def with_today(ticker, fig, ohlc):
    """Daily views: today's bar at the regular-hours live price. Only the last bar is patched (the cached history is
    not rebuilt): Alpaca snapshot open / high / low / volume; close = RTH last trade while the session is open
    (today_bar already ignores AH), else daily_bar.close. Streamed AH prints are never applied."""
    import time
    from dashboard.data import today_bar
    from dashboard.alpaca_data import market_open
    from dashboard.live_stream import live_stream
    bar = today_bar(ticker, int(time.time() // 5))
    if not bar or not ohlc["x"]:
        return fig, ohlc
    day, o, h, lo, c, v = bar
    if market_open():
        ls = live_stream()
        q = ls.latest(ticker) if ls is not None else None
        if q:
            c = q[0]
            h, lo = max(h, c), min(lo, c)
    key = f"{day:%Y-%m-%d}"
    if key < ohlc["x"][-1]:
        return fig, ohlc
    new = key > ohlc["x"][-1]
    for name, val in (("x", key), ("open", o), ("high", h), ("low", lo), ("close", c)):
        if new:
            ohlc[name].append(val)
        else:
            ohlc[name][-1] = val
    for t in fig.data:
        if t.name not in ("Close", "Volume") or t.x is None or not len(t.x):
            continue
        xs = _values(t.x)
        last = pd.Timestamp(xs[-1]).normalize()
        if last > day:
            continue
        cols = {"y": v if t.name == "Volume" else c}
        if last < day:
            xs.append(day)
            t.x = xs
            for k, val in cols.items():
                t[k] = _values(t[k]) + [val]
        else:
            for k, val in cols.items():
                arr = _values(t[k])
                arr[-1] = val
                t[k] = arr
        if t.name == "Volume" and t.marker is not None and t.marker.color is not None and not isinstance(t.marker.color, str):
            colors = _values(t.marker.color)
            col = colors[-1] if colors else "#94a3b8"
            t.marker.color = colors + [col] if len(colors) < len(t.x) else colors
    return fig, ohlc

def live_1d_bars(ticker):
    """Today's 5-minute candles: Alpaca REST bars from the open (SIP -> IEX, cached 60 s; the previous session before
    today's open) merged with the streamed 1-minute candles (dashboard/live_stream.py), ending at the latest trade:
    streamed when the websocket is up, else REST latest trade polled every 5 s."""
    from dashboard.data import intraday_ohlcv
    from dashboard.live_stream import live_stream, merge_into
    b = intraday_ohlcv(ticker, "1D")
    if not len(b):
        return b
    ls = live_stream()
    if ls is not None:
        ls.watch([ticker])
        b = merge_into(b, ls.minutes(ticker))
    return _with_last_trade(ticker, b, ls)

def _with_last_trade(ticker, b, ls=None):
    """Today's 1D candles end at the Alpaca latest trade (SIP -> IEX): the last 5-minute candle is updated, or a new one
    started, so the chart is current between bar closes. Display only."""
    import time
    from dashboard.data import _alpaca_last_trade
    q = ls.latest(ticker) if ls is not None else None
    if q is None:
        try:
            q = _alpaca_last_trade(ticker, int(time.time() // 5))          # REST fallback: polled every 5 s
        except Exception:
            q = None
    if not q:
        return b
    px, ts = q
    t = pd.Timestamp(ts).tz_convert("America/New_York").tz_localize(None)
    if t.normalize() != b.index[-1].normalize() or t < b.index[-1] or not (570 <= t.hour * 60 + t.minute < 960):
        return b
    b = b.copy()
    slot = t.floor("5min")
    if slot > b.index[-1]:
        b.loc[slot] = [px, px, px, px, 0.0]
    else:
        last = b.index[-1]
        b.loc[last, "Close"] = px
        b.loc[last, "High"] = max(b.loc[last, "High"], px)
        b.loc[last, "Low"] = min(b.loc[last, "Low"], px)
    return b

def _ohlc_lists(b):
    return {k.lower(): [float(v) for v in b[k]] for k in ("Open", "High", "Low", "Close")}

"""Trading Account tab: the account's equity over a chosen period (Alpaca portfolio history, read-only GET), with the
period's gain, QQQ / SPY / DIA bought with the same cash flows. The line is the real equity in $ (from Oct 9); the
$ gain and the % return leave deposits / withdrawals out, so money moved in is never a gain (nor out a loss)."""
import json
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dashboard.style import BAD, CHART_FONT, GOOD, lock_chart_zoom, show_html, usd

START = pd.Timestamp("2026-10-09")          # the live account's history starts here; nothing earlier is shown
BENCH = {"QQQ": "#64748b", "SPY": "#d97706", "DIA": "#7c3aed"}   # comparisons: Nasdaq-100, S&P 500, Dow
SINCE = f"Since {START:%b %-d}"
PERIODS = {"1D": ("1D", "1Min"), "5D": ("5D", "5Min")}   # view -> (Alpaca period, bar size); the other views: 15Min
# the chart's range buttons (the stock chart's component, read-only). Chirag, Dec 18, 2026: 1D every minute, 5D every
# 5 minutes, 1M / 3M / 1Y / 2Y every 15 minutes. Alpaca returns 15Min bars only when the request spans <= 30 days
# ("invalid timeframe provided: 15Min. Valid timeframe for days > 30 is 1D"), so the longer views are read in
# chunks of <= 28 days with start/end and stitched; chunks that ended before today are cached on disk.
VIEWS = ["1D", "5D", "1M", "3M", "1Y", "2Y"]
DATA = {v: v for v in VIEWS}                # view -> equity_series key (every view has its own data)
MONTHS = {"1M": 1, "3M": 3, "1Y": 12, "2Y": 24}   # 15Min views -> calendar months back from today
CHUNK_DAYS = 28                            # calendar days per 15Min request (Alpaca's limit is 30)
CACHE_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                         "equity_15min_cache.json")

def _frame(h):
    """(equity, flow) Series indexed by Chicago time from one portfolio-history reply."""
    ts = pd.to_datetime(h.get("timestamp") or [], unit="s", utc=True).tz_convert("America/Chicago")
    raw = pd.Series(pd.to_numeric(pd.Series(h.get("equity") or [], dtype=object), errors="coerce").to_numpy(), index=ts)
    # deposits (CSD), withdrawals (CSW) and cash journals (JNLC) as portfolio history books them: on the bar whose
    # equity first includes them (a transfer shows in the equity a trading day after its activity date)
    cf = h.get("cashflow") or {}
    flow = pd.Series([sum(float(v[i] or 0) for v in cf.values() if i < len(v or [])) for i in range(len(ts))], index=ts)
    return raw, flow

def _cache_read():
    try:
        with open(CACHE_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}

def _cache_write(cache):
    try:
        tmp = CACHE_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(cache, f)
        os.replace(tmp, CACHE_FILE)
    except OSError:
        pass

def _history_15min(acct_api, start, today):
    """15-minute (equity, flow) from `start` (a date) through now, read in chunks of <= CHUNK_DAYS days. `end` is
    exclusive at Alpaca, so a chunk ends the day after its last day. Chunks ending before `today` never change and
    are kept in CACHE_FILE; only the chunk with today is read again."""
    q0 = {"timeframe": "15Min", "intraday_reporting": "market_hours", "pnl_reset": "no_reset",
          "cashflow_types": "CSD,CSW,JNLC"}
    cache, dirty, parts = _cache_read(), False, []
    # fixed grid anchored at START, so every view shares the same chunks (and the same cache entries)
    stop = pd.Timestamp(today).normalize() + pd.Timedelta(days=1)
    s = START + pd.Timedelta(days=CHUNK_DAYS * max(0, (pd.Timestamp(start).normalize() - START).days // CHUNK_DAYS))
    while s < stop:
        e = min(s + pd.Timedelta(days=CHUNK_DAYS), stop)
        ck = f"{s.date()}|{e.date()}"
        if e <= pd.Timestamp(today).normalize() and ck in cache:
            h = cache[ck]
        else:
            h = acct_api._get("/account/portfolio/history", dict(q0, start=str(s.date()), end=str(e.date())))
            if e <= pd.Timestamp(today).normalize():
                cache[ck] = {k: h.get(k) for k in ("timestamp", "equity", "cashflow")}
                dirty = True
        parts.append(_frame(h))
        s = e
    if dirty:
        keep = {k: v for k, v in cache.items() if k.split("|")[0] >= str(START.date())}
        _cache_write(keep)
    raw = pd.concat([p[0] for p in parts]) if parts else pd.Series(dtype=float)
    flow = pd.concat([p[1] for p in parts]) if parts else pd.Series(dtype=float)
    if not len(raw):
        return raw, flow
    order = raw.index.argsort(kind="stable")
    raw, flow = raw.iloc[order], flow.iloc[order]
    dup = raw.index.duplicated(keep="last")
    raw, flow = raw[~dup], flow[~dup]
    cut = pd.Timestamp(start).normalize()
    if raw.index.tz is not None:
        keep = raw.index.tz_convert("America/New_York").tz_localize(None) >= cut
    else:
        keep = pd.to_datetime(raw.index).normalize() >= cut
    return raw[keep], flow[keep]

def _range_start(view, today):
    """First day of a 15Min view: today minus its months (the close before it is added as the first point)."""
    return (pd.Timestamp(today).normalize() - pd.DateOffset(months=MONTHS[view]))

@st.cache_data(ttl=600, max_entries=12, show_spinner=False)
def equity_series(key, slot=0):
    """(DataFrame equity (actual $), flow (deposits - withdrawals on that bar), twr (time-weighted growth),
    {QQQ, SPY, DIA: closes on the same clock}) for the view `key` (1D, 5D, 1M, 3M, 1Y, 2Y)."""
    import alpaca_paper as ap
    view = key if key in VIEWS else "1D"
    acct_api = ap.PaperAccount()
    account = None

    def acct():                                   # GET /account at most once per load (live equity, previous close)
        nonlocal account
        if account is None:
            account = acct_api._get("/account")
        return account
    today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    if view in PERIODS:
        period, tf = PERIODS[view]
        h = acct_api._get("/account/portfolio/history", {"period": period, "timeframe": tf, "pnl_reset": "no_reset",
                                                        "cashflow_types": "CSD,CSW,JNLC",
                                                        "intraday_reporting": "market_hours"})
        raw, flow = _frame(h)
    else:
        tf = "15Min"
        raw, flow = _history_15min(acct_api, max(_range_start(view, today), START), today)
    if len(raw):                                        # today's live equity (GET /account) as the latest point
        now = pd.Timestamp.now(tz="America/Chicago")
        if raw.index[-1].date() == now.date() and now > raw.index[-1]:
            eq_now = float(acct().get("equity") or 0)
            if eq_now > 0:
                raw.loc[now], flow.loc[now] = eq_now, 0.0
        if view == "1D":                                # start the day at yesterday's close, not at today's open
            prev_close = float(acct().get("last_equity") or 0)
            if prev_close > 0:
                raw, flow = _prepend(raw, flow, prev_close, raw.index[0] - pd.Timedelta(minutes=1))
        else:                                           # start the range at the close before its first session
            before = _close_before(acct_api, raw.index[0])
            if before is not None:
                t0, prev_close = before
                if t0.tz_convert(raw.index.tz) < raw.index[0]:
                    raw, flow = _prepend(raw, flow, prev_close, t0.tz_convert(raw.index.tz))   # same zone, or object index
    if not len(raw):
        return pd.DataFrame(columns=["equity", "flow", "twr"]), {}
    keep_from = raw.index.tz_localize(None) >= START if raw.index.tz is not None else raw.index >= START
    raw, flow = raw[keep_from], flow[keep_from]
    if not len(raw):
        return pd.DataFrame(columns=["equity", "flow", "twr"]), {}
    prev = raw.shift(1)
    ratio = ((raw - flow) / prev).where((prev > 0) & (raw - flow > 0), 1.0)   # time-weighted: deposits aren't gains
    keep = (raw > 0) & raw.notna()                                            # before funding / after closing: left out
    raw, ratio, flow = raw[keep], ratio[keep], flow[keep]
    if len(raw) < 2:
        return pd.DataFrame(columns=["equity", "flow", "twr"]), {}
    ratio.iloc[0] = 1.0
    flow.iloc[0] = 0.0                                 # money already in at the start is the starting balance
    out = pd.DataFrame({"equity": raw, "flow": flow, "twr": ratio.cumprod()})
    return out, _benchmarks(out.index, tf)

def _prepend(raw, flow, value, t):
    return (pd.concat([pd.Series([value], index=[t]), raw]), pd.concat([pd.Series([0.0], index=[t]), flow]))

def _close_before(acct_api, first):
    """(time, equity) of the last daily close before the session of `first` (an intraday, Chicago-time stamp), placed at
    3:59 PM New York of that day; None when unavailable. Daily bars are stamped 7-8 PM New York time of their day."""
    try:
        day = first.tz_convert("America/New_York").tz_localize(None).normalize()
        h = acct_api._get("/account/portfolio/history", {"timeframe": "1D", "start": str((day - pd.Timedelta(days=10)).date()),
                                                        "end": str(day.date()), "pnl_reset": "no_reset"})
        ts = pd.to_datetime(h.get("timestamp") or [], unit="s", utc=True).tz_convert("America/New_York")
        eq = pd.Series(pd.to_numeric(pd.Series(h.get("equity") or [], dtype=object), errors="coerce").to_numpy(), index=ts)
        eq = eq[(eq.index.tz_localize(None).normalize() < day) & (eq > 0)].dropna()
        if not len(eq):
            return None
        d = eq.index[-1].tz_localize(None).normalize()
        # 3:59 PM New York, just before the close: the axis hides 4:00 PM-9:24 AM, so a point stamped at the 4:00 PM
        # close itself would fall inside the hidden overnight band and the week would start at Monday's open
        return d.tz_localize("America/New_York") + pd.Timedelta(hours=15, minutes=59), float(eq.iloc[-1])
    except Exception:
        return None

def gains(d):
    """The period's numbers, cash flows taken out: $ gain = end - start - net deposits; % = time-weighted return."""
    start, end, net = float(d["equity"].iloc[0]), float(d["equity"].iloc[-1]), float(d["flow"].sum())
    return {"start": start, "end": end, "net_flows": net, "gain": end - start - net,
            "twr_pct": (float(d["twr"].iloc[-1]) - 1) * 100}

def _benchmarks(index, tf):
    """{QQQ, SPY, DIA: closes at the same times} from one Alpaca bars request for all three; {} when unavailable."""
    if not len(index):
        return {}
    try:
        from dashboard.data import NY, alpaca_bars
        start = pd.Timestamp(index[0])
        start = (start.tz_localize(NY) if start.tz is None else start) - pd.Timedelta(days=3)
        bars = alpaca_bars(tuple(BENCH), int(tf[:-3]), start)
        out = {}
        for sym in BENCH:
            if sym not in bars:
                continue
            s = bars[sym]["Close"].copy()
            s.index = s.index.tz_localize(NY).tz_convert(index.tz)
            out[sym] = s.reindex(index.union(s.index), method=None).ffill().reindex(index)
        return out
    except Exception:
        return {}

def equity_figure(d, bench, shown=("QQQ",), intraday=False, view=None):
    """The actual equity in $ (green / red fill vs a dashed line at the period's start value), QQQ / SPY / DIA from the
    same start (plus any later deposits, on the same days)."""
    d = d.copy()
    if intraday:                                       # the component's clock: New York time, no zone (as the stock chart)
        d.index = d.index.tz_convert("America/New_York").tz_localize(None)
        bench = {k: (v.set_axis(d.index) if v is not None and len(v) == len(d) else v) for k, v in (bench or {}).items()}
    eq = d["equity"]
    base = float(eq.iloc[0])
    up = gains(d)["gain"] >= 0
    color, fill = (GOOD, "rgba(21,128,61,0.10)") if up else (BAD, "rgba(185,28,28,0.10)")
    fig = make_subplots(rows=1, cols=1)
    fig.add_trace(go.Scatter(x=eq.index, y=[base] * len(eq), mode="lines", line=dict(width=0), hoverinfo="skip",
                             showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=eq.index, y=eq.values, mode="lines", name="Portfolio", fill="tonexty", fillcolor=fill,
                             line=dict(color=color, width=2.2), hoverinfo="none"), row=1, col=1)
    fig.add_hline(y=base, line=dict(color="#94a3b8", width=1, dash="dash"), row=1, col=1)   # the period's start value
    for sym in shown:                                  # same starting money and the same deposits, in the index fund
        px = (bench or {}).get(sym)
        if px is None or not px.notna().any():
            continue
        px = px.ffill().bfill()
        qv = ((eq.iloc[0] / px.iloc[0]) + (d["flow"] / px).cumsum()) * px
        fig.add_trace(go.Scatter(x=qv.index, y=qv.values, mode="lines", name=f"{sym} (same start)",
                                 line=dict(color=BENCH[sym], width=1.4, dash="dot"), hoverinfo="none"), row=1, col=1)
    fig.update_layout(height=380, margin=dict(l=10, r=70, t=44, b=24), hovermode="closest",
                      plot_bgcolor="#fff", paper_bgcolor="#fff",
                      font=dict(family=CHART_FONT, size=11, color="#334155"),
                      legend=dict(orientation="h", x=1, xanchor="right", y=1.0, yanchor="bottom", font=dict(size=10),
                                  bgcolor="rgba(0,0,0,0)"))
    breaks = [dict(bounds=["sat", "mon"])] + ([dict(bounds=[16, 9.4], pattern="hour")] if intraday else [])
    if view == "1D" or view is None:
        fig.update_xaxes(showgrid=False, tickformat="%-I:%M %p", rangebreaks=breaks)
    elif view == "5D":
        # one dated tick per session (at its first point): time-only labels ("12:00 PM", "9:24 AM") repeated each day
        # and did not show which day was which (Dec 18, 2026)
        days = pd.Series(d.index.normalize(), index=d.index)
        firsts = [d.index[0]] + list(d.index[1:][(days.values[1:] != days.values[:-1])])
        fig.update_xaxes(showgrid=False, tickmode="array", tickvals=firsts, ticktext=[t.strftime("%a %b %-d") for t in firsts],
                         rangebreaks=breaks)
        for t in firsts[1:]:                      # a thin line where each new session starts
            fig.add_vline(x=t, line=dict(color="#e2e8f0", width=1), row=1, col=1)
    else:                                         # 15-minute views over weeks or months: dated ticks, no clutter
        fig.update_xaxes(showgrid=False, tickformat="%b %-d", rangebreaks=breaks, nticks=8)
    fig.update_yaxes(side="right", gridcolor="#f1f5f9", zeroline=False, tickfont=dict(size=10, color="#64748b"))
    fig.update_yaxes(tickformat="$,.0f", row=1, col=1)
    return lock_chart_zoom(fig)

@st.fragment(run_every=30)      # new Alpaca portfolio history every refresh slot (30 s open, 5 min closed)
def render_equity_chart():
    if os.getenv("STOCK_ANALYSIS_LIVE_HOLDINGS", "on") == "off":
        st.info("Portfolio chart is turned off here (STOCK_ANALYSIS_LIVE_HOLDINGS=off).")
        return
    view = st.session_state.get("eq_view", "1D")      # a fresh load shows today; a picked range is kept for the session
    if view not in VIEWS:
        view = "1D"
    key = view
    tg = st.columns(3)
    shown = [sym for c, sym in zip(tg, BENCH) if c.toggle(sym, value=sym == "QQQ", key=f"eq_{sym.lower()}")]
    try:
        from dashboard.data import refresh_slot
        d, bench = equity_series(key, refresh_slot())
    except Exception as e:
        st.info(f"Portfolio history unavailable right now ({type(e).__name__}). It tries again in a minute.")
        return
    if len(d) < 2:
        st.info("Not enough portfolio history for this period yet.")
        return
    m = gains(d)
    label = view if view in DATA or view in MONTHS else SINCE
    first_day = d.index[0].tz_convert("America/New_York").tz_localize(None) if d.index.tz is not None else d.index[0]
    if view in MONTHS and first_day.normalize() <= START:
        label = f"{view} ({SINCE[0].lower() + SINCE[1:]})"   # the range reaches back past Oct 9
    qtxt = "".join(f' · {sym} {(px.dropna().iloc[-1] / px.dropna().iloc[0] - 1) * 100:+.2f}%'
                   for sym, px in bench.items() if px is not None and px.notna().sum() > 1)
    show_html(f'<div class="sa-eq-head"><span class="sa-eq-val">${m["end"]:,.2f}</span>'
              f'<span class="sa-eq-chg" style="color:{GOOD if m["gain"] >= 0 else BAD}">{usd(m["gain"])} ({m["twr_pct"]:+.2f}%)</span>'
              f'<span class="sa-eq-sub">{label} · net of {usd(m["net_flows"])} deposits / withdrawals · time-weighted{qtxt}</span></div>')
    intraday = True                                     # every view is intraday now (1Min / 5Min / 15Min)
    fig = equity_figure(d, bench, shown, intraday=intraday, view=view)
    x = d.index.tz_convert("America/New_York").tz_localize(None) if intraday else d.index
    fmt = "%Y-%m-%dT%H:%M" if intraday else "%Y-%m-%d"           # as the stock chart
    eq = [float(v) for v in d["equity"]]
    from dashboard.drawings import _chart                 # the stock chart's component, as a read-only line chart
    out = _chart(spec=fig.to_json(), ohlc={"x": [t.strftime(fmt) for t in x], "open": eq, "high": eq, "low": eq, "close": eq},
                 view=view, mode="Line", intraday=intraday, plain=True, ranges=VIEWS, key="eq_chart", default=None)
    if out and out.get("view") in VIEWS and out.get("t") != st.session_state.get("_eq_t"):
        st.session_state["_eq_t"] = out["t"]
        if out["view"] != view:
            st.session_state["eq_view"] = out["view"]
            st.rerun()      # redraw for the new range (also 1M <-> 3M); app scope: scope="fragment" fails in a full-page run

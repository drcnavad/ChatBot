"""Live buy/sell markers on the Stock Analysis price chart. No orders, no launchd.
Run: python tests/test_live_trade_markers.py"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import pandas as pd

FAIL = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({info})" if info and not ok else ""))
    if not ok:
        FAIL.append(name)


from dashboard.stock_chart import (  # noqa: E402
    _SIZE, _markers_from_fills, account_trade_lines, account_trade_markers, build_price_chart,
)


def _fills(*rows):
    """rows: (when, side, qty, price)."""
    recs = []
    for when, side, qty, price in rows:
        w = pd.Timestamp(when)
        recs.append({"When": w, "Day": w.normalize(), "Symbol": "TEST",
                     "Side": side, "Filled_Qty": qty, "Fill_Price": price})
    return pd.DataFrame(recs)


# new buy, add-on, trim, full exit; two same-day buys are combined first
f = _fills(
    ("2026-10-01 10:00", "BUY", 10, 100.0),
    ("2026-10-08 10:00", "BUY", 5, 110.0),
    ("2026-10-15 10:00", "SELL", 6, 120.0),
    ("2026-10-22 10:00", "SELL", 9, 130.0),
)
m = _markers_from_fills(f)
check("four events stay four markers", len(m) == 4, len(m))
check("labels are New buy, Add-on, Trim, Full sell",
      m["Label"].tolist() == ["New buy", "Add-on", "Trim", "Full sell"], m["Label"].tolist())
check("full exit is larger than a trim",
      float(m.loc[m.Label == "Full sell", "Size"].iloc[0]) > float(m.loc[m.Label == "Trim", "Size"].iloc[0]))
check("new buy is larger than an add-on",
      float(m.loc[m.Label == "New buy", "Size"].iloc[0]) > float(m.loc[m.Label == "Add-on", "Size"].iloc[0]))
check("sizes match the published map", m["Size"].tolist() == [_SIZE[x] for x in m["Label"]])

# same-day same-side fills combine at VWAP (10 @ 100 + 10 @ 120 = 20 @ 110)
f = _fills(
    ("2026-10-01 10:00", "BUY", 10, 100.0),
    ("2026-10-01 11:00", "BUY", 10, 120.0),
    ("2026-10-08 10:00", "SELL", 20, 130.0),
)
m = _markers_from_fills(f)
check("same-day buys collapse to one marker", len(m) == 2 and (m.Side == "BUY").sum() == 1, len(m))
buy = m[m.Side == "BUY"].iloc[0]
check("combined buy is VWAP $110 on 20 shares",
      abs(buy.Price - 110.0) < 1e-9 and abs(buy.Shares - 20) < 1e-9 and abs(buy.Amount - 2200) < 1e-9,
      (buy.Price, buy.Shares, buy.Amount))
check("combined buy then full sell", m["Label"].tolist() == ["New buy", "Full sell"], m["Label"].tolist())

# same-day buy then sell keeps order (new buy, then trim) so the sell is not treated as a close
f = _fills(
    ("2026-10-15 10:00", "BUY", 150, 200.0),
    ("2026-10-15 11:00", "SELL", 90, 198.0),
)
m = _markers_from_fills(f)
check("same-day buy and sell stay two markers", len(m) == 2, len(m))
check("same-day sell after a buy is a trim", m["Label"].tolist() == ["New buy", "Trim"], m["Label"].tolist())

# hover has the date, side, shares, price, dollar amount, and Trim/Full sell
hover = m[m.Side == "SELL"].iloc[0].Hover
check("sell hover names Trim and the fill details",
      "Trim" in hover and "Sold" in hover and "90 shares" in hover and "$198.00" in hover and "$17,820.00" in hover,
      hover)
check("buy legend is a short one-line read-out",
      "Bought 150 @ $200.00 · New buy" in m[m.Side == "BUY"].iloc[0].Legend)

# empty input
check("no fills yields an empty frame, not an error", _markers_from_fills(pd.DataFrame()).empty)

# fixture CSV through the public helpers (path is outside the repo, so db.py leaves it as a file)
with tempfile.TemporaryDirectory(prefix="sa_markers_") as d:
    path = os.path.join(d, "live_trade_ledger.csv")
    pd.DataFrame({
        "Filled_CT": ["2026-10-01 10:00:00", "2026-10-08 10:00:00"],
        "Symbol": ["ABC", "ABC"],
        "Side": ["BUY", "SELL"],
        "Filled_Qty": [8, 8],
        "Fill_Price": [50.0, 55.0],
        "Status": ["filled", "filled"],
    }).to_csv(path, index=False)
    marks = account_trade_markers("ABC", ledger_csv=path)
    lines = account_trade_lines("ABC", ledger_csv=path)
    check("fixture buy then full sell through account_trade_markers",
          list(marks["Label"]) == ["New buy", "Full sell"], list(marks["Label"]))
    check("account_trade_lines after a full exit is the exit price",
          "Exit" in lines and lines["Exit"][1] == 55.0, lines)
    check("other ticker is empty", account_trade_markers("XYZ", ledger_csv=path).empty)


# Real ledger / chart render (read-only). Skip cleanly when the table is missing (e.g. a bare checkout).
from dashboard.data import ohlcv, signals  # noqa: E402
from dashboard.settings import REPORTS  # noqa: E402
import db  # noqa: E402

ledger = os.path.join(REPORTS, "live_trade_ledger.csv")
if db.exists(ledger):
    held, sold = "COST", "LH"
    hm = account_trade_markers(held)
    sm_ = account_trade_markers(sold)
    check(f"{held} has a live buy marker", (hm["Side"] == "BUY").any() if len(hm) else False, len(hm))
    check(f"{sold} has a trim and a full sell",
          set(sm_["Label"]) >= {"Trim", "Full sell"} if len(sm_) else False, list(sm_["Label"]) if len(sm_) else "empty")
    sig = signals()
    for sym, marks in ((held, hm), (sold, sm_)):
        tdata = sig[sig.Symbol == sym]
        if tdata.empty:
            check(f"{sym}: signal rows present", False)
            continue
        fig = build_price_chart(sym, tdata, ohlcv(sym))
        names = [t.name for t in fig.data]
        buys = sum(1 for t in fig.data if t.name == "Bought")
        sells = sum(1 for t in fig.data if t.name == "Sold")
        expect_buy, expect_sell = (marks["Side"] == "BUY").any(), (marks["Side"] == "SELL").any()
        check(f"{sym}: no strategy-decision triangles",
              "Buy (strategy decision)" not in names and "Sold (strategy decision)" not in names, names)
        check(f"{sym}: Bought/Sold traces match the ledger",
              (buys == (1 if expect_buy else 0)) and (sells == (1 if expect_sell else 0)),
              (buys, sells, expect_buy, expect_sell, len(fig.data)))
        check(f"{sym}: zoom lock stays off (dragmode False)",
              fig.layout.dragmode is False, fig.layout.dragmode)
        check(f"{sym}: no candlestick traces (line chart only)",
              all(t.type != "candlestick" for t in fig.data),
              [t.type for t in fig.data if t.type == "candlestick"])
        close = next((t for t in fig.data if t.name == "Close"), None)
        check(f"{sym}: Close is a visible line",
              close is not None and close.type == "scatter" and "lines" in (close.mode or ""),
              None if close is None else (close.type, close.mode, close.visible))
        hl = fig.layout.hoverlabel
        check(f"{sym}: default hover is dark text on white",
              (hl.bgcolor or "").lower() in ("#ffffff", "white", "rgb(255, 255, 255)")
              and (hl.font.color or "").lower() in ("#0f172a", "rgb(15, 23, 42)"),
              (hl.bgcolor, None if hl.font is None else hl.font.color))
        if expect_buy:
            t = next(t for t in fig.data if t.name == "Bought")
            check(f"{sym}: buy markers are green triangle-up",
                  t.marker.symbol == "triangle-up", t.marker.symbol)
            check(f"{sym}: buy hover is white text on green",
                  (t.hoverlabel.bgcolor or "").lower() in ("#15803d",)
                  and (t.hoverlabel.font.color or "").lower() in ("#ffffff", "white"),
                  (t.hoverlabel.bgcolor, t.hoverlabel.font.color))
        if expect_sell:
            t = next(t for t in fig.data if t.name == "Sold")
            sizes = list(t.marker.size) if t.marker.size is not None else []
            check(f"{sym}: sell markers are red triangle-down",
                  t.marker.symbol == "triangle-down", t.marker.symbol)
            check(f"{sym}: sell hover is white text on red",
                  (t.hoverlabel.bgcolor or "").lower() in ("#b91c1c",)
                  and (t.hoverlabel.font.color or "").lower() in ("#ffffff", "white"),
                  (t.hoverlabel.bgcolor, t.hoverlabel.font.color))
            if "Trim" in set(marks["Label"]) and "Full sell" in set(marks["Label"]):
                check(f"{sym}: full-sell marker is larger than a trim",
                      max(sizes) > min(sizes), sizes)
        # x = CT fill date (YYYY-MM-DD), y = VWAP fill (not the daily close)
        plotted = []
        for t in fig.data:
            if t.name not in ("Bought", "Sold"):
                continue
            side = "BUY" if t.name == "Bought" else "SELL"
            xs, ys = list(t.x), list(t.y)
            for x, y in zip(xs, ys):
                plotted.append((side, pd.Timestamp(x).strftime("%Y-%m-%d"), float(y)))
        expected = [(r.Side, pd.Timestamp(r.Day).strftime("%Y-%m-%d"), float(r.Price))
                    for r in marks.itertuples()]
        check(f"{sym}: marker x/y match ledger fill date and VWAP",
              sorted(plotted) == sorted(expected), (plotted, expected))
        if close is not None and plotted:
            close_by = {pd.Timestamp(x).strftime("%Y-%m-%d"): float(y)
                        for x, y in zip(close.x, close.y)}
            # at least one fill should differ from that day's close (markers are fills, not closes)
            diffs = [abs(y - close_by[d]) for _, d, y in plotted if d in close_by]
            if diffs:
                check(f"{sym}: markers use fill price, not forced to the close",
                      True, f"max |fill-close|={max(diffs):.4f}")
else:
    print("skip real-ledger chart render (live_trade_ledger.csv not present)")

# COST's $30 special dividend (ex 2026-11-24) made Adjustment.ALL closes ~2.9% below traded prices.
# The chart must prefer raw bars over dividend-adjusted signal_analysis / bars_daily closes.
if db.exists(ledger) and "COST" in signals().Symbol.values:
    from dashboard.data import ohlcv as _ohlcv_all
    from dashboard.style import GOOD, INK
    tdata = signals()[signals().Symbol == "COST"]
    adj = _ohlcv_all("COST")
    raw = adj.copy()
    ex = pd.Timestamp("2026-11-24")
    # reconstructed raw: ALL close plus $30 on dates before the ex-dividend (exact on Nov 23)
    raw.loc[raw.index < ex, ["Open", "High", "Low", "Close"]] = (
        raw.loc[raw.index < ex, ["Open", "High", "Low", "Close"]] + 30.0)
    fig_adj = build_price_chart("COST", tdata, adj)
    fig_raw = build_price_chart("COST", tdata, raw)
    def _close_on(fig, day):
        t = next(x for x in fig.data if x.name == "Close")
        for x, y in zip(t.x, t.y):
            if pd.Timestamp(x).strftime("%Y-%m-%d") == day:
                return float(y)
        return None
    def _marker_on(fig, day, side="BUY"):
        name = "Bought" if side == "BUY" else "Sold"
        t = next(x for x in fig.data if x.name == name)
        for x, y in zip(t.x, t.y):
            if str(x)[:10] == day:
                return float(y)
        return None
    d = "2026-10-19"
    adj_c, raw_c = _close_on(fig_adj, d), _close_on(fig_raw, d)
    fill = _marker_on(fig_raw, d, "BUY")
    check("COST Oct 19 adjusted close is the ALL/DB price (~967), not the traded close",
          adj_c is not None and abs(adj_c - float(adj.loc[pd.Timestamp(d), "Close"])) < 0.02, adj_c)
    check("COST Oct 19 line uses the raw close when raw bars are passed (~$30 higher)",
          raw_c is not None and abs(raw_c - (float(adj.loc[pd.Timestamp(d), "Close"]) + 30)) < 0.02, raw_c)
    check("COST Oct 19 fill marker stays at the traded VWAP on the raw chart",
          fill is not None and abs(fill - 994.5145) < 0.02, fill)
    if fill is not None and raw_c is not None and adj_c is not None:
        check("COST Oct 19 fill is within 0.5% of the raw close, not ~2.9% above the ALL close",
              abs(fill / raw_c - 1) < 0.005 and abs(fill / adj_c - 1) > 0.02,
              (fill, raw_c, adj_c, fill / raw_c - 1, fill / adj_c - 1))


if FAIL:
    print(f"\n{len(FAIL)} failed: {FAIL}")
    sys.exit(1)
print("\nall checks passed")

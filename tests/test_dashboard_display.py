"""Dashboard display (mobile tables, no-box-zoom charts, numeric $ sort). No orders, no launchd.
Run: python tests/test_dashboard_display.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import pandas as pd
import plotly.graph_objects as go

FAIL = []

def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({info})" if info and not ok else ""))
    if not ok:
        FAIL.append(name)


from dashboard.style import (  # noqa: E402
    CSS, MONEY, PLOTLY_NO_ZOOM, default_column_config, lock_chart_zoom, sort_cell_value,
)

# ---- $ / % header-click sort (formatted text must still sort as numbers)
check("+$12,345 sorts as 12345", sort_cell_value("+$12,345") == 12345.0)
check("-$800 sorts as -800", sort_cell_value("-$800") == -800.0)
check("$0 sorts as 0", sort_cell_value("$0") == 0.0)
check("+$0 sorts as 0", sort_cell_value("+$0") == 0.0)
check("+1.25% sorts as 1.25", sort_cell_value("+1.25%") == 1.25)
check("-4.10% sorts as -4.10", sort_cell_value("-4.10%") == -4.10)
check("data-v wins over the displayed text", sort_cell_value("+$9", data_v="-12.5") == -12.5)
check("blank cell is missing, not zero", sort_cell_value("") is None and sort_cell_value("—") is None)
# the old parser (strip only % + ,) made every $ cell NaN, so Total $ could not sort
old = lambda t: __import__("math").isnan(__import__("builtins").float("nan") if True else 0)
import math
def _old_parse(t):
    try:
        return float(t.replace("%", "").replace("+", "").replace(",", ""))
    except ValueError:
        return math.nan
check("old parser cannot read Total $ (the bug)", math.isnan(_old_parse("+$1,234")) and math.isnan(_old_parse("-$800")))
vals = [sort_cell_value(t) for t in ("+$2,000", "-$500", "$0", "+$12,000", "-$1,200")]
check("Total $ ascending is numeric, not text", sorted(vals) == [-1200.0, -500.0, 0.0, 2000.0, 12000.0], vals)

# ---- shared table helper: values stay numeric, columns get compact NumberColumn / name widths
df = pd.DataFrame({
    "Strategy": ["Live: Short-term relative strength, skip stretched buys", "QQQ (comparison)"],
    "Value $": [180000.0, 190000.0],
    "Total $": [-5000.0, 5000.0],
    "Today %": [1.25, -0.4],
})
cfg = default_column_config(df)
check("Total $ and Value $ stay float64", df["Total $"].dtype == float and df["Value $"].dtype == float)
check("Total $ gets a dollar NumberColumn (numeric sort)",
      cfg["Total $"]["type_config"]["type"] == "number" and cfg["Total $"]["type_config"]["format"] == "dollar",
      cfg["Total $"])
check("Strategy name column is a narrow text column",
      cfg["Strategy"]["type_config"]["type"] == "text" and cfg["Strategy"]["width"] == 140)

# MONEY used by every st.dataframe $ column is compact
check("MONEY format is dollar (numeric underneath)",
      MONEY["type_config"]["format"] == "dollar")

# ---- mobile CSS for Streamlit tables
check("mobile CSS lets dataframes scroll sideways",
      "overflow-x: auto !important" in CSS and "stDataFrame" in CSS and "min-width: 42rem" in CSS)
check("data_editor gets the same mobile scroll rule", "stDataEditor" in CSS)

# ---- charts: same no-box-zoom config as the Stock Analysis tab
fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1]))
fig.update_layout(dragmode="zoom")
lock_chart_zoom(fig)
xfixed = fig.layout.xaxis.fixedrange
yfixed = fig.layout.yaxis.fixedrange
check("lock_chart_zoom disables box zoom and axis drag",
      fig.layout.dragmode is False and xfixed is True and yfixed is True,
      (fig.layout.dragmode, xfixed, yfixed))
check("PLOTLY_NO_ZOOM hides the mode bar and blocks scroll/double-click zoom",
      PLOTLY_NO_ZOOM["displayModeBar"] is False and PLOTLY_NO_ZOOM["scrollZoom"] is False
      and PLOTLY_NO_ZOOM["doubleClick"] is False)

from dashboard.details import forward_test as fd  # noqa: E402
from dashboard.details import equity_chart as ec  # noqa: E402
from dashboard.style import lock_chart_zoom as _lock  # already imported

check("leaderboard CSS scrolls sideways and pins/truncates the name column on a phone",
      "overflow-x:auto" in fd.BOARD_CSS and "th.strategy,td.strategy{max-width:9.5rem}" in fd.BOARD_CSS.replace(" ", "")
      or ("overflow-x:auto" in fd.BOARD_CSS and "max-width:9.5rem" in fd.BOARD_CSS),
      fd.BOARD_CSS[fd.BOARD_CSS.find(".wrap"):fd.BOARD_CSS.find(".wrap")+200])
check("leaderboard sort uses data-v / strips $ so Total $ sorts numerically",
      "dataset.v" in fd.SORT_JS and "replace(/[^0-9.]/g,'')" in fd.SORT_JS)
check("strategy name uses a fixed tooltip (not a CSS hover clipped by overflow-x)",
      'id=\'sa-tip\'' in fd.SORT_JS and "position:fixed" in fd.BOARD_CSS
      and "mouseenter" in fd.SORT_JS and "stopPropagation" in fd.SORT_JS
      and "td:hover .pd-t" not in fd.BOARD_CSS and "display:none" in fd.BOARD_CSS)
check("_fmt_cell keeps a numeric data-v on Total $",
      'data-v="-1234.0"' in fd._fmt_cell("Total $", -1234, ["Total $"], [])
      and "-$1,234" in fd._fmt_cell("Total $", -1234, ["Total $"], []))

# equity figure uses the shared helper (fixedrange / dragmode False)
eq = pd.DataFrame({"equity": [100.0, 110.0], "flow": [0.0, 0.0], "twr": [1.0, 1.1]},
                  index=pd.to_datetime(["2026-10-29", "2026-10-30"]))
fig2 = ec.equity_figure(eq, {}, shown=())
check("trading-account equity chart is locked against box zoom",
      fig2.layout.dragmode is False and fig2.layout.xaxis.fixedrange is True
      and fig2.layout.yaxis.fixedrange is True,
      (fig2.layout.dragmode, fig2.layout.xaxis.fixedrange, fig2.layout.yaxis.fixedrange))

# ---- leaderboard display: week columns newest first (stored reports stay Week 1..N)
raw = pd.DataFrame({
    "Rank": [1, 2],
    "Strategy": ["Paper A", "QQQ (comparison)"],
    "Week 2 %": [1.0, 0.5],
    "Week 1 %": [2.0, 0.4],
    "Week 5 %": [3.0, 0.3],
    "This week (so far) %": [-0.2, 0.1],
    "Total return %": [5.0, 1.2],
    "Max drawdown %": [-4.0, -1.0],
})
shown = fd.tidy_board(raw, "Oct 29")
week_cols = [c for c in shown.columns if c.startswith("Week ") and "so far" not in c]
so_far = "This week (so far) %"
head = list(shown.columns)
check("display weeks are newest first (Week 5, 2, 1), even if the source was 2, 1, 5",
      week_cols == ["Week 5 %", "Week 2 %", "Week 1 %"], week_cols)
check("This week (so far) sits just before the completed weeks, after Today %",
      head.index("Today %") < head.index(so_far) < head.index("Week 5 %")
      and head[:6] == ["Rank", "Strategy", "Rule", "Value $", "Total $", "Today %"]
      and head[head.index("Week 1 %") + 1:] == ["Total since Oct 29 %", "Max drawdown %"],
      head)
# Top 5 still keys off the latest-week column by name, not position
wk_board, wk_label = fd.by_this_week(shown)
check("Top 5 card still uses This week (so far) % by name, not the leftmost week column",
      wk_label == "This week" and so_far in shown.columns and "_wk" in wk_board.columns,
      wk_label)

print("\nDISPLAY TESTS OK" if not FAIL else f"\nDISPLAY TEST FAILURES ({len(FAIL)}): {FAIL}")
sys.exit(1 if FAIL else 0)

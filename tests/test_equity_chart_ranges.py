"""Trading Account portfolio chart ranges (Dec 18, 2026). Chirag: 1D every minute, 5D every 5 minutes, 1M / 3M / 1Y / 2Y
every 15 minutes. Checks the bar size asked of Alpaca, the 15Min chunking (Alpaca refuses 15Min spans over 30 days) and
its disk cache of finished chunks, the previous-close start of 5D / 15Min views, gains from each range's own start,
deposits left out of the gain, and the dated x ticks. Alpaca is faked: no network, no account calls."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolate  # noqa: F401,E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from dashboard.details import equity_chart as ec  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if not ok else ""))
    if not ok:
        FAILS.append(name)


NY = "America/New_York"
TODAY = pd.Timestamp("2026-12-18")
SESSIONS = list(pd.bdate_range("2026-10-09", "2026-12-18"))
STEP = {"1Min": 1, "5Min": 5, "15Min": 15}


def daily_stamp(d):
    return int((d.tz_localize(NY) + pd.Timedelta(hours=20)).timestamp())


def bars(days, step):
    ts, eq = [], []
    for d in days:
        t = d.tz_localize(NY) + pd.Timedelta(hours=9, minutes=30)
        end = d.tz_localize(NY) + (pd.Timedelta(hours=12) if d == TODAY else pd.Timedelta(hours=16))
        while t < end:
            ts.append(int(t.timestamp()))
            eq.append(170000.0 + 3.0 * len(ts))
            t += pd.Timedelta(minutes=step)
    return ts, eq


class FakeAccount:
    calls = []

    def _get(self, path, q=None):
        q = dict(q or {})
        FakeAccount.calls.append((path, q))
        if path == "/account":
            return {"equity": "180000", "last_equity": "175000"}
        tf = q.get("timeframe")
        if tf == "1D":
            days = [d for d in SESSIONS if d < TODAY and str(d.date()) >= q.get("start", "0") and str(d.date()) <= q.get("end", "9999")]
            return {"timestamp": [daily_stamp(d) for d in days], "equity": [160000.0 + 100.0 * SESSIONS.index(d) for d in days]}
        if tf == "15Min":
            if "period" in q:
                raise AssertionError("15Min with period is refused by Alpaca beyond 30 days")
            s, e = pd.Timestamp(q["start"]), pd.Timestamp(q["end"])
            if (e - s).days > 30:
                raise AssertionError("Alpaca: invalid timeframe 15Min for days > 30")
            days = [d for d in SESSIONS if s <= d < e]          # end is exclusive
        else:
            days = [TODAY] if q.get("period") == "1D" else [d for d in SESSIONS if d >= pd.Timestamp("2026-12-14")]
        ts, eq = bars(days, STEP[tf])
        return {"timestamp": ts, "equity": eq}


import alpaca_paper  # noqa: E402

alpaca_paper.PaperAccount = FakeAccount
BENCH_CALLS = []


def fake_bench(index, tf):
    BENCH_CALLS.append(tf)
    return {s: pd.Series([100.0 + i for i in range(len(index))], index=index) for s in ec.BENCH}


ec._benchmarks = fake_bench
ec.CACHE_FILE = os.path.join(tempfile.mkdtemp(prefix="eq_cache_"), "equity_15min_cache.json")

now = pd.Timestamp.now(tz=NY)
if now.tz_localize(None).normalize() != TODAY or not (now.weekday() < 5 and now.hour * 60 + now.minute >= 570):
    print("SKIP: this test's fake sessions assume Friday Dec 18, 2026 during market hours")
    sys.exit(0)

series = ec.equity_series.__wrapped__


def asked(tf):
    return [q for p, q in FakeAccount.calls if p.endswith("portfolio/history") and q.get("timeframe") == tf]


# 1D: every minute
FakeAccount.calls = []
d1, b1 = series("1D")
check("1D asks Alpaca for 1Min bars", len(asked("1Min")) == 1 and not asked("5Min"), FakeAccount.calls)
steps = pd.Series(d1.index).diff().dropna().dt.total_seconds().div(60)
check("1D: one point per minute", (steps.iloc[1:-1] == 1).all() and len(d1) in (151, 152), (len(d1), steps.value_counts().to_dict()))
check("1D starts at yesterday's close and ends at the live equity",
      float(d1.equity.iloc[0]) == 175000.0 and float(d1.equity.iloc[-1]) == 180000.0)
check("1D: GET /account once", sum(1 for p, _ in FakeAccount.calls if p == "/account") == 1)

# 5D: every 5 minutes
FakeAccount.calls = []
d5, b5 = series("5D")
check("5D asks Alpaca for 5Min bars", len(asked("5Min")) == 1 and not asked("15Min"), FakeAccount.calls)
per_day = pd.Series(d5.index.tz_convert(NY).date).value_counts().sort_index()
check("5D: 5-minute points across the 5 sessions (+ the previous close)",
      list(per_day.values) == [1, 78, 78, 78, 78, 30 + 1], per_day.to_dict())
check("5D starts at the close before its first session (Dec 11, 3:59 PM ET)",
      d5.index[0].tz_convert(NY).strftime("%Y-%m-%d %H:%M") == "2026-12-11 15:59", d5.index[0])
fig5 = ec.equity_figure(d5, b5, ("QQQ",), intraday=True, view="5D")
check("5D: one dated x tick per session", list(fig5.layout.xaxis.ticktext) ==
      ["Fri Dec 11", "Mon Dec 14", "Tue Dec 15", "Wed Dec 16", "Thu Dec 17", "Fri Dec 18"], fig5.layout.xaxis.ticktext)
fig1 = ec.equity_figure(d1, b1, (), intraday=True, view="1D")
check("1D: time-of-day ticks", fig1.layout.xaxis.tickformat == "%-I:%M %p")
check("intraday views hide nights and weekends", len(fig5.layout.xaxis.rangebreaks) == 2)

# 1M / 3M / 1Y / 2Y: every 15 minutes
FakeAccount.calls = []
dm, bm = series("1M")
q15 = asked("15Min")
check("1M asks for 15Min bars in start/end chunks of <= 28 days", q15 and all(
      "period" not in q and (pd.Timestamp(q["end"]) - pd.Timestamp(q["start"])).days <= 28 for q in q15), q15)
check("1M chunks reach tomorrow (end is exclusive, so today is included)", q15[-1]["end"] == "2026-12-19", q15)
steps = pd.Series(dm.index).diff().dropna().dt.total_seconds().div(60)
check("1M: 15-minute points", steps.value_counts().index[0] == 15 and len(dm) > 500, (len(dm), steps.value_counts().head(2).to_dict()))
m_start = TODAY - pd.DateOffset(months=1)
first_session = min(d for d in SESSIONS if d >= m_start)
check("1M starts at the close of the session before its first day",
      dm.index[0].tz_convert(NY).normalize().tz_localize(None) < first_session
      and dm.index[1].tz_convert(NY).strftime("%H:%M") == "09:30", (dm.index[0], first_session))
check("1M ends at the live equity", float(dm.equity.iloc[-1]) == 180000.0)
check("benchmarks aligned to every point", all(len(v) == len(dm) and v.notna().all() for v in bm.values()))
figm = ec.equity_figure(dm, bm, (), intraday=True, view="1M")
check("1M: dated ticks and intraday rangebreaks", figm.layout.xaxis.tickformat == "%b %-d" and len(figm.layout.xaxis.rangebreaks) == 2)

cached = ec._cache_read()
check("finished 15Min chunks are cached on disk", len(cached) >= 1, list(cached))
FakeAccount.calls = []
d3, b3 = series("3M")
q15 = asked("15Min")
check("3M: chunks of <= 28 days, finished chunks served from the cache", len(q15) < 3 and len(q15) >= 1, q15)
check("3M starts Oct 9 (account history start), 15-minute points", d3.index[0].tz_convert(NY).strftime("%Y-%m-%d %H:%M") == "2026-10-09 09:30"
      and len(d3) > 1200, (d3.index[0], len(d3)))
for v in ("1Y", "2Y"):
    dv, _ = series(v)
    check(f"{v}: same 15-minute line since Oct 9 as 3M", len(dv) == len(d3), len(dv))
check("3M points are sorted and unique", d3.index.is_monotonic_increasing and not d3.index.duplicated().any())

# deposit inside a 15Min window is not a gain
dep = d3.copy()
k = len(dep) // 2
dep.iloc[k:, dep.columns.get_loc("equity")] += 5000.0
dep.iloc[k, dep.columns.get_loc("flow")] = 5000.0
prev = dep["equity"].shift(1)
ratio = ((dep["equity"] - dep["flow"]) / prev).where((prev > 0), 1.0)
ratio.iloc[0] = 1.0
dep["twr"] = ratio.cumprod()
check("a deposit is left out of the $ gain", abs(ec.gains(dep)["gain"] - ec.gains(d3)["gain"]) < 1e-6,
      (ec.gains(dep), ec.gains(d3)))

print("FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
sys.exit(1 if FAILS else 0)

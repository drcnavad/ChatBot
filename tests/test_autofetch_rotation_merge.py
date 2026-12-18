"""company_report_autofetch.py (Dec 11, 2026): continuous rotation with no staleness window (never-attempted first, then
oldest last attempt, cooldown kept), and merge saves by (Symbol, FiscalDateEnding): new quarters appended, overlapping
quarters updated (blank new field keeps the stored value), stored quarters missing from the pull kept, no duplicates.
Uses a temp DB only; no Alpha Vantage calls. Run: python tests/run_tests.py"""
import os
import sys
import tempfile
from datetime import date, datetime, time as dtime, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["STOCK_ANALYSIS_DB"] = os.path.join(tempfile.mkdtemp(), "autofetch.db")
os.environ.setdefault("ALPHAVANTAGE_API_KEY", "test-dummy-key")
import pandas as pd  # noqa: E402

import db  # noqa: E402
import company_report_autofetch as cra  # noqa: E402

FAIL = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail and not ok else ""))
    if not ok:
        FAIL.append(name)


def fake_now(d):
    return type("DT", (datetime,), {"now": classmethod(lambda cls: datetime.combine(d, dtime(13, 5)))})


def row(sym, q, **vals):
    r = {c: None for c in cra.OUTPUT_COLUMNS}
    r.update(Symbol=sym, FiscalDateEnding=q, DateAdded="2026-09-28 00:00:00")
    r.update(vals)
    return r


# --- merge ---------------------------------------------------------------------------------------------------------
stored = pd.DataFrame([
    row("AAA", "2021-03-31", TotalRevenue=10.0, NetIncome=1.0, CashAndEquivalents=5.0),
    row("AAA", "2021-06-30", TotalRevenue=11.0, NetIncome=1.1, CashAndEquivalents=6.0),
    row("AAA", "2022-03-31", TotalRevenue=12.0, NetIncome=1.2, CashAndEquivalents=7.0, TotalDebt=3.0),
    row("AAA", "2022-06-30", TotalRevenue=13.0, NetIncome=1.3, CashAndEquivalents=8.0, TotalDebt=3.5),
    row("BBB", "2022-06-30", TotalRevenue=99.0),
])
pulled = pd.DataFrame([
    row("AAA", "2022-03-31 00:00:00", TotalRevenue=12.5, NetIncome=1.25, CashAndEquivalents=None, TotalDebt="",
        DateAdded="2026-12-14"),
    row("AAA", "2022-06-30", TotalRevenue=13.5, NetIncome=1.35, CashAndEquivalents=8.5, TotalDebt=3.6, DateAdded="2026-12-14"),
    row("AAA", "2022-09-30", TotalRevenue=14.0, NetIncome=1.4, DateAdded="2026-12-14"),
    row("AAA", "2022-09-30", TotalRevenue=14.0, NetIncome=1.4, DateAdded="2026-12-14"),   # duplicate in the pull
])
m = cra.merge_fundamentals(stored, pulled)
a = m[m.Symbol == "AAA"].set_index("FiscalDateEnding")
check("merge: old quarters missing from the pull are kept", {pd.Timestamp("2021-03-31"), pd.Timestamp("2021-06-30")} <= set(a.index)
      and a.loc[pd.Timestamp("2021-03-31"), "TotalRevenue"] == 10.0)
check("merge: overlapping quarter takes the new value", a.loc[pd.Timestamp("2022-06-30"), "TotalRevenue"] == 13.5
      and a.loc[pd.Timestamp("2022-03-31"), "NetIncome"] == 1.25)
check("merge: blank new field (NaN or '') keeps the stored value",
      a.loc[pd.Timestamp("2022-03-31"), "CashAndEquivalents"] == 7.0 and a.loc[pd.Timestamp("2022-03-31"), "TotalDebt"] == 3.0)
check("merge: new quarter appended", pd.Timestamp("2022-09-30") in a.index and a.loc[pd.Timestamp("2022-09-30"), "TotalRevenue"] == 14.0)
check("merge: other symbols untouched", m[m.Symbol == "BBB"].TotalRevenue.tolist() == [99.0])
check("merge: no duplicate (Symbol, FiscalDateEnding)", not m.duplicated(cra.KEY).any() and len(a) == 5, len(a))
check("merge: DateAdded keeps the first-stored date on updated quarters",
      str(a.loc[pd.Timestamp("2022-06-30"), "DateAdded"]).startswith("2026-09-28"))
dup_stored = pd.concat([stored, pd.DataFrame([row("AAA", "2022-06-30", TotalRevenue=13.0)])], ignore_index=True)
check("merge: duplicates already stored for the symbol collapse to one row",
      not cra.merge_fundamentals(dup_stored, pulled).duplicated(cra.KEY).any())
check("merge: empty table -> pull saved as is", len(cra.merge_fundamentals(pd.DataFrame(columns=["Symbol"]), pulled)) == 3)

# save_fundamentals through the DB layer (temp DB)
stored.pipe(db.to_csv, cra.BALANCE_CSV, index=False)
cra.save_fundamentals(pulled)
cra.save_fundamentals(pulled)
saved = db.read_csv(cra.BALANCE_CSV, parse_dates=["FiscalDateEnding"])
check("save: repeated saves stay duplicate-free and keep history", len(saved) == 6 and not saved.duplicated(cra.KEY).any(), len(saved))

# --- rotation ------------------------------------------------------------------------------------------------------
U = list(cra.ALL_SYMBOLS)
today = date(2026, 12, 14)
recent = today - timedelta(days=100)   # older than any former staleness window
log = pd.DataFrame([[s, recent, "ok", "ok"] for s in U[3:]], columns=["Symbol", "RunDate", "IncomeStatus", "BalanceStatus"])
log.loc[log.Symbol == U[5], "RunDate"] = recent - timedelta(days=30)
cra.load_run_log = lambda: log
cra.datetime = fake_now(today)
due, cool, incd = cra.get_stale_symbols()
check("rotation: every symbol is eligible even if fetched recently (no staleness window)", set(due) == set(U), len(due))
check("rotation: never-attempted symbols first", set(due[:3]) == set(U[:3]), due[:5])
check("rotation: then the oldest last attempt", due[3] == U[5], due[3:6])

log2 = pd.concat([log, pd.DataFrame([[U[3], today - timedelta(days=1), "ok", "ok"]], columns=log.columns)], ignore_index=True)
cra.load_run_log = lambda: log2
due2, _, incd2 = cra.get_stale_symbols()
check("rotation: a symbol attempted yesterday is in cooldown (protects the daily API budget)", U[3] in incd2 and U[3] not in due2)
log3 = pd.concat([log, pd.DataFrame([[U[3], today - timedelta(days=1), "rate_limit", "skipped"]], columns=log.columns)],
                 ignore_index=True)
cra.load_run_log = lambda: log3
due3, _, _ = cra.get_stale_symbols()
check("rotation: a rate-limited attempt does not count, so the symbol is retried", U[3] in due3)

print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED")
sys.exit(1 if FAIL else 0)

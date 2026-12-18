"""
company_report_autofetch.py
---------------------------
Fetches quarterly income statement + balance sheet data from Alpha Vantage and saves
the merged rows (amounts in millions) to Reports/balance_sheet.csv, the input for
company_report_processing.ipynb.

Daily rotation (default, Dec 11, 2026: continuous, no staleness window):
  - Each run fetches up to MAX_STOCKS symbols: never-attempted first, then the ones whose last attempt is oldest
  - Symbols attempted within the cooldown are skipped, so a second run on the same day (or a failed symbol) does not
    burn API calls on symbols that were just tried; the cooldown is shorter than one full pass, so it never stalls
  - Empty API responses are logged + alerted; existing rows are never wiped
  - Saves merge by (Symbol, FiscalDateEnding): new quarters are appended, stored quarters in the pull are updated
    (a blank new value keeps the stored value), stored quarters missing from the pull are kept

Manual: set MANUAL_SYMBOL = "TICKER" to fetch one stock right now (skips rotation).

Limits: Alpha Vantage free tier = 25 calls/day, 2 calls per stock, 13s between calls.

Usage:
  python company_report_autofetch.py
Schedule with cron (daily at 7am):
  0 7 * * * cd "/path/to/Stock Analysis" && python company_report_autofetch.py
"""

import json
import os
import time
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import db  # noqa: E402  tables live in SQLite (db.py), not CSV files
import requests
from dotenv import load_dotenv

import sector_mapping

# --- CONFIG ------------------------------------------------------------------

MANUAL_SYMBOL = ""  # e.g. "UPST" -> fetch only this stock now; "" -> daily rotation

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
ALPHA_VANTAGE_API = os.getenv("ALPHAVANTAGE_API_KEY")
if not ALPHA_VANTAGE_API:
    raise EnvironmentError("Missing ALPHAVANTAGE_API_KEY in .env - add it to run the fundamentals step")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "Reports")
BALANCE_CSV = os.path.join(REPORTS_DIR, "balance_sheet.csv")
RUN_LOG_CSV = os.path.join(REPORTS_DIR, "fetch_run_log.csv")  # Symbol | RunDate | IncomeStatus | BalanceStatus
# Raw Alpha Vantage responses, one JSON per call, kept for diagnosing gaps (Dec 11, 2026). Reports/ is git-ignored.
RAW_DIR = os.path.join(REPORTS_DIR, "av_raw")
RAW_KEEP_DAYS = 400

# Dec 11, 2026 (Chirag): no staleness window any more; the rotation cycles through ALL_SYMBOLS continuously.
MAX_STOCKS = 12      # 25 API calls/day / 2 calls per stock
CALL_DELAY_SEC = 13  # free tier = 5 calls/min
YEARS_TO_KEEP = 5
COOLDOWN_DAYS = None  # None = ceil(len(ALL_SYMBOLS) / MAX_STOCKS), one full pass before repeats

# Fundamentals universe: from sector_mapping.py only (every tradable stock + its fundamentals_extra watchlist), so a stock
# added to / removed from sector_mapping is fetched / dropped automatically. No list of its own here.
ALL_SYMBOLS = list(sector_mapping.fundamentals_symbols)

# --- COLUMNS -----------------------------------------------------------------

INCOME_FIELDS = {
    "TotalRevenue": "totalRevenue",
    "GrossProfit": "grossProfit",
    "NetIncome": "netIncome",
    "OperatingIncome": "operatingIncome",
}
BALANCE_FIELDS = {
    "TotalAssets": "totalAssets",
    "TotalLiabilities": "totalLiabilities",
    "CommonStockSharesOutstanding": "commonStockSharesOutstanding",
    "TotalShareholderEquity": "totalShareholderEquity",
    "TotalDebt": "shortLongTermDebtTotal",                          # fallbacks in _debt()
    "CashAndEquivalents": "cashAndCashEquivalentsAtCarryingValue",  # fallbacks in _cash()
}
# Fallbacks (Dec 11, 2026): Alpha Vantage reports some of these as "None" for some companies / quarters.
CASH_FALLBACKS = ["cashAndShortTermInvestments", "cashAndCashEquivalentsAtCarryingValue"]
DEBT_TOTAL = "shortLongTermDebtTotal"
DEBT_PAIRS = [("shortTermDebt", "longTermDebt"), ("currentDebt", "longTermDebtNoncurrent"),
              ("shortTermDebt", "longTermDebtNoncurrent"), ("currentLongTermDebt", "longTermDebtNoncurrent")]
MILLIONS_COLS = [*INCOME_FIELDS, *BALANCE_FIELDS]
OUTPUT_COLUMNS = [
    "Symbol", "FiscalDateEnding", *INCOME_FIELDS, "OperatingMargin",
    *BALANCE_FIELDS, "BVPS", "Debt_to_Equity", "Date", "DateAdded",
]

# --- FETCH -------------------------------------------------------------------

def _num(v):
    """Alpha Vantage value -> float, or None when missing ("None", "", null, non-numeric)."""
    if v is None:
        return None
    t = str(v).strip()
    if t in ("", "None", "none", "null", "NaN", "-"):
        return None
    try:
        x = float(t)
    except ValueError:
        return None
    return x if np.isfinite(x) else None

def _cash(r):
    """Cash: cashAndShortTermInvestments, else cashAndCashEquivalentsAtCarryingValue (None if neither is reported)."""
    for k in CASH_FALLBACKS:
        x = _num(r.get(k))
        if x is not None:
            return x
    return None

def _debt(r):
    """Debt: shortLongTermDebtTotal, else the first component pair with at least one reported component (a missing
    component counts as 0 only when the other one is reported; a pair with both missing is skipped). None if nothing is reported."""
    x = _num(r.get(DEBT_TOTAL))
    if x is not None:
        return x
    for a, b in DEBT_PAIRS:
        va, vb = _num(r.get(a)), _num(r.get(b))
        if va is not None or vb is not None:
            return (va or 0.0) + (vb or 0.0)
    return None

def _save_raw(function, symbol, data):
    """Keep the raw response (Reports/av_raw/<SYMBOL>_<FUNCTION>_<YYYYMMDD>.json); never fails the fetch."""
    try:
        os.makedirs(RAW_DIR, exist_ok=True)
        with open(os.path.join(RAW_DIR, "%s_%s_%s.json" % (symbol, function, datetime.now().strftime("%Y%m%d"))), "w") as fh:
            json.dump(data, fh)
        cutoff = time.time() - RAW_KEEP_DAYS * 86400
        for fn in os.listdir(RAW_DIR):
            fp = os.path.join(RAW_DIR, fn)
            if fn.endswith(".json") and os.path.getmtime(fp) < cutoff:
                os.remove(fp)
    except Exception as e:
        print(f"  [!] could not save raw {function} response for {symbol}: {e}")

def fetch_statement(function, symbol, fields):
    """Quarterly reports as a DataFrame; None on rate limit, empty on no data/error."""
    try:
        data = requests.get(
            "https://www.alphavantage.co/query",
            params={"function": function, "symbol": symbol, "apikey": ALPHA_VANTAGE_API},
            timeout=30,
        ).json()
    except Exception as e:
        print(f"  [!] {function} request failed for {symbol}: {e}")
        return pd.DataFrame()
    _save_raw(function, symbol, data)
    if "Note" in data or "Information" in data:
        return None
    rows = []
    for r in data.get("quarterlyReports", []):
        row = {"Symbol": symbol, "FiscalDateEnding": r.get("fiscalDateEnding"),
               **{col: r.get(key) for col, key in fields.items()}}
        if function == "BALANCE_SHEET":
            row["TotalDebt"], row["CashAndEquivalents"] = _debt(r), _cash(r)
        rows.append(row)
    return pd.DataFrame(rows)

# --- TRANSFORM + SAVE --------------------------------------------------------

def build_fundamentals(income, balance):
    """Merge raw income + balance rows into the balance_sheet.csv format."""
    income, balance = (
        d.assign(FiscalDateEnding=pd.to_datetime(d["FiscalDateEnding"], errors="coerce"))
        for d in (income, balance)
    )
    df = income.merge(balance, on=["Symbol", "FiscalDateEnding"], how="outer")
    bad_dates = int(df["FiscalDateEnding"].isna().sum())
    if bad_dates:
        print(f"  [!] {bad_dates} row(s) dropped: missing or unparseable FiscalDateEnding "
              f"({sorted(df.loc[df['FiscalDateEnding'].isna(), 'Symbol'].unique())})")
    df = df[df["FiscalDateEnding"] >= pd.Timestamp.today() - pd.DateOffset(years=YEARS_TO_KEEP)].copy()
    df[MILLIONS_COLS] = df[MILLIONS_COLS].apply(pd.to_numeric, errors="coerce")
    df["OperatingMargin"] = (df["OperatingIncome"] / df["TotalRevenue"].replace(0, np.nan) * 100).round(2)
    df["BVPS"] = (df["TotalShareholderEquity"] / df["CommonStockSharesOutstanding"].replace(0, np.nan)).round(2)
    df["Debt_to_Equity"] = (df["TotalLiabilities"] / df["TotalShareholderEquity"]).round(2)
    df[MILLIONS_COLS] = df[MILLIONS_COLS] / 1_000_000
    df = df.replace([np.inf, -np.inf], np.nan)
    df["Date"] = df["DateAdded"] = pd.Timestamp.today().normalize()
    # No per-company outlier clipping: clamping a company's own quarters to Q1/Q3 +- 1.5 IQR flattened the newest
    # quarters of every fast grower (e.g. NVDA's last two quarters showed the same capped net income and assets).
    return df.sort_values(["Symbol", "FiscalDateEnding"])[OUTPUT_COLUMNS]

KEY = ["Symbol", "FiscalDateEnding"]

def _day(s):
    """FiscalDateEnding as a normalized Timestamp (date only), so '2026-06-30' and '2026-06-30 00:00:00' match."""
    return pd.to_datetime(s, errors="coerce", format="mixed").dt.normalize()   # mixed: date-only and date+time text together

def _blank_to_nan(df):
    """Empty strings / 'None' / 'null' count as missing (only a genuinely new value replaces a stored one)."""
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(lambda v: np.nan if isinstance(v, str) and v.strip() in ("", "None", "none", "null", "NaN", "nan") else v)
    return df

def _collapse(df):
    """One row per (Symbol, FiscalDateEnding): the last row wins, its blanks filled from the earlier duplicates."""
    if df.empty or not df.duplicated(KEY).any():
        return df
    out = []
    for _, g in df.groupby(KEY, sort=False):
        row = g.iloc[-1].copy()
        for prev in range(len(g) - 2, -1, -1):
            row = row.where(row.notna(), g.iloc[prev])
        out.append(row)
    return pd.DataFrame(out, columns=df.columns).reset_index(drop=True)

def merge_fundamentals(existing, new_df):
    """Upsert new_df into existing by (Symbol, FiscalDateEnding) (Dec 11, 2026, Chirag):
      - a quarter in both: the new values, except a blank new field keeps the stored value
      - a quarter only in the pull: appended
      - a stored quarter not in the pull (older history, or any other symbol): kept unchanged
      - never more than one row per (Symbol, FiscalDateEnding)
    DateAdded keeps the date the quarter was first stored."""
    new = _blank_to_nan(new_df.copy())
    new["FiscalDateEnding"] = _day(new["FiscalDateEnding"])
    new = _collapse(new.dropna(subset=["FiscalDateEnding"]))
    if existing is None or existing.empty:
        return new.reindex(columns=OUTPUT_COLUMNS)
    old = _blank_to_nan(existing.copy())
    old["FiscalDateEnding"] = _day(old["FiscalDateEnding"])
    old = _collapse(old.dropna(subset=["FiscalDateEnding"]))
    cols = [c for c in OUTPUT_COLUMNS if c in old.columns or c in new.columns]
    old = old.reindex(columns=cols)
    new = new.reindex(columns=cols)
    oi = old.set_index(KEY)
    ni = new.set_index(KEY)
    both = ni.index.intersection(oi.index)
    updated = ni.loc[both].copy()
    if len(both):
        prev = oi.loc[both]
        for c in cols[2:]:
            updated[c] = updated[c].where(updated[c].notna(), prev[c])
        if "DateAdded" in cols:   # first-stored date stays
            updated["DateAdded"] = prev["DateAdded"].where(prev["DateAdded"].notna(), updated["DateAdded"])
    added = ni.loc[ni.index.difference(oi.index)]
    kept = oi.loc[oi.index.difference(ni.index)]
    merged = pd.concat([kept, updated, added]).reset_index()
    return merged.reindex(columns=OUTPUT_COLUMNS)

def save_fundamentals(new_df):
    """Merge these symbols' pulled quarters into balance_sheet.csv (see merge_fundamentals); other symbols stay untouched."""
    existing = (db.read_csv(BALANCE_CSV, parse_dates=["FiscalDateEnding"]) if db.exists(BALANCE_CSV)
                else pd.DataFrame(columns=["Symbol"]))   # first run: no table and no file yet
    result = merge_fundamentals(existing, new_df)
    result = result.sort_values(["Symbol", "FiscalDateEnding"], ascending=[True, False])
    assert not result.duplicated(KEY).any(), "duplicate (Symbol, FiscalDateEnding) after merge"
    result[OUTPUT_COLUMNS].pipe(db.to_csv, BALANCE_CSV, index=False)
    return result

# --- ROTATION ----------------------------------------------------------------

def load_run_log():
    if not db.exists(RUN_LOG_CSV):
        return pd.DataFrame(columns=["Symbol", "RunDate", "IncomeStatus", "BalanceStatus"])
    log = db.read_csv(RUN_LOG_CSV)
    log["RunDate"] = pd.to_datetime(log["RunDate"], errors="coerce").dt.date
    return log.dropna(subset=["RunDate"])

def log_run(symbol, income_status, balance_status):
    pd.DataFrame([[symbol, datetime.now().date(), income_status, balance_status]],
                 columns=["Symbol", "RunDate", "IncomeStatus", "BalanceStatus"]).pipe(db.to_csv, 
        RUN_LOG_CSV, mode="a", header=not db.exists(RUN_LOG_CSV), index=False
    )

def get_stale_symbols():
    """Continuous rotation (Dec 11, 2026): every symbol in ALL_SYMBOLS outside the cooldown, never-attempted first, then by
    oldest last attempt. No staleness window: a symbol is fetched again once the rotation comes back round to it.
    Attempts that hit the rate limit are not counted (nothing was fetched), so those symbols are retried next run.
    Name kept for callers/tests."""
    today = datetime.now().date()
    cool_for = COOLDOWN_DAYS or -(-len(ALL_SYMBOLS) // MAX_STOCKS)
    log = load_run_log()
    attempted = log[(log["IncomeStatus"] != "rate_limit") & (log["BalanceStatus"] != "rate_limit")]
    last_any = attempted.groupby("Symbol")["RunDate"].max()

    cool_cut = today - timedelta(days=cool_for)
    in_cooldown = sorted(x for x in last_any[last_any >= cool_cut].index if x in set(ALL_SYMBOLS))
    due = [x for x in ALL_SYMBOLS if x not in in_cooldown]
    due.sort(key=lambda x: (x in last_any, last_any.get(x, date.min)))   # stable: ties keep ALL_SYMBOLS (alphabetical) order
    return due, cool_for, in_cooldown

# --- MAIN --------------------------------------------------------------------

def fetch_symbol(symbol):
    """Fetch + save one symbol. Returns False when the API rate limit is hit."""
    income = fetch_statement("INCOME_STATEMENT", symbol, INCOME_FIELDS)
    if income is None:
        log_run(symbol, "rate_limit", "skipped")
        return False
    time.sleep(CALL_DELAY_SEC)
    balance = fetch_statement("BALANCE_SHEET", symbol, BALANCE_FIELDS)
    if balance is None:
        log_run(symbol, "ok" if len(income) else "empty", "rate_limit")
        return False

    income_status = "ok" if len(income) else "empty"
    balance_status = "ok" if len(balance) else "empty"
    if income.empty or balance.empty:
        print(f"  [ALERT] income {income_status}, balance {balance_status} -> balance_sheet.csv unchanged")
    else:
        new_df = build_fundamentals(income, balance)
        if new_df.empty:
            print("  [ALERT] no usable quarters in the pull -> balance_sheet.csv unchanged")
        else:
            save_fundamentals(new_df)
            print(f"  [OK] {len(new_df)} quarters merged -> balance_sheet.csv")
    log_run(symbol, income_status, balance_status)
    return True

def main():
    print("=" * 60)
    print(f"  Auto Fetch Fundamentals  |  {datetime.now():%Y-%m-%d %H:%M}")
    print("=" * 60)

    manual = MANUAL_SYMBOL.strip().upper()
    if manual:
        to_process = [manual]
        print(f"\n>> Manual run: {manual}")
        if manual not in ALL_SYMBOLS:
            print("   Not in the rotation - add it to sector_mapping.stock_symbols to keep it refreshed.")
    else:
        stale, cool_for, in_cooldown = get_stale_symbols()
        print(f"\n>> Cooldown {cool_for} days, skipped ({len(in_cooldown)}): {', '.join(in_cooldown) or 'none'}")
        print(f">> {len(stale)} in rotation (never-attempted first, then oldest last attempt): {', '.join(stale) or 'none'}")
        to_process = stale[:MAX_STOCKS]
        if len(stale) > MAX_STOCKS:
            print(f">> Deferring {len(stale) - MAX_STOCKS} symbols to future runs")

    for i, symbol in enumerate(to_process, 1):
        print(f"\n[{i}/{len(to_process)}] {symbol} " + "-" * 38)
        if not fetch_symbol(symbol):
            print("  RATE LIMIT reached - stopping run early.")
            break
        if i < len(to_process):
            time.sleep(CALL_DELAY_SEC)

    log = load_run_log()
    today_log = log[log["RunDate"] == datetime.now().date()]
    print(f"\n  fetch_run_log.csv - today's entries ({len(today_log)}):")
    print(today_log.to_string(index=False))
    print("=" * 60)

if __name__ == "__main__":
    main()

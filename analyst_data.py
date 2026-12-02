"""Save analyst data for the stock ratings (ratings.py; display only, never read by the strategy or trades).

Finnhub free tier (FINNHUB_API_KEY in .env), per stock in sector_mapping.tradable_symbols:
  /stock/recommendation  monthly analyst counts (strong buy .. strong sell), last ~4 months
  /stock/earnings        reported EPS vs the consensus estimate (surprise %), last ~4 quarters
Writes one SQLite table, analyst_snapshot (replaced whole on each run; the old copy stays if the fetch fails).
~1.1 s per call (free limit 60 / min): about 4-5 minutes for the list.  Run: python analyst_data.py"""
import os
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import db  # noqa: E402
import sector_mapping as sm  # noqa: E402

URL = "https://finnhub.io/api/v1/"
TABLE = "analyst_snapshot"
COLS = ["Symbol", "Kind", "Period", "As_Of", "strongBuy", "buy", "hold", "sell", "strongSell",
        "actual", "estimate", "surprisePercent"]
PAUSE = 1.1

def _get(endpoint, symbol, key, tries=3):
    last = "rate limit"
    for i in range(tries):
        try:
            r = requests.get(URL + endpoint, params={"symbol": symbol, "token": key}, timeout=15)
            if r.status_code == 429:
                time.sleep(5 * (i + 1))
                continue
            r.raise_for_status()
            return r.json() or []
        except (requests.RequestException, ValueError) as e:
            last = type(e).__name__
            time.sleep(2 * (i + 1))
    print(f"  {symbol} {endpoint}: skipped ({last})")
    return []

def fetch(symbols, key, pause=PAUSE):
    as_of = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d")
    rows = []
    for sym in symbols:
        for x in _get("stock/recommendation", sym, key):
            rows.append({"Symbol": sym, "Kind": "rec", "Period": x.get("period"), "As_Of": as_of,
                         **{k: x.get(k) for k in ("strongBuy", "buy", "hold", "sell", "strongSell")}})
        time.sleep(pause)
        for x in _get("stock/earnings", sym, key):
            rows.append({"Symbol": sym, "Kind": "eps", "Period": x.get("period"), "As_Of": as_of,
                         **{k: x.get(k) for k in ("actual", "estimate", "surprisePercent")}})
        time.sleep(pause)
    return pd.DataFrame(rows, columns=COLS)

def main():
    load_dotenv(os.path.join(ROOT, ".env"))
    key = os.getenv("FINNHUB_API_KEY")
    if not key:
        print("FINNHUB_API_KEY is not set in .env: nothing fetched (ratings run without the Analysts factor)")
        return 1
    syms = list(sm.tradable_symbols)
    df = fetch(syms, key)
    got = df["Symbol"].nunique() if len(df) else 0
    if got < len(syms) * 0.5:
        print(f"only {got}/{len(syms)} stocks returned data: kept the old {TABLE} table")
        return 1
    db.save_table(TABLE, df, index=False)
    print(f"{TABLE}: {len(df)} rows for {got}/{len(syms)} stocks (as of {df['As_Of'].iloc[0]})")
    return 0

if __name__ == "__main__":
    sys.exit(main())

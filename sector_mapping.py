"""The stock list and its sector / company-name maps. The ONE place to add or remove a stock is the table symbols.json
(one line per symbol: sector, company name, news aliases, which list it is on), edited with:

    python manage_symbols.py add SYM --sector "Health Care" --name "Thermo Fisher Scientific Inc." [--aliases a,b]
    python manage_symbols.py remove SYM | block SYM | unblock SYM | list

Everything below is derived from that table, so scoring, backtest, trading, dashboard, fundamentals and news all read the
same list. A stock with fewer than 200 trading days is listed but not scored or traded until it has them
(backtest_engine.MIN_BARS).
"""
import json
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(PROJECT_ROOT, "Reports")

# The symbol table (symbols.json): one entry per symbol with sector, name, tradable / fundamentals flags and news aliases.
# Order matters only inside each list (new stocks are appended after the last stock, QQQ stays last).
with open(os.path.join(PROJECT_ROOT, "symbols.json"), encoding="utf-8") as _f:
    _table = json.load(_f)
SYMBOLS = _table["symbols"]

# The stocks the strategy ranks and trades (QQQ is the benchmark; it is listed for the dashboard but never traded).
stock_symbols = [s for s, e in SYMBOLS.items() if e.get("tradable")]

# Your manual overrides for the live Friday trades and the 9 AM fill check (paper_trade.py), e.g. ['TSLA', 'NVDA'].
# do_not_buy: never bought or topped up (on Friday its slot goes to the next eligible stock, down to rank 20).
# do_not_sell: never sold or trimmed (at a rebalance too). The earnings-day stop skips it too.
# SHOP kept (Chirag); LYV blocked Oct 28, 2026 (Chirag): high valuation, fwd P/E ~91.
do_not_buy = ['PANW', 'SHOP', 'LYV', 'EL', 'ANF', 'CRL', 'APA', 'SWK', 'HAS', 'ULTA', 'NVDA']   # AMD, ARM, BE, TSLA, VRT removed by Chirag Nov 4, 2026; EL, ANF, CRL, APA, SWK, HAS, ULTA added Dec 9, 2026 (Chirag): repeated losses in trade audit; BIIB, REGN added Dec 9, 2026 and removed again Dec 11, 2026 (Chirag: healthcare AI research names are back in the list)
do_not_sell = []  # APA removed Nov 4, 2026 (Chirag); the list stays for later use
# Defensive sleeve of Oct 15, 2026 (LMT, NOC, ABBV, KO; PFE dropped Oct 19). Live RS short-term dropped it Oct 29, 2026
# (Chirag: top 10 only). Kept only for the other pinned forward-test 'Now' paper lines (forward_test NOW sleeve=True).
defensive = [s for s in ['LMT', 'NOC', 'ABBV', 'PFE', 'KO'] if s in stock_symbols]  # 4 names: PFE is not in the universe

# SPDR sector ETFs: each stock's relative strength is measured against its sector's ETF.
sector_etfs = {
    'XLC': 'Communication Services', 'XLY': 'Consumer Discretionary', 'XLP': 'Consumer Staples', 'XLE': 'Energy',
    'XLF': 'Financials', 'XLV': 'Health Care', 'XLI': 'Industrials', 'XLB': 'Materials',
    'XLRE': 'Real Estate', 'XLK': 'Technology', 'XLU': 'Utilities',
}

# Sector and company name of every symbol in the table (also the fundamentals-only and lookup-only ones).
symbol_sector = {s: e["sector"] for s, e in SYMBOLS.items()}

symbol_name = {s: e["name"] for s, e in SYMBOLS.items()}   # dashboard and news search

# News search names (sentiment_analysis.ipynb). A 2-item alias is a (word, word) pair: both must be in the article.
# alias_only (symbols.json): names of stocks that are not in the table (kept so old news still matches).
def _alias(a):
    return tuple(a) if isinstance(a, list) else a
ALIASES = {s: [_alias(a) for a in e["aliases"]] for s, e in SYMBOLS.items() if e.get("aliases")}
ALIASES.update({s: [_alias(a) for a in al] for s, al in _table.get("alias_only", {}).items()})
AMBIGUOUS_TICKERS = {s for s, e in SYMBOLS.items() if e.get("ambiguous")}   # tickers that are also common words

# First usable bar date per symbol (earlier vendor bars belong to a different business or a trading halt).
HISTORY_START = {'NBIS': '2024-10-21', 'CORZ': '2024-01-24'}   # CORZ: relisted after its bankruptcy (flat 0.0751 stub before)

# Benchmarks: never traded, used for the market regime and relative strength.
BENCHMARK_SYMBOLS = ['SPY', 'QQQ']

# Tradable stocks = stock_symbols minus the benchmarks.
tradable_symbols = [s for s in stock_symbols if s not in BENCHMARK_SYMBOLS]

# Fundamentals-only watchlist (company reports, never traded). company_report_autofetch.py fetches the
# tradable stocks plus these.
fundamentals_extra = [s for s, e in SYMBOLS.items() if e.get("fundamentals") and not e.get("tradable")]
fundamentals_symbols = sorted(set(tradable_symbols) | set(fundamentals_extra))

def sector_etf_for(symbol):
    """SPDR sector ETF ticker for a symbol (None when its sector has no ETF)."""
    by_name = {name: etf for etf, name in sector_etfs.items()}
    return by_name.get(symbol_sector.get(symbol))

if __name__ == "__main__":
    for s in stock_symbols:
        print(f"{s:6s} {symbol_sector.get(s, '?'):24s} {symbol_name.get(s, '')}")


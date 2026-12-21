# Agent guide — Stock Analysis

**One entry point for agents.** Read this file first. Do not look for `AGENT.md` or extra docs under `docs/` except the generated strategy catalog.

This repo runs a **real-money Alpaca LIVE** strategy, a Streamlit dashboard, and a large **paper-only** forward test. Times are US Central. Python is `/opt/anaconda3/bin/python` on Chirag’s Mac mini (`~/Stock Analysis`).

Forward-test history restarts at **`backtest_engine.FORWARD_START` = 2026-10-29**.

---

## Hard safety

- **Never place live orders** unless the user explicitly asks. Forbidden without that ask: `run_all.py --trade` / `--fill-check`, `paper_trade.py --submit`, `manual_trade.py` / `place_ah_buys.py` without `--dry-run`, starting `earnings_stop.py` to trade.
- Safe checks: `python run_all.py --dry-run`, `--list`, `python tests/run_tests.py` / `--fast`, `paper_trade.py --from-account` (dry), `place_ah_buys.py --dry-run`, `trade_audit.py` (GET).
- **Never print or commit secrets** (`.env`, Alpaca keys). Do not commit `Reports/` (runtime state; also SQLite `data/stock_analysis.db` via `db.py`).
- **Kill switch:** `Reports/TRADING_PAUSED` stops automatic live orders.
- Tests set `STOCK_ANALYSIS_LIVE_HOLDINGS=off`. Do not commit unless the user asks.

---

## Live right now

Source of truth: `backtest_engine.WINNER` + `sleeves.py`.

- **Name:** Short-term relative strength, skip stretched buys (`forward_test.LIVE` = `LIVE_COOL` = `sleeves.STRATEGY["rs_short"]`).
- **From Fri Dec 18, 2026:** equal weight 10/21/63-day RS, top 10, **no sector cap**, Friday rebalance only, no QQQ half-cash filter; do not newly buy a name >15% above its 10-day average (held kept, not topped up; replacements to rank 20).
- **Orders:** Friday ~2:30 PM CT (decision bar) **sells**, then every planned **buy** as a GTC + extended-hours limit `WINNER["buy_limit_discount"]` (1%) below the live price (`run_all._friday_limit_buys` → `place_ah_buys.place_limit_buys`); unfilled ones canceled next session **8:30 AM CT** (`cancel_ah_buys`); Monday **8:35 AM CT** full pipeline again, then **re-ranks on the live prices** (`sleeves.live_inputs`: today as a provisional bar + rebalance day) and **buys only** that top 10 with the cash left at bid/ask (`WINNER["buy_after"]`); every later retry of those buys re-checks the live top 10 first (`rerank` rows → `sleeves.live_book`); fill-check 9:00; `earnings_stop.py` 5% earnings-day stop when on.
- Paper `forward_test.STRATEGIES` are **never traded**. UI labels: `DISPLAY_NAMES`.

Stock list: only `symbols.json` / `sector_mapping.py` via `manage_symbols.py`.

---

## Architecture (layers)

1. Universe → `symbols.json` / `sector_mapping.py`  
2. Data → Alpaca bars (`backtest_engine` / `db.py`), Alpha Vantage, NewsAPI/Finnhub, earnings feeds  
3. Signals → `main_signal_analysis.ipynb` → Reports tables  
4. Live book → `sleeves.py` + `paper_trade.py`  
5. Paper forward → `forward_test.py` / `forward_combos.py` (append-only)  
6. Dashboard → `app.py` + `dashboard/`  
7. Ops → `run_all.py`, `pipeline_watchdog.py`, launchd, `trading_pause.py`

Decision days use the ~2:30 PM CT bar (`keep_decision_bars`); sells go out then, followed by the 1%-below GTC limit buys. Next session 8:30 AM CT cancels the unfilled limits; 8:35 AM CT re-runs main+validate, re-ranks on the live prices, and buys that top 10 with the remaining cash (no sells). Rule: **always re-rank right before any purchase** (Friday = the 2:30 bar; Monday and its retries = live prices).

---

## Where to edit (open these — skip notebooks unless needed)

| Goal | Open | Skip |
|------|------|------|
| Live rules | `backtest_engine.py` (`WINNER`), `sleeves.py` | all notebooks |
| Paper strategy name/rule | `forward_test.py` (+ tests); then `python forward_test.py --write-catalog` | all notebooks |
| Orders / fills | `paper_trade.py`, `manual_trade.py` | all notebooks |
| Weekend / AH discount buys | `place_ah_buys.py`, `cancel_ah_buys.py` | all notebooks |
| Dashboard / equity chart | `app.py`, `dashboard/` | all notebooks |
| Add/remove ticker | `manage_symbols.py` | all notebooks |
| Live scores / picks | `main_signal_analysis.ipynb` | other three unless data missing |
| Fundamentals fetch | `company_report_autofetch.py` | notebooks except processing |
| Fair value / Fundamental_Weight | `company_report_processing.ipynb` + `fair_value.py` (+ `dashboard/quarterly.py`) | sentiment, earnings, orders |
| News sentiment | `sentiment_analysis.ipynb` (+ `run_all.news_symbols`) | company_report_*, orders |
| Earnings calendar / stop | `earnings_date.ipynb` / `earnings_stop.py` | processing, sentiment for stop logic |

Shared helpers: `alpaca_common.py` (broker clients for target_sells / earnings_stop), `pipeline_util.py` (timeouts/retries), `fair_value.py` (quarterly fair value).

---

## Pipeline (`run_all.py`)

| Step | Target | When |
|------|--------|------|
| fundamentals | `company_report_autofetch.py` | `--support` |
| processing | `company_report_processing.ipynb` | `--support` |
| sentiment | `sentiment_analysis.ipynb` | `--support` |
| earnings | `earnings_date.ipynb` | `--support` |
| main | `main_signal_analysis.ipynb` | always |
| validate | report checks | always |

Flags: `--dry-run`, `--list`, `--quick`, `--support`, `--trade` (LIVE), `--fill-check`, `--scheduled`. Schedule: see `README.md` / `launchd/`.

```
autofetch → balance_sheet → company_report_processing → Fundamental_Weight
sentiment → weighted_sentiment ─┐
earnings → earnings_date ───────┼─► main_signal_analysis → signal_analysis / strategy_picks
                                ├─► paper_trade (LIVE)
                                ├─► forward_test (paper)
                                └─► app.py (dashboard)
```

### Notebooks — only four, all pipeline

| Notebook | Role |
|----------|------|
| `main_signal_analysis.ipynb` | Bars → scores → `signal_analysis.csv`, picks, decisions |
| `company_report_processing.ipynb` | Ratios, fair value export, `Fundamental_Weight` |
| `sentiment_analysis.ipynb` | News → `weighted_sentiment.csv` (live book ignores news; paper “Worst news” uses it) |
| `earnings_date.ipynb` | → `earnings_date.csv` (block + earnings stop) |

Hygiene: `nbstripout` on commit; do not delete `score(fn,…)` / nested retry call sites; trailing `.head(10)` / `picks` are intentional display. Prefer `pipeline_util` / `fair_value` over copying helpers into new cells.

---

## Forward-test naming

1. Stored `name` = history key in `Reports/forward_strategies*.csv`. No built-in renamer — coordinate with Chirag. **Rule change → new name.**  
2. `DISPLAY_NAMES` = UI only.  
3. Rule must state book size, calendar, score. Quant = top-N, not whole universe.  
4. `LIVE` tracks current `WINNER`. Historical paper lines use pinned stretch (`stretched_live10` / `stretched_live20`); only `LIVE_CFG_DEC18` uses `stretched_live`.  
5. `PIN` = n=10, no sector cap; `PLAIN`/`EQ` = max 4/sector (`sector_cap=0.4`).  
6. After registry edits: `python forward_test.py --write-catalog` → `docs/FORWARD_STRATEGIES.md`.

---

## Tests

```bash
python tests/run_tests.py          # full (~59 files)
python tests/run_tests.py --fast   # skips test_app.py, test_dashboard_http.py
```

Focused: `test_live_plan`, `test_live_book_rules`, `test_live_rs_short`, `test_forward_test`, `test_strategy_tab`, `test_manage_symbols` (`ps` may SKIP in sandboxes).

---

## Manual weekend / after-hours buys (repeatable)

When Chirag wants limit buys **below the last close** that can work after hours / over the weekend, then die before the Monday open bot:

1. **Only with an explicit ask** (live money). Prefer `--dry-run` first if the ask is ambiguous.
2. Place: `python place_ah_buys.py --from-picks --discount 1.5 --cancel YYYY-MM-DDTHH:MM`  
   (or pass tickers). Uses **GTC + `extended_hours=True`**, whole shares, ~9.9% equity each (`--slot`).  
   Limit = last Yahoo close × (1 − discount%). State → `Reports/manual_ah_buys.json`; log → `Reports/manual_orders.json`.
3. Auto-cancel: each row in `Reports/manual_ah_buys.json` carries its `cancel_at`; launchd `com.stockanalysis.cancel-ah-buys` (Mon–Fri **8:30 AM CT** + every 30 min) runs `cancel_ah_buys.py`, and the Monday 8:35 buy run calls `cancel_due` first. The live bot's Friday limit buys use the same file (`live-gtc-` ids).
4. These fills are **outside the sleeve ledger** — the next pipeline trade may sell them unless moved into the book.
5. Regular-hours DAY buys (`manual_trade.py`) expire at that session’s close; use `place_ah_buys` for the weekend pattern.

## Pitfalls

- **Held + stretched:** stay in book, not topped up; when oversize, keep held-stretched first, then trim everyone else by rank (`sleeves.finalize_book`) so a full stale book can still rotate.
- **Stretch leftover / unfilled slots stay cash** (slot = invested/`n`, not invested/`len(book)`); blocked new picks are **replaced** to rank ≤ 20.
- Do not recompute saved forward-test days. Do not change `WINNER` mid-week without asking.  
- `manage_symbols.running_jobs` needs `ps` (warns and skips in restricted sandboxes).
- Any open order on a symbol (even a 1-share test) makes the fill check skip that symbol — cancel test/probe orders right away.
- Alpaca: `extended_hours` needs a limit order; this repo’s weekend batch uses GTC+extended (probe-tested). DAY+extended dies at end of that calendar session.

---

## Cursor wiring (minimal)

| Path | Role |
|------|------|
| `AGENTS.md` | **This file** — only agent map you need |
| `.cursor/skills/stock-analysis/SKILL.md` | Thin skill → points here (incl. weekend AH buys) |
| `.cursor/rules/project-safety.mdc` | Always-on safety + notebook / forward-test pointers |
| `place_ah_buys.py` / `cancel_ah_buys.py` | Manual GTC+extended discount buys + scheduled cancel |
| `.cursor/rules/robinhood-holdings-table.mdc` | Robinhood holdings table format (unrelated to live bot) |
| `docs/FORWARD_STRATEGIES.md` | Generated catalog only (`forward_test.py --write-catalog`) |
| `README.md` | Human schedule / live blurb |

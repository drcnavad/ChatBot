---
name: stock-analysis
description: >-
  Stock Analysis live-trading repo (Alpaca LIVE, Streamlit, forward_test paper
  strategies, four pipeline notebooks). Use for any work in this project: bot,
  pipeline, dashboard, WINNER, sleeves, Reports, forward strategies, notebooks,
  or manual weekend/after-hours discount buys (place_ah_buys / cancel_ah_buys).
disable-model-invocation: false
---

# Stock Analysis

**Read [AGENTS.md](../../../AGENTS.md) first** — safety, where to edit, notebooks to skip, tests.

Do not open extra agent docs; they were consolidated into `AGENTS.md`. The only other generated reference is `docs/FORWARD_STRATEGIES.md` (`python forward_test.py --write-catalog`).

Defaults: live money is on → prefer `--dry-run` / tests; never `--trade` / `place_ah_buys` without `--dry-run` unless the user explicitly asks; do not commit unless asked.

Weekend / AH discount buys: follow **AGENTS.md → Manual weekend / after-hours buys** (`place_ah_buys.py`, `cancel_ah_buys.py`).

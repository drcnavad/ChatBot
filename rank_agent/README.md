# rank_agent: self-learning stock-ranking agent (phase 1, research only)

Read-only: never places orders, never imports order code, never edits project tables, symbols.json or strategy code.
Reads bars_daily, balance_sheet and earnings_date from data/stock_analysis.db; writes only rank_agent/data/ (git-ignored).

## Commands (Mac mini, ~/Stock Analysis, /opt/anaconda3/bin/python)
- python -m rank_agent run      daily: score journal outcomes, retrain if the model is 7+ days old, rank, journal (about 1 min; retrain adds ~5-10)
- python -m rank_agent train    champion/challenger retrain (+ walk-forward backtest when the feature set changes; --backtest forces it)
- python -m rank_agent report   re-run the walk-forward backtest and rewrite data/report.md
All refuse while run_all.py / pipeline_watchdog.py runs (--force overrides). Threads capped at 4 (RANK_AGENT_THREADS).

## How it works
- Features (features.py), point-in-time at each close: momentum 1d..1y, short/long relative strength (backtest_engine.relative_strength,
  the live score), RS rank, stretch, MA distances, RSI, volatility, ATR, 52-week high/low, volume surge, MACD, Bollinger,
  sector vs SPY, the 7 strategy entry signals (live top-10 pick, 20-day breakout, dip, golden cross, 10/30 cross, near high,
  BB bounce), market regime (QQQ vs 200-day, breadth), fundamentals (TTM margin/growth/earnings yield/ROE ranks, used only
  60 days after quarter end) and earnings timing (reports strictly before t).
- Labels (outcomes.py): enter next open, exit close after 5/10/15/20 sessions (config.HORIZONS; weekly / biweekly / 3 weeks / monthly), minus 0.1%/side; win, excess vs universe, MFE/MAE;
  entry styles (next open, pullback limit close - 0.5 robust ATR, breakout stop above the high) x exits (time, target / stop).
  Robust ATR = 20-day MEDIAN true range (one earnings gap does not inflate it). Target / stop distance = 1.5 / 1.0 robust
  ATR x sqrt(h), floored at 40% and CAPPED per hold period (config.TARGET_CAP +8.5 / +12.5 / +16 / +19%, STOP_CAP -7 / -10 /
  -12 / -14% for 5 / 10 / 15 / 20 days; caps = universe 90th pct of MFE / ~15th pct of MAE). outcomes.band_pcts is the single
  place the levels are computed (rank.py, the style simulation and forward.py all call it).
- Model (model.py): sklearn HistGradientBoosting per horizon (regressor = excess return, classifier = win probability);
  walk-forward expanding window, yearly retrain, purge gap h+1 sessions between the last training row and the first test day
  (model.train_cutoff; never less than the hold period, so no 15 / 20-day label overlaps the test block).
- Ranking (rank.py): the model's expected return is for "buy the next open, sell the close after h". The next open is unknown,
  so the last close stands in for it. Each stock's entry style comes from stock_stats (best fill-adjusted return per signal over
  the model-positive OOS days; an unfilled order counts as 0; the style must fill >= 30% of the time). Expected return FROM THAT
  ENTRY = model return + the stock's own historical edge of the style over buying the open on the same days (style_edge, shrunk
  by n / (n + 60)). expected_exit_price = entry_price x (1 + expected_return + 0.2%). fill_prob = historical fill rate of the
  order (1.0 for market). Best horizon = highest (fill_prob x return from entry) per day among horizons where the stock's own
  out-of-sample record was profitable (>= 60 samples). THE SORT KEY is rank_score = fill_prob x expected_return from the entry PER HOLD DAY (Dec 13, 2026; config.RANK_PER_DAY), and the most volatile
  20% of that day's stocks by 63-day volatility (config.VOL_EXCLUDE_FRAC / VOL_EXCLUDE_COL, column vol_excluded) are ranked below all others, so a limit order that often does not
  fill ranks below a market buy with the same return. risk_adj_score (rank_score per unit of volatility x sqrt(h)) is only an
  information column: the walk-forward test showed that sorting by it gave away most of the edge. expected_return_open keeps the raw model
  number (what the journal scores against actual next-open returns). Output data/rankings/<last bar date>.csv
  (columns incl. entry_price, expected_exit_price, expected_return, fill_prob, target, target_pct, stop, stop_pct).
- Learning loop: data/journal.csv (every prediction, all horizons) -> journal.score fills actual returns when the horizon ends
  -> data/track_record.json (hit rate, calibration, realized EV by horizon and rank bucket). train tests 4 feature sets on the
  last 126 sessions and promotes a challenger only if it beats the current set by 0.002; registry.json keeps every model;
  actions_log.jsonl records retrain / promoted / rejected / refreshed / features_changed / horizon_changes / scored / ranked.
- Hold-period switch (Dec 13, 2026, Chirag): 1/2/5/10 -> 5/10/15/20 days. Registry entries carry "horizons"; model.current_entry only
  returns a champion trained for the CURRENT config.HORIZONS, and train() first calls model.retire_incompatible: old entries are
  flagged "retired" (history kept), their model files and unscored journal rows deleted, the switch logged as "horizon_switch" in
  actions_log, and a fresh champion is trained (no comparison with the old one). Change HORIZONS again and the same happens.
- Production backtest (backtest.py -> report.md top section, data/production_backtest.json): the exact weekly rule (candidates = top 10
  by rank_score, 10-slot book, entry styles with fills, capped target / stop, 0.1%/side) over the walk-forward predictions with
  point-in-time stock stats (data/stock_stats_pit.csv: each test year uses only results settled before it), vs an equal-weight
  universe and QQQ, plus two ranking variants. report.md also keeps the per-horizon model-quality tables (IC, decile, calibration).
- Dashboard: "AI Predict" tab (dashboard/ai_predict.py).
- Tests: tests/test_rank_agent.py (no look-ahead, ranking shape, journal scoring).

## Schedule (installed Dec 13, 2026, approved by Chirag)
launchd user agent com.stockanalysis.rank-agent: template launchd/com.stockanalysis.rank-agent.plist, installed as
~/Library/LaunchAgents/com.stockanalysis.rank-agent.plist. Mon-Fri 4:45 PM CT, after the 3:05 PM after-close step and
outside the 4:05-4:30 PM window. Logs: Reports/logs/launchd_rank_agent.log / .err. If run_all.py / pipeline_watchdog.py is
running it waits and retries every 5 min for up to 90 min instead of skipping the day. Check: launchctl print gui/$(id -u)/com.stockanalysis.rank-agent
Manual:
Mon-Fri 4:45 PM CT, after the 3:05 PM after-close step and outside the 4:05-4:30 PM window:
  cd ~/Stock\ Analysis && /opt/anaconda3/bin/python -m rank_agent run


## Exclusions
Do-not-buy stocks (sector_mapping.do_not_buy, read live) and config.BAD_DATA_EXCLUDE are left out of the ranking and picks.
Bad-wick repair: data.clean_bad_wicks fixes isolated bad Low/High prints (e.g. VZ 2026-01-08 Low 9.93) in the agent's copy only.

## Forward-test paper line
forward_test.STRATEGIES has "AI Rank Agent" (rank_agent/forward.py): a 10-slot paper book. Weekly (Friday close) the top 10 by rank_score are
candidates; a stock already held is skipped, free slots (1/10 of the account) buy while cash lasts, in the stock's own entry style
(pullback limit fills only if the next day's Low reaches it, breakout stop only if the High does, else skipped), sold at the close of
the best hold period (5/10/15/20) or at the capped target / stop. Paper only; shows on the Strategy tab leaderboard like the other
paper strategies. Rebuilding its history after a rule change = replace only its rows (see SKILL.md).

## Experiments
python -m rank_agent.experiments: walk-forward comparison of model variants (results rank_agent/data/experiments.json, logged
as experiment_* in actions_log.jsonl).

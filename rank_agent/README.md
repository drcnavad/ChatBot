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
- Labels (outcomes.py): enter next open, exit close after 1/2/5/10 sessions, minus 0.1%/side; win, excess vs universe, MFE/MAE;
  entry styles (next open, pullback limit close - 0.5 robust ATR, breakout stop above the high) x exits (time, target / stop).
  Robust ATR = 20-day MEDIAN true range (one earnings gap does not inflate it). Target / stop distance = 1.5 / 1.0 robust
  ATR x sqrt(h), floored at 40% and CAPPED per hold period (config.TARGET_CAP +3 / +5 / +8.5 / +12.5%, STOP_CAP -3 / -4.5 /
  -7 / -10% for 1 / 2 / 5 / 10 days; caps = universe 90th pct of MFE / ~15th pct of MAE). outcomes.band_pcts is the single
  place the levels are computed (rank.py, the style simulation and forward.py all call it).
- Model (model.py): sklearn HistGradientBoosting per horizon (regressor = excess return, classifier = win probability);
  walk-forward expanding window, yearly retrain, h+1 session embargo.
- Ranking (rank.py): the model's expected return is for "buy the next open, sell the close after h". The next open is unknown,
  so the last close stands in for it. Each stock's entry style comes from stock_stats (best fill-adjusted return per signal over
  the model-positive OOS days; an unfilled order counts as 0; the style must fill >= 30% of the time). Expected return FROM THAT
  ENTRY = model return + the stock's own historical edge of the style over buying the open on the same days (style_edge, shrunk
  by n / (n + 60)). expected_exit_price = entry_price x (1 + expected_return + 0.2%). fill_prob = historical fill rate of the
  order (1.0 for market). Best horizon = highest (fill_prob x return from entry) per day among horizons where the stock's own
  out-of-sample record was profitable (>= 60 samples). Rank = fill_prob x expected_return / (volatility x sqrt(h)), so a limit
  order that often does not fill ranks below a market buy with the same return. expected_return_open keeps the raw model
  number (what the journal scores against actual next-open returns). Output data/rankings/<last bar date>.csv
  (columns incl. entry_price, expected_exit_price, expected_return, fill_prob, target, target_pct, stop, stop_pct).
- Learning loop: data/journal.csv (every prediction, all horizons) -> journal.score fills actual returns when the horizon ends
  -> data/track_record.json (hit rate, calibration, realized EV by horizon and rank bucket). train tests 4 feature sets on the
  last 126 sessions and promotes a challenger only if it beats the current set by 0.002; registry.json keeps every model;
  actions_log.jsonl records retrain / promoted / rejected / refreshed / features_changed / horizon_changes / scored / ranked.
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
forward_test.STRATEGIES has "AI Rank Agent" (rank_agent/forward.py): weekly top 10, buy next session open, sell at the best
hold period or target/stop. Paper only; shows on the Strategy tab leaderboard like the other paper strategies.

## Experiments
python -m rank_agent.experiments: walk-forward comparison of model variants (results rank_agent/data/experiments.json, logged
as experiment_* in actions_log.jsonl).

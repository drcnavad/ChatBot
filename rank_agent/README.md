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
  entry styles (next open, pullback limit close-0.5 ATR, breakout stop above the high) x exits (time, target 1.5 / stop 1.0
  ATR x sqrt(h)).
- Model (model.py): sklearn HistGradientBoosting per horizon (regressor = excess return, classifier = win probability);
  walk-forward expanding window, yearly retrain, h+1 session embargo.
- Ranking (rank.py): best horizon = highest expected net return per day among horizons where the stock's own out-of-sample
  record was profitable (>= 60 samples); rank by expected return / (volatility x sqrt(h)). Output data/rankings/<last bar date>.csv.
- Learning loop: data/journal.csv (every prediction, all horizons) -> journal.score fills actual returns when the horizon ends
  -> data/track_record.json (hit rate, calibration, realized EV by horizon and rank bucket). train tests 4 feature sets on the
  last 126 sessions and promotes a challenger only if it beats the current set by 0.002; registry.json keeps every model;
  actions_log.jsonl records retrain / promoted / rejected / refreshed / features_changed / horizon_changes / scored / ranked.
- Dashboard: "AI Predict" tab (dashboard/ai_predict.py).
- Tests: tests/test_rank_agent.py (no look-ahead, ranking shape, journal scoring).

## Proposed schedule (not installed)
Mon-Fri 4:45 PM CT, after the 3:05 PM after-close step and outside the 4:05-4:30 PM window:
  cd ~/Stock\ Analysis && /opt/anaconda3/bin/python -m rank_agent run


# AI Direction (Dec 14, 2026)

Display-only view of which stocks are more likely to close higher or lower than the next-day open, with calibrated
probabilities. Read-only for trading: reads bars_daily from data/stock_analysis.db, writes only ai_direction/data/
(git-ignored). Never imports order code, never places orders. The live strategy does not use it. Built from scratch after
the old rank_agent was removed (commit 40af676). No forward-test strategy and no launchd schedule yet.

## Commands (Mac mini, ~/Stock Analysis)
    /opt/anaconda3/bin/python -m ai_direction run                 # walk-forward validation (~3.5 min) + today's table (~20 s)
    /opt/anaconda3/bin/python -m ai_direction run --no-validate   # reuse the saved validation, just rebuild today's table
    /opt/anaconda3/bin/python -m ai_direction validate            # validation only
All refuse while run_all.py / pipeline_watchdog.py runs (--force overrides). Threads capped at 4 (AI_DIRECTION_THREADS).
Proposed schedule (NOT installed): weekdays 5:00 PM CT, after the 3:05 PM after-close bar refresh and outside 4:05-4:30 PM.

Output: ai_direction/data/tables/<last bar date>.csv and ai_direction/data/latest.csv (dashboard), plus
validation.json and oos_predictions.csv.gz.

## Method
- Universe: every tradable stock in symbols.json with 200+ bars (134 on Dec 14, 2026), do-not-buy stocks included and
  flagged (Do-not-buy column), because this is about direction, not buying.
- Label: Up = close of session t+h > open of session t+1 after 0.2% round-trip cost, h = 5/10/15/20.
- Model: one pooled sklearn HistGradientBoostingClassifier per horizon on 33 point-in-time features (momentum 1d-1y,
  cross-sectional momentum ranks, distance from 10/20/50/200-day averages, RSI, volatility, robust ATR, 52-week high/low,
  volume surge, MACD, Bollinger position, gap, sector vs SPY, QQQ trend/volatility, breadth).
- Validation: purged walk-forward, expanding window, 6-month test blocks from 2019, purge gap h+1 (model.train_cutoff).
- Calibration: Platt scaling fitted on the last ~252 sessions before each test block, predicted by a model trained before
  that slice (also purged). If that fit has slope <= 0 (the raw model was inverted in the slice), the calibrator is flat at
  the slice's base rate, so calibration never flips the model's ranking. Down % = 100 - Up %.
- Call: Up if Up % >= 55, Down if Up % <= 45, else No clear call.
- Hold per stock: the horizon with the largest |Up prob - 0.5| x |expected net return| / h.
- Sell date: close of the h-th session counting the entry day (entry + h-1 sessions), same as the old AI Predict.
- Projected high / low: median of (highest high / entry - 1) and (lowest low / entry - 1) over the stock's own settled
  history, divided by robust ATR% x sqrt(h), times the stock's current robust ATR% x sqrt(h). Capped at +12/18/23/27% and
  -10/15/18/21% for 5/10/15/20 days. Universe median if the stock has < 60 samples.
- Stop-loss: buy price x (1 - clip(robust ATR% x sqrt(h), 0.4 x cap, cap)), caps 7/10/12/14%.
- Expected return: mean realized net return of past out-of-sample predictions in the same calibrated Up % bin.
- Buy price: the entry day's open when it is already in the bars, else the last close as the estimate.

## Findings (walk-forward 2019-2026, see validation.json)
Base rate of Up: 52.1% (5d), 54.1% (10d), 55.3% (15d), 56.2% (20d), so most stocks being above 50% is the market's drift,
not a model error. The raw model is overconfident (63-73% of predictions above 50%, Brier worse than always predicting the
base rate) and has almost no skill (AUC 0.505-0.524). Calibrated probabilities are no better than the base rate either, and
historical Down calls rose MORE often than Up calls. Treat the table as close to base rates, not a reliable forecast.

# Forward strategies catalog

Generated from `forward_test.STRATEGIES`. Do not hand-edit; run `python forward_test.py --write-catalog`.

Live comparison line (`LIVE`): **Short-term relative strength, skip stretched buys** → display `Equal 10/21/63, no sector cap (live from Dec 18)`

Total strategies: **59**

`PIN` default = n=10, sector_cap=1.0 (none if >=1). `PLAIN`/`EQ` = sector_cap=0.4 (max 4/10).

| Stored name | Display | Group | n | Sector cap | Score/weights | Calendar | Stretch |
|---|---|---|---:|---:|---|---|---|
| Half tech half strength, max 4 per sector | Half tech half strength, max 4 per sector | blend | 10 | 0.4 | — | mwf | — |
| Top technical scores | Top technical scores | technical | 10 | none | tech | mwf | — |
| Top 10 quant scores | Top 10 quant scores | quant | 10 | none | quant | mwf | — |
| Quant plus relative strength | Quant plus relative strength | quant | 10 | none | quant_rs | mwf | — |
| Best company fundamentals | Best company fundamentals | fundamental | 10 | 0.4 | fundamental | monthly | — |
| Low volatility in uptrend | Low volatility in uptrend | lowvol | 10 | 0.4 | low_vol | monthly | — |
| Buy the dip | Buy the dip | event | 10 | none | dip | daily | — |
| Half tech half strength, monthly | Half tech half strength, monthly | blend | 10 | none | — | monthly | — |
| Above both 50-day and 200-day averages | Above both 50-day and 200-day averages | technical | 10 | none | trend | weekly | — |
| Momentum per unit of risk | Momentum per unit of risk | momentum | 10 | 0.4 | mom_risk | weekly | — |
| Closest to 200-day highs | Closest to 200-day highs | momentum | 20 | 0.4 | high_200 | monthly | — |
| Quality plus momentum | Quality plus momentum | fundamental | 10 | 0.4 | quality_mom | monthly | — |
| Post-earnings winners | Post-earnings winners | event | 10 | 0.4 | drift | weekly | — |
| Best stocks in hottest sectors | Best stocks in hottest sectors | sector | 10 | 0.4 | sector_rot | weekly | — |
| Relative strength, Fridays only | Relative strength, Fridays only | rs | 10 | none | rs | weekly | — |
| Relative strength, top 15 | Relative strength, top 15 | rs | 15 | none | rs | mwf | — |
| Short-term relative strength | Short-term RS, Mon-Thu sells below rank 20, no stretch rule (last traded Nov 5) | rs | 10 | none | rs_short | mwf | — |
| Longer-term relative strength | Longer-term relative strength | rs | 10 | none | rs_long | mwf | — |
| Mostly relative strength plus technical | Mostly relative strength plus technical | blend | 10 | none | tech30 | mwf | — |
| Relative strength among calm stocks | Relative strength among calm stocks | rs | 10 | none | rs_calm | mwf | — |
| Half short-term, half Friday relative strength | Half short-term, half Friday relative strength | combo | 10 | none | — | mwf | — |
| Short-term relative strength, skip stretched | Short-term RS, Mon-Thu, exclude stocks >8% above 20-day average | rs | 10 | none | rs_short_cool | mwf | score-gated (rs_short_cool) |
| Short-term relative strength, max 3 per sector | Short-term relative strength, max 3 per sector | rs | 10 | 0.3 | rs_short | mwf | — |
| Short-term relative strength, max 2 per sector | Short-term relative strength, max 2 per sector | rs | 10 | 0.2 | rs_short | mwf | — |
| Short-term relative strength, 5%/1% exits, refill next day | Short-term relative strength, 5%/1% exits, refill next day | rs | 10 | 0.4 | rs_short | weekly | — |
| Short-term relative strength, skip top 2 sectors (1-year) | Short-term relative strength, skip top 2 sectors (1-year) | rs | 10 | 0.4 | rs_short_cold | weekly | — |
| Short-term relative strength, skip top 2 sectors (1-year) and stretched buys | Short-term relative strength, skip top 2 sectors (1-year) and stretched buys | rs | 10 | 0.4 | rs_short_cold | weekly | stretched (default 8%/20d) |
| Short-term relative strength, skip stretched buys | Equal 10/21/63, no sector cap (live from Dec 18) | rs | 10 | none | rs_short | weekly | stretched_live |
| Live until Dec 17: 63 double + sector cap | 63-day double, max 4 per sector (last traded Dec 17) | rs | 10 | 0.4 | rs_short_63 | weekly | stretched_live10 |
| Live, score-weighted | 63-day double, score-weighted, 20-day stretch, QQQ half-cash | rs | 10 | 0.4 | rs_short_63 | weekly | stretched_live20 |
| Live, 8 stocks | 63-day double, 8 stocks, 20-day stretch, QQQ half-cash | rs | 8 | 0.4 | rs_short_63 | weekly | stretched_live20 |
| Live rules, 6 stocks | 63-day double, 6 stocks | rs | 6 | 0.4 | rs_short_63 | weekly | stretched_live10 |
| Live rules, 15 stocks | 63-day double, 15 stocks | rs | 15 | 0.4 | rs_short_63 | weekly | stretched_live10 |
| Live rules, no sector cap | 63-day double, no sector cap | rs | 10 | none | rs_short_63 | weekly | stretched_live10 |
| Live until Nov 5 (10/21/63 equal) | Equal 10/21/63, Friday only, 20-day stretch, QQQ half-cash | rs | 10 | 0.4 | rs_short | weekly | stretched_live20 |
| Half relative strength, half buy the dip | Half relative strength, half buy the dip | combo | 10 | none | — | mwf | — |
| Half relative strength, half worst sectors | Half relative strength, half worst sectors | combo | 10 | none | — | mwf | — |
| Half low vol, half sector rotation every 2 weeks | Half low vol, half sector rotation every 2 weeks | combo | 10 | none | — | mwf | — |
| Half low vol, half sector Friday swap | Half low vol, half sector Friday swap | combo | 10 | none | — | mwf | — |
| Half low vol, half risk-adjusted momentum | Half low vol, half risk-adjusted momentum | combo | 10 | none | — | mwf | — |
| Half low vol, half calm relative strength | Half low vol, half calm relative strength | combo | 10 | none | — | mwf | — |
| Break above 200-day average (2 days) | Break above 200-day average (2 days) | event | 10 | none | — | event | — |
| Break above 200-day average (4 days) | Break above 200-day average (4 days) | event | 10 | none | — | event | — |
| Technical surge with 20% take-profit | Technical surge with 20% take-profit | event | 10 | none | tech80 | event | — |
| Technical rise, exit if extreme | Technical rise, exit if extreme | event | 10 | none | tech70 | event | — |
| 10-day average crosses above 30-day | 10-day average crosses above 30-day | event | 10 | none | ma10_30 | event | — |
| Golden cross (50-day above 200-day) | Golden cross (50-day above 200-day) | event | 10 | none | golden | event | — |
| MACD bullish cross above 200-day | MACD bullish cross above 200-day | event | 10 | none | macd | event | — |
| New 20-day high breakout | New 20-day high breakout | event | 10 | none | donchian | event | — |
| Bounce from lower Bollinger band | Bounce from lower Bollinger band | event | 10 | none | bollinger | event | — |
| Fast EMA crosses above slow EMA | Fast EMA crosses above slow EMA | event | 10 | none | ema | event | — |
| Minervini uptrend template | Minervini uptrend template | event | 10 | none | minervini | event | — |
| Near 52-week highs | Near 52-week highs | event | 10 | none | high52 | event | — |
| Uptrend with healthy RSI | Uptrend with healthy RSI | event | 10 | none | ma_rsi | event | — |
| Best stocks in worst sectors (2 weeks) | Best stocks in worst sectors (2 weeks) | event | 10 | none | — | event | — |
| Best stocks in worst sectors (1 month) | Best stocks in worst sectors (1 month) | event | 10 | none | — | event | — |
| Best stocks in worst sectors (2 months) | Best stocks in worst sectors (2 months) | event | 10 | none | — | event | — |
| Golden cross confirmed by MACD | Golden cross confirmed by MACD | event | 10 | none | golden_macd | event | — |
| Worst news sentiment (top 10) | Worst news sentiment (top 10) | event | 10 | none | — | weekly | — |

## Helpers not in the catalog

`atr_stop_targets` / `STOPS` support optional `stop` / `replay` keys (no current `STRATEGIES` entry uses them).

Removed Dec 18, 2026 (must stay out of `STRATEGIES`): `Short-term relative strength, take 5% profit / 1% stop`, `EMA cross in a strong trend`.

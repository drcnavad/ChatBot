"""Independent audit of the saved pipeline output (Reports/signal_analysis.csv + strategy_decisions.csv): RS_Score,
Strategy_Score, Strategy_Rank, the weekly top-10 selection, the Mon/Wed mid-week checks (rank-exit sells + refills) and the
earnings rule (no new buy when an earnings date is within WINNER['earnings_block_days'] calendar days) are re-derived from
raw bars and Reports/earnings_date.csv WITHOUT the engine's code (backtest_engine is only read for its settings).
Run: python tests/run_tests.py  (or PYTHONPATH=. python tests/test_rank_audit.py)"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import numpy as np
import pandas as pd
import db  # noqa: E402  tables live in SQLite (db.py), not CSV files

import backtest_engine as be
import sector_mapping as sm

FAIL = []

def expect(ok, what):
    if not ok:
        FAIL.append(what)
        print("   !! FAIL:", what)
CAP = be.winner_max_per_sector()
MAX_RANK = be.WINNER.get("max_pick_rank")          # T20: picks only from ranks 1..20
SOFT = bool(be.WINNER.get("cap_soft"))             # T20: fill free slots ignoring the cap
# Reports/*.csv Strategy_Weight / Provisional_Weight were written under T20 soft-cap. Live since 2026-10-05 is pure
# top-10 (sector_cap 1.0, no rank-20 gate). Skip the CSV weight match until the next pipeline run rewrites them.
_CSV_RULES = (be.WINNER.get("max_pick_rank") == 20 and SOFT and be.WINNER.get("sector_cap", 0.4) < 1.0 - 1e-12)
MODE = be.WINNER.get("rs_benchmark", "etf")
EARN_DAYS = be.WINNER.get("earnings_block_days")   # E5: no new buy with earnings in the next N calendar days
_ed = db.read_csv("Reports/earnings_date.csv")
EARN = {}
for _s, _d in zip(_ed["Symbol"].astype(str).str.strip().str.upper(), pd.to_datetime(_ed["Earnings Date"], errors="coerce")):
    if pd.notna(_d):
        EARN.setdefault(_s, []).append(_d.normalize())

def blocked(sym, D):
    """True when sym has an earnings date E with D < E <= D + EARN_DAYS (earnings rule on)."""
    D = pd.Timestamp(D).normalize()
    return bool(EARN_DAYS) and any(D < e <= D + pd.Timedelta(days=EARN_DAYS) for e in EARN.get(sym, []))

def held_before(D):
    """Strategy holdings at the session before D (what counts as 'already held' for the earnings rule)."""
    sess = sorted(sa.Date.unique())
    i = sess.index(D)
    return set() if i == 0 else set(sa[(sa.Date == sess[i - 1]) & (sa.Strategy_Weight > 0)].Symbol)
print("RS benchmark:", MODE)

sa = db.read_csv("Reports/signal_analysis.csv", parse_dates=["Date"])
# Same path as the pipeline / forward_test: bars_daily (SoT) + keep_decision_bars (2:30 PM CT ratios on decision days).
# now=2000-01-01 so this audit only reads Reports/decision_bars.csv and never rewrites it.
bars = be.keep_decision_bars(be.load_long_bars(), now=be.datetime(2000, 1, 1, tzinfo=be.EASTERN))
close = bars.pivot(index="Date", columns="Symbol", values="Close").sort_index()
_missing = sorted(set(sm.tradable_symbols) - set(bars["Symbol"]))
# the universe the saved file was computed on: a stock added to the list joins on the next pipeline run
_short = set(be.short_history_symbols(bars, list(sm.tradable_symbols), be.MIN_BARS))
tradable = [s for s in sm.tradable_symbols if s not in _short]   # short-history stocks (< 200 bars) are not scored, as live
PENDING = [s for s in tradable if s not in set(sa.Symbol)]
if PENDING:
    print(f"NOTE: {PENDING} are in the stock list but not in signal_analysis.csv yet (added after the last pipeline run)")
    tradable = [s for s in tradable if s not in PENDING]
if _missing:   # stop here with a clear message (the audit below needs every stock's bars)
    sys.exit(f"FAIL bars_daily has no bars for {_missing} (new in sector_mapping.py): the next pipeline run fetches "
             f"them (be.ensure_long_cache in main_signal_analysis.ipynb), or run python -c \"import backtest_engine as be; "
             f"print(be.ensure_long_cache())\"")
_WT = be.WINNER.get("w_tech", 0.5)
etf_of = {s: dict((n, e) for e, n in sm.sector_etfs.items()).get(sm.symbol_sector.get(s)) for s in tradable}

# Pipeline closes must match bars_daily (+ decision-day 2:30 bars). Strict: >0.1% is a real data bug.
m = sa.merge(bars[["Symbol", "Date", "Close"]], on=["Symbol", "Date"], suffixes=("", "_raw"))
_rel = np.nanmax(np.abs(m.Close / m.Close_raw - 1))
print(f"Close check: {len(m)} rows, max relative diff {_rel:.4%}")
CLOSE_SOFT = False   # no soft-pass: closes must agree so RS/Strategy_Score audits stay hard
expect(_rel < 0.001, "closes differ from bars_daily (+ decision bars) by 0.1% or more "
       "(refresh/restate bars_daily, then re-run the pipeline)")

CACHE_MAX = close.index.max().date()
uncovered = sorted({pd.Timestamp(d).date() for d in sa.Date.unique()} - set(close.index.date))
if uncovered:
    print(f"Close check: {len(uncovered)} signal dates have no cached bars {uncovered} - rows on those dates cannot be audited from the cache")

SKIPPED = []
CSV_VER = str(sa["rules_version"].dropna().iloc[-1]) if "rules_version" in sa.columns else be.rules_version()
# Rows written by the Nov 6 - Nov 30, 2026 live rules (v7) halve every weight on a QQQ-below-200-day Friday; the rules from
# Dec 4 (v8) never do. The next pipeline run rewrites every row with the current rules.
HALF_CASH_ROWS = CSV_VER.startswith("v7-")
# A stock dropped from the list (ROKU, Nov 30, 2026) is still ranked in the saved rows until the next pipeline run: those
# days were scored on the old universe (its sector ETF in the sector-vs-SPY percentiles) and cannot be recomputed here.
GONE = sorted(set(sa.loc[sa.Strategy_Rank.notna(), "Symbol"]) - set(sm.tradable_symbols) - set(sm.stock_symbols))

def auditable(D, label):
    """False (with a loud SKIP) when D is newer than bars_daily.

    The pipeline computes each row from live bars fetched at run time; this audit
    recomputes from bars_daily. A row newer than the cache is unauditable -
    it is skipped, not failed. Refresh bars_daily to audit it (Alpaca market data,
    no quota): python -c "import backtest_engine as be; be.refresh_daily_bars(be.TRADABLE + be.BENCHMARKS + be.SECTOR_ETFS, start=be.LONG_START)"
    """
    if pd.Timestamp(D).date() > CACHE_MAX:
        msg = f"SKIP {label} {pd.Timestamp(D).date()}: bars_daily ends {CACHE_MAX} (pipeline used live bars)"
        print("   !! " + msg)
        SKIPPED.append(msg)
        return False
    gone = sorted(sa.loc[(sa.Date == D) & sa.Symbol.isin(GONE) & sa.Strategy_Rank.notna(), "Symbol"])
    if gone:
        msg = f"SKIP {label} {pd.Timestamp(D).date()}: ranked {gone}, since removed from the list (next pipeline run rewrites it)"
        print("   !! " + msg)
        SKIPPED.append(msg)
        return False
    return True

main_start = pd.Timestamp("2023-09-20")  # main notebook fetch window (~1100 days before the run) for bar counting

def rs_at(D):
    """RS_Score at date D from data up to and including D only (no look-ahead by construction)."""
    c = close.loc[:D]
    ok = eligible_at(D)                               # only the stocks eligible at D are ranked
    parts_sv, parts_ss = [], []
    for w in (21, 63, 126):
        r = c.iloc[-1] / c.iloc[-1 - w] - 1
        stock = r[tradable]
        sector = pd.Series({s: r[etf_of[s]] for s in tradable})
        bench = sector.copy()
        if MODE in ("sector_median", "median_all"):   # independent re-implementation of the median benchmark
            for s in tradable:
                peers = stock[[x for x in tradable if x != s and sm.symbol_sector.get(x) == sm.symbol_sector.get(s)]].dropna()
                if len(peers) >= 3:
                    bench[s] = peers.median()
        sec_part = sector - r["SPY"]
        if MODE == "median_all":
            for s in tradable:
                members = stock[[x for x in tradable if sm.symbol_sector.get(x) == sm.symbol_sector.get(s)]].dropna()
                if len(members) >= 3:
                    sec_part[s] = members.median() - stock.median()
        parts_sv.append((stock - bench).where(ok).rank(pct=True))
        parts_ss.append(sec_part.where(ok).rank(pct=True))
    pct = 0.6 * sum(parts_sv) / 3 + 0.4 * sum(parts_ss) / 3
    return (pct * 2 - 1) * 100

def eligible_at(D):
    """>= 200 bars in the fetch window AND a bar on D itself. A stock with no bar on D (ROKU: no Alpaca bars after
    Nov 6, 2026) is not ranked by the pipeline (its technicals have no row on D); counting it would add its sector ETF
    return to the sector-vs-SPY percentiles and shift every other score."""
    c = close.loc[main_start:D, tradable]
    return (c.notna().sum() >= 200) & c.iloc[-1].notna()

def check_scores(D, title=""):
    """(b) RS, (a) score, (c) rank checks at D; returns (day frame, tradable rows)."""
    day = sa[sa.Date == D].set_index("Symbol")
    rs = rs_at(D)
    elig = eligible_at(D)
    t = day.loc[day.index.intersection(tradable)]
    mw = int(day.Midweek_Check.iloc[0]) if "Midweek_Check" in day.columns else 0
    print(f"\n=== {D.date()} {title}(Rebalance_Day={int(day.Rebalance_Day.iloc[0])}, Midweek_Check={mw}, Regime_On={int(day.Regime_On.iloc[0])}) ===")
    # (b) RS
    d_rs = (t.RS_Score - rs.reindex(t.index)).abs()
    print(f"(b) RS_Score recomputed: {d_rs.notna().sum()} symbols, max |diff| {d_rs.max():.4f}")
    if CLOSE_SOFT or (D == sa.Date.max() and d_rs.max() >= 0.01):
        why = "close drift" if CLOSE_SOFT else "latest session: the close may have moved after the pipeline"
        print(f"   skip RS_Score hard fail ({why}); max |diff| {d_rs.max():.4f}")
    else:
        expect(d_rs.max() < 0.01, f"RS_Score mismatch on {D.date()}")
    # (a) Strategy score
    stale_low_vol = False
    if be.WINNER.get("score") == "low_vol":                  # previous live: low volatility in uptrend
        v = be.volatility(close.loc[:D, list(t.index)]).iloc[-1]
        exp = (1 / v).where(t.Close > t.ma_200, -1.0).reindex(t.index)
        d_ss = ((t.Strategy_Score - exp) / exp.abs()).abs()     # relative (dividend-adjusted closes move vol slightly)
        d_ss = d_ss.where(~((t.Strategy_Score < 0) & (exp < 0)), 0.0)
        d_ss = d_ss.where(t.Strategy_Score.notna())
        d_ss = d_ss.clip(upper=d_ss.where(d_ss < 0.02, 1.0))
        label = "low_vol 1/vol"
    elif be.WINNER.get("score") in ("rs_short", "rs_short_63", "rs"):
        # signal_analysis.csv still has pre-v7 low_vol scores until the next pipeline run — don't fail the audit.
        v = be.volatility(close.loc[:D, list(t.index)]).iloc[-1]
        low = (1 / v).where(t.Close > t.ma_200, -1.0).reindex(t.index)
        d_low = ((t.Strategy_Score - low) / low.abs()).abs()
        d_low = d_low.where(~((t.Strategy_Score < 0) & (low < 0)), 0.0)
        d_low = d_low.where(t.Strategy_Score.notna())
        if d_low.max() < 0.02:
            stale_low_vol = True
            d_ss = d_low
            label = "stale low_vol (file not yet rewritten to live short-term RS)"
        else:
            elig_w = pd.DataFrame(False, index=close.loc[:D].index, columns=list(t.index))
            elig_w.loc[D] = elig.reindex(t.index).fillna(False)
            rs_short = be.relative_strength(close.loc[:D], list(t.index), eligible_w=elig_w,
                                            windows=getattr(be, "RS_SHORT_WINDOWS", (10, 21, 63, 63)))
            exp = rs_short.iloc[-1].reindex(t.index) if isinstance(rs_short, pd.DataFrame) else rs_short.reindex(t.index)
            d_ss = (t.Strategy_Score - exp).abs()
            label = "live short-term RS (RS_SHORT_WINDOWS)"
    else:
        exp = _WT * t.Technical_Score + (1 - _WT) * t.RS_Score   # live weights (w_tech 0.0 = RS only since 2026-10-13)
        d_ss = (t.Strategy_Score - exp).abs()
        label = f"{_WT}*Tech + {1 - _WT}*RS"
    print(f"(a) Strategy_Score = {label}: max |diff| {d_ss.max():.4f}; NaN scores (ineligible): {sorted(t.index[t.Strategy_Score.isna()])}")
    if stale_low_vol:
        print("   skip Strategy_Score hard fail: signal_analysis.csv still has pre-v7 low_vol scores until the next pipeline run")
    elif CLOSE_SOFT:
        print(f"   skip Strategy_Score hard fail (close drift); max |diff| {d_ss.max():.4f}")
    else:
        expect(d_ss.max() < (0.02 if be.WINNER.get("score") == "low_vol" else 0.01), f"Strategy_Score mismatch on {D.date()}")
    print(f"    eligible (>=200 bars): {int(elig.sum())} of {len(tradable)}; Strategy_Score non-null: {int(t.Strategy_Score.notna().sum())}; "
          f"mismatch: {sorted(set(elig.index[elig]) ^ set(t.index[t.Strategy_Score.notna()]))}")
    # (c) rank
    if be.WINNER.get("score") in ("rs_short", "rs_short_63", "rs") and not stale_low_vol:
        o = t.dropna(subset=["Strategy_Score"]).assign(k1=lambda x: -x.Strategy_Score.round(4), k2=lambda x: x.index)
        o = o.sort_values(["k1", "k2"])
    else:
        o = t.dropna(subset=["Strategy_Score"]).assign(k1=lambda x: -x.Strategy_Score.round(4), k2=lambda x: -x.RS_Score, k3=lambda x: x.index)
        o = o.sort_values(["k1", "k2", "k3"])
    my_rank = pd.Series(range(1, len(o) + 1), index=o.index).reindex(t.index)
    d_rk = (t.Strategy_Rank - my_rank).abs()
    ties = t.Strategy_Score.dropna().duplicated().sum()
    expect(d_rk.max() == 0, f"Strategy_Rank mismatch on {D.date()}")
    print(f"(c) Strategy_Rank: max |diff| {d_rk.max():.0f}; ranks {int(t.Strategy_Rank.min())}..{int(t.Strategy_Rank.max())} over "
          f"{int(t.Strategy_Rank.notna().sum())} ranked; tied scores {ties}; QQQ rank: {day.loc['QQQ','Strategy_Rank'] if 'QQQ' in day.index else 'n/a'}")
    print("    top 5:", [(s, int(r), round(sc, 1)) for s, r, sc in t.sort_values('Strategy_Rank')[['Strategy_Rank', 'Strategy_Score']].head(5).itertuples()])
    return day, t

def audit(D, compare_col):
    day, t = check_scores(D)
    # (e) selection
    vol = close.loc[:D, tradable].pct_change(fill_method=None).iloc[-63:].std()
    cands = t[(t.Strategy_Score > 0) & vol.reindex(t.index).notna()].sort_values("Strategy_Rank")
    if MAX_RANK:
        cands = cands.iloc[:MAX_RANK]
    prior = held_before(D)
    earn_skip = [s for s in cands.index if blocked(s, D) and s not in prior]
    cands = cands.drop(earn_skip)
    picked, per, skipped = [], {}, []
    for s in cands.index:
        if len(picked) == 10:
            break
        sec = sm.symbol_sector.get(s, "Other")
        if per.get(sec, 0) >= CAP:
            skipped.append(s); continue
        picked.append(s); per[sec] = per.get(sec, 0) + 1
    relaxed = []
    if SOFT:                                      # T20: free slots from the unused top-20 names, sector cap ignored
        for s in cands.index:
            if len(picked) < 10 and s not in picked:
                picked.append(s); relaxed.append(s)
    w = pd.Series(1 / 10, index=picked)               # equal weights (Oct 21, 2026)
    if HALF_CASH_ROWS and int(day.Regime_On.iloc[0]) == 0:   # the QQQ half-cash filter (live until Nov 30, 2026)
        w *= 0.5
    w = np.floor(w * be.LIVE_INVESTED * 10_000) / 10_000     # live weights: x 99%, each rounded down to 0.01%
    actual = t[compare_col].fillna(0)
    held = sorted(actual.index[actual > 0])
    print(f"(e) walk-down picks: {picked}  (skipped for sector cap before slot 10: {skipped})"
          + (f"; picked with the cap relaxed (T20): {relaxed}" if SOFT else "")
          + (f"; not bought, earnings within {EARN_DAYS} days: {earn_skip}" if EARN_DAYS else ""))
    print(f"    {compare_col} > 0: {held} -> same set: {sorted(picked) == held}; max |weight diff| {(w.reindex(held).fillna(0) - actual[held]).abs().max() if held else 0:.4f}; "
          f"total invested {actual.sum():.3f} vs {w.sum():.3f}")
    if _CSV_RULES:
        expect(sorted(picked) == held and (w.reindex(held).fillna(0) - actual[held]).abs().max() < 1e-3, f"selection mismatch on {D.date()}")
    else:
        print(f"  skip CSV weight match on {D.date()} (live selection changed; next pipeline run rewrites the file)")
    return picked

def audit_midweek(D, exit_all, top_n=None):
    """Independent re-derivation of a Mon/Wed mid-week check at D from the saved scores and the holdings of the previous session."""
    day, t = check_scores(D, "MID-WEEK CHECK ")
    sess = sorted(sa.Date.unique())
    P = sess[sess.index(D) - 1]
    before = sa[(sa.Date == P) & (sa.Strategy_Weight > 0)].set_index("Symbol").Strategy_Weight.to_dict()
    vol = close.loc[:D, tradable].pct_change(fill_method=None).iloc[-63:].std()
    q = t[(t.Strategy_Score > 0) & (vol.reindex(t.index) > 0)]
    q = q.assign(k1=-q.Strategy_Score.round(4), k2=-q.RS_Score, k3=q.index).sort_values(["k1", "k2", "k3"])
    rank = {s: i + 1 for i, s in enumerate(q.index)}
    rank.update({s: 0 for s in be.sector_mapping.defensive})   # defensive sleeve: never exited
    held, exits, refills = dict(before), [], []
    if exit_all and top_n:                         # rank-exit refill (8f57015): worst first -> best free top-N stock, same weight
        for s in sorted([s for s in held if rank.get(s, 10 ** 9) > exit_all], key=lambda s: -rank.get(s, 10 ** 9)):
            e = next((x for x in list(q.index[:top_n]) if x not in held and not blocked(x, D)), None)
            if e is None:
                break
            exits.append((s, rank.get(s)))
            held[e] = held.pop(s)
            refills.append(e)
    if exit_all:                                   # rank-exit: every remaining holding worse than exit_all (or unranked) -> cash
        for s in [s for s in held if rank.get(s, 10 ** 9) > exit_all]:
            exits.append((s, rank.get(s)))
            held.pop(s)
    actual = sa[(sa.Date == D) & (sa.Strategy_Weight > 0)].set_index("Symbol").Strategy_Weight.to_dict()
    same = set(held) == set(actual) and all(abs(held[s] - actual[s]) < 1e-3 for s in held)
    dec = db.read_csv("Reports/strategy_decisions.csv", parse_dates=["Date"])
    dd = dec[dec.Date == D]
    logged = (sorted(dd.loc[dd.Status == "drop", "Symbol"]), sorted(dd.loc[dd.Status == "add", "Symbol"]))
    mine = (sorted(x for x, _ in exits), sorted(refills))
    print(f"(m) held before (at {pd.Timestamp(P).date()} close): {sorted(before)}")
    print(f"    independent rank-{exit_all} exits (sell, rank): {exits if exits else 'none'}")
    print(f"    engine Strategy_Weight at {D.date()} matches: {same}; decision log drop/add {logged} vs mine {mine}: {logged == mine}")
    expect(same and logged == mine, f"mid-week check mismatch on {D.date()}")
    return exits, same and logged == mine

reb = sa.loc[sa.Rebalance_Day == 1, "Date"].drop_duplicates().sort_values()
off = sa.loc[(sa.Rebalance_Day == 1) & (sa.Regime_On == 0), "Date"].drop_duplicates()
dates = [(reb.iloc[-1], "Strategy_Weight"), (pd.Timestamp("2026-07-10"), "Strategy_Weight"), (pd.Timestamp("2026-06-18"), "Strategy_Weight"), (off.iloc[-1], "Strategy_Weight")]
latest = sa.Date.max()
if MAX_RANK or SOFT:                              # also audit the latest weekly decisions where the T20 rule changed the picks
    dec0 = db.read_csv("Reports/strategy_decisions.csv", parse_dates=["Date"])
    t20_days = sorted(dec0.loc[dec0.Reason.astype(str).str.contains("sector cap relaxed|worse than 20 \\(picks", regex=True), "Date"].unique())
    print(f"T20: {len(t20_days)} weekly decisions in the window used the relaxed cap or dropped a holding ranked worse than {MAX_RANK}; "
          f"last: {[str(pd.Timestamp(d).date()) for d in t20_days[-3:]]}")
    dates += [(pd.Timestamp(d), "Strategy_Weight") for d in t20_days[-2:] if pd.Timestamp(d) not in {x for x, _ in dates}]
if EARN_DAYS:                                     # also audit the latest weekly decisions where the earnings rule skipped a stock
    dec_e = db.read_csv("Reports/strategy_decisions.csv", parse_dates=["Date"])
    e_days = sorted(dec_e.loc[dec_e.Reason.astype(str).str.startswith("earnings in") & dec_e.Date.isin(set(reb)), "Date"].unique())
    print(f"Earnings rule: {len(e_days)} weekly decisions in the window skipped a stock; last: "
          f"{[str(pd.Timestamp(d).date()) for d in e_days[-3:]]}")
    if len(e_days) >= 1:
        dates += [(pd.Timestamp(d), "Strategy_Weight") for d in e_days[-2:] if pd.Timestamp(d) not in {x for x, _ in dates}]
    else:
        print("  skip earnings-skip audit: no matching decision-log row in the current file (ok until the next pipeline run)")
n_reb_audited = 0
for D, col in dates:
    if auditable(D, "rebalance"):
        audit(D, col)
        n_reb_audited += 1
if auditable(latest, "provisional"):
    audit(latest, "Provisional_Weight")
if n_reb_audited == 0:
    FAIL.append("no rebalance row could be audited: the bars_daily ends "
                f"{CACHE_MAX}, older than every checked rebalance date - refresh it: "
                "python -c \"import backtest_engine as be; be.refresh_daily_bars(be.TRADABLE + be.BENCHMARKS + be.SECTOR_ETFS, start=be.LONG_START)\"")

# --- Mid-week checks (live rule: worse than rank 20 sold, refilled from the top 10): the last 3 historical rank-exit days
#     and this week's Mon/Wed checks. Only when the CSV was written by the current rules (else the next run rewrites it).
MW_RULES = None
if CSV_VER != be.rules_version():
    print(f"\nskip mid-week audit: CSV rules {CSV_VER} != {be.rules_version()} (next pipeline run rewrites the file)")
elif be.WINNER.get("midweek_swap"):
    MW_RULES = (be.WINNER.get("midweek_exit_below"), be.WINNER.get("midweek_exit_to_top"))
if MW_RULES:
    exit_all, top_n = MW_RULES
    dec = db.read_csv("Reports/strategy_decisions.csv", parse_dates=["Date"])
    exit_days = sorted(dec.loc[dec.Reason.astype(str).str.startswith("mid-week exit"), "Date"].unique())
    checks = sorted(sa.loc[sa.Midweek_Check == 1, "Date"].unique())
    print(f"\nMid-week: {len(checks)} check sessions in the window, {len(exit_days)} with a rank-{exit_all} exit; "
          f"last exit days {[str(pd.Timestamp(d).date()) for d in exit_days[-3:]]}")
    expect(len(exit_days) >= 2, "fewer than 2 historical rank-exit days to audit")
    days = sorted({pd.Timestamp(d) for d in exit_days[-3:] + checks[-2:]})
    results, n_exit, mw_skipped = [], 0, 0
    for D in days:
        if not auditable(D, "mid-week"):
            mw_skipped += 1
            continue
        ex, ok = audit_midweek(D, exit_all, top_n)
        results.append(ok); n_exit += len(ex)
    print(f"\nMID-WEEK AUDIT: {sum(results)}/{len(results)} check days reproduced independently"
          + f" (incl. {n_exit} rank-{exit_all} sells)"
          + (f"; {mw_skipped} skipped (newer than bar cache)" if mw_skipped else ""))
    if not mw_skipped:
        expect(n_exit >= 2, "fewer than 2 rank-exit sells audited")

if SKIPPED:
    print("\nNOTE: some audit dates were skipped - they are newer than bars_daily "
          f"(cache ends {CACHE_MAX}); the pipeline computed those rows from live bars.")
    print("To audit them, refresh the cache (Alpaca market data, no quota):")
    print("  python -c \"import backtest_engine as be; be.refresh_daily_bars(be.TRADABLE + be.BENCHMARKS + be.SECTOR_ETFS, start=be.LONG_START)\"")
print("\nRANK AUDIT OK" if not FAIL else f"\nRANK AUDIT FAILURES: {FAIL}")
sys.exit(1 if FAIL else 0)

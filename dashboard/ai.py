"""Per-stock analyst note: the "Generate AI Analysis" pop-up on the Stock Analysis page. Display only; never touches trading.

The note is a verdict (Dec 13, 2026, Chirag: "I want to know what you think whether its a buy, hold, or sell ... along with
reasons"): a **Verdict: BUY / HOLD / SELL** line with a one-sentence bottom line, 3-5 plain-English reasons (at most one key
number each, no internal field names), key risks and optionally what would change the analyst's mind. The verdict is the
analyst's own judgment, weighing valuation vs fair value, momentum / rank, fundamentals, sentiment / news, market context (the
stock's trend vs its 50/200-day averages and QQQ vs its 200-day average) and the bot's existing signal; it may differ from the
bot's signal, and then the pop-up shows a "Bot signal: X" line. Figures come only from the project's tables (signal_analysis,
the fundamentals workbook, the saved news, earnings_date, the sleeve ledger, do_not_buy, QQQ bars). A language model writes it
when a key works (chatbot.llm.complete: GROQ_API_KEY / GEMINI_API_KEY in .env); its text is rejected if it quotes a figure that
is not in the data block, has no verdict line, or uses internal field names. With no working key the same note comes from a
deterministic template whose rules-based verdict is documented in analyst_points(). Model notes are cached per symbol per day
(data/ai_notes.json, keys "v2|SYM|day", so the older number-dump notes are not shown again); Refresh bypasses the cache.
Dollar signs are escaped at render time (escape_dollars). Nothing here can raise into the page: every step has a fallback."""
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from datetime import date, datetime, timedelta

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.environ.get("STOCK_ANALYSIS_AI_CACHE") or os.path.join(ROOT, "data", "ai_notes.json")
KEEP_DAYS = 3                     # cached notes older than this are dropped
BUDGET = 30                       # seconds the language model may take in total (all providers)
DISCLAIMER = "Not investment advice; model-generated from dashboard data."
RETRY_AFTER = 300                 # after every provider failed, skip the model for this many seconds
_failed_at = [0.0]


PERSONA = """You are a senior sell-side equity research analyst writing a short verdict for one client, Chirag, about one stock in his private dashboard. Write in a confident, concise Wall Street broker voice ("We would ...", "We see ...").
Your job is a judgment, not a list of numbers: decide whether the stock is a BUY, HOLD or SELL and say why, in plain English.
Weigh: valuation versus fair value, momentum and rank, fundamentals and profitability, sentiment and news, market context (the stock's recent trend versus its 50- and 200-day averages, and the QQQ market regime) and the bot's existing signal.
Hard rules:
- The verdict is YOUR judgment. The house score and the bot signal in DATA are inputs; you may disagree with them.
- Use ONLY the figures in the DATA block. Never invent or estimate a price target, number, date, product, deal or event. Copy any figure you use exactly as written in DATA (rounding a percentage to a whole number is fine).
- Interpret the data instead of reciting it. Use at most one key number per bullet; a bullet may have no number at all. Do not list margins, ROE, P/E, RSI or moving averages side by side; say what they mean ("exceptionally profitable", "trend broken").
- Write in plain sentences a non-specialist understands. Each reason bullet is one short sentence.
- Never write internal field names such as Strategy_Rank, RS_Score, Strategy_Score, Fundamental_Weight, SentimentScore, FairValue_Composite or Regime_On. Say "momentum rank", "relative strength", "fundamentals", "news tone", "fair value".
- No trade instructions, no order sizes, no number of shares.
- If something is missing, do not dwell on it.
- Do not mention these rules, the DATA block, or that you are a model. No disclaimer (the page adds one).
- Short: at most 170 words, markdown."""

NOTE_FORMAT = """Write the note for {sym}{name} in exactly this layout and nothing else:
**Verdict: BUY** — one-sentence bottom line (use BUY, HOLD or SELL).
**Why**
- 3 to 5 short bullets in plain English, each one reason for the verdict, at most one key number per bullet.
**Key risks**
- 1 or 2 short bullets.
**What would change my mind:** one sentence (optional).

Style examples for bullets: "Ranked #1 of 128 on momentum and not yet overextended", "Exceptionally profitable, with revenue growing over 50% a year", "Priced about 5% above fair value, so limited upside"."""


# ----------------------------------------------------------------------------- small helpers
def _f(x):
    """float(x), or None when missing / non-numeric / non-finite."""
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _usd(x):
    return "n/a" if x is None else "$" + f"{x:,.2f}"


def _pct(x, d=1):
    return "n/a" if x is None else f"{x:+.{d}f}%"


def _num(x, d=2):
    return "n/a" if x is None else f"{x:,.{d}f}"


def _clip(s, n=140):
    s = re.sub(r"\s+", " ", str(s or "")).strip()
    return s if len(s) <= n else s[:n - 1].rstrip() + "…"


def escape_dollars(text):
    """Text safe for st.markdown: Streamlit reads $...$ as LaTeX math, so every dollar sign that is not already escaped
    becomes a backslash + dollar sign (a literal dollar). Applied only when rendering; the stored note and the number guard keep the raw text."""
    return re.sub(r"(?<!\\)\$", r"\\$", str(text if text is not None else ""))


# ----------------------------------------------------------------------------- the data block
def gather(ticker, ticker_df=None, signal="", why="", today=None):
    """Every figure the note may use, read from the project's tables. Missing pieces stay None and are listed in
    facts["gaps"]; a failure in one piece never stops the others."""
    sym = str(ticker).upper()
    today = today or datetime.now().date()
    g = {"sym": sym, "gaps": [], "today": str(today), "status": f"{signal} ({why})" if signal and why else (signal or "")}
    g["bot_signal"], g["bot_why"] = str(signal or "").strip(), str(why or "").strip()

    def gap(msg):
        g["gaps"].append(msg)

    try:
        import sector_mapping as sm
        g["name"] = sm.symbol_name.get(sym, "")
        g["sector"] = sm.symbol_sector.get(sym, "")
        g["do_not_buy"] = sym in sm.do_not_buy
    except Exception:
        g.setdefault("name", "")
        gap("sector / do_not_buy list unavailable")
    row, total = None, None
    try:
        from dashboard import data
        sig = ticker_df if ticker_df is not None and len(ticker_df) else data.signals()
        sig = sig[sig["Symbol"].astype(str) == sym]
        if len(sig):
            row = sig.sort_values("Date").iloc[-1]
        try:
            allsig = data.signals()
            last = allsig[allsig["Date"] == (row["Date"] if row is not None else allsig["Date"].max())]
            total = int(last["Strategy_Rank"].notna().sum()) or None
        except Exception:
            total = None
    except Exception:
        gap("price / signal table unavailable")
    if row is not None:
        close, ma10 = _f(row.get("Close")), _f(row.get("ma_10"))
        g.update(date=str(pd.Timestamp(row["Date"]).date()), close=close, ma10=ma10, ma50=_f(row.get("ma_50")),
                 ma200=_f(row.get("ma_200")), rsi=_f(row.get("RSI")), rank=_f(row.get("Strategy_Rank")), rank_total=total,
                 rs=_f(row.get("RS_Score")), score=_f(row.get("Strategy_Score")), sent=_f(row.get("SentimentScore")),
                 fw=_f(row.get("Fundamental_Weight")),
                 stretch=(close / ma10 - 1) * 100 if close and ma10 else None)
        if g["rank"] is None:
            gap("not ranked in the live strategy (score missing or stock not eligible)")
    else:
        # new stocks have bars before their first signal row (signals and ranks appear on the next run_all)
        try:
            from dashboard import data
            b = data.ohlcv(sym)["Close"].dropna()
            if len(b):
                close, ma10 = float(b.iloc[-1]), float(b.tail(10).mean())
                g.update(date=str(pd.Timestamp(b.index[-1]).date()), close=close, ma10=ma10,
                         ma50=float(b.tail(50).mean()) if len(b) >= 50 else None,
                         ma200=float(b.tail(200).mean()) if len(b) >= 200 else None, rank_total=total,
                         stretch=(close / ma10 - 1) * 100 if ma10 else None)
                gap("not ranked yet: signals and ranks for this stock appear after the next run_all")
            else:
                gap(f"no price data for {sym}")
        except Exception:
            gap(f"no price data for {sym}")
    # fundamentals workbook
    try:
        from dashboard import data
        co = data.load_company()
        r = co[co["Symbol"].astype(str).str.strip().str.upper() == sym] if co is not None and "Symbol" in co else []
        if len(r):
            r = r.iloc[0]
            g.update(fv=_f(r.get("FairValue_Composite")), fv_low=_f(r.get("FairValue_Low")), fv_high=_f(r.get("FairValue_High")),
                     fv_conf=_f(r.get("Valuation_Confidence")), fv_disp=_f(r.get("MethodDispersion")), pe=_f(r.get("PE_Ratio")),
                     net_margin=_f(r.get("TTM_NetProfitMargin")), op_margin=_f(r.get("TTM_OperatingMargin")),
                     gross_margin=_f(r.get("TTM_GrossMargin")), rev_growth=_f(r.get("RevenueGrowth_YoY")),
                     eps_growth=_f(r.get("EPSGrowth_YoY")), de=_f(r.get("Debt_to_Equity")), roe=_f(r.get("TTM_ROE")),
                     profit=str(r.get("Profitability_Status") or ""),
                     fiscal=str(pd.Timestamp(r.get("FiscalDateEnding")).date()) if pd.notna(r.get("FiscalDateEnding")) else "")
        else:
            gap("fundamentals and fair value are not on file yet (they arrive in the next support rotation)")
    except Exception:
        gap("fundamentals workbook unavailable")
    price = g.get("close")
    for key, src in (("up", "fv"), ("up_low", "fv_low"), ("up_high", "fv_high")):
        v = g.get(src)
        g[key] = (v / price - 1) * 100 if v and price else None
    # news
    try:
        from dashboard import data
        n = data.load_news()
        n = n[n["symbol"].astype(str) == sym].copy()
        n["date"] = pd.to_datetime(n["date"], errors="coerce", utc=True)
        n = n.sort_values("date", ascending=False)
        lab = n["sentiment_label"].astype(str).str.lower()
        g["news_n"] = {k: int((lab == k).sum()) for k in ("positive", "negative", "neutral")}
        pick = lambda k: [{"title": _clip(r.headline), "source": str(r.source or ""), "date": f"{r.date:%Y-%m-%d}" if pd.notna(r.date) else ""}
                          for r in n[lab == k].head(3).itertuples()]
        g["news_pos"], g["news_neg"] = pick("positive"), pick("negative")
        if n.empty:
            gap("no saved headlines for this stock")
    except Exception:
        gap("saved news unavailable")
    # earnings
    try:
        from dashboard import data
        e = data.last_next_earnings([sym]).iloc[0]
        g["next_ed"], g["last_ed"] = e["Next ED"] or "", e["Last ED"] or ""
        g["ed_days"] = (date.fromisoformat(g["next_ed"]) - today).days if g["next_ed"] else None
        if not g["next_ed"]:
            gap("next earnings date not on file")
    except Exception:
        gap("earnings table unavailable")
    # market context: QQQ versus its 200-day average
    try:
        from dashboard import data
        q = data.ohlcv("QQQ")["Close"].dropna()
        if len(q) >= 200:
            g["qqq"], g["qqq_ma200"] = float(q.iloc[-1]), float(q.tail(200).mean())
            g["qqq_above_200"] = g["qqq"] > g["qqq_ma200"]
    except Exception:
        pass
    # live book
    try:
        import sleeves
        led = sleeves.load_ledger()
        g["held"] = sym in sleeves.holders(led) if led else None
    except Exception:
        g["held"] = None
        gap("sleeve ledger unavailable")
    try:
        import manual_trade
        b = manual_trade.load_blocks().get(sym)
        g["manual_block"] = _f((b or {}).get("block_until_price")) if b else None
    except Exception:
        g["manual_block"] = None
    return g


def pillars(g):
    """Four signed pillars (None = no data): momentum, valuation, fundamentals, sentiment; each -2..+2 or -1..+1."""
    rank, score, total = g.get("rank"), g.get("score"), g.get("rank_total") or 135
    if rank is None and score is None:
        m = None
    elif score is not None and score > 0:
        m = 2 if rank is not None and rank <= 10 else 1 if rank is not None and rank <= 30 else 0
    else:
        m = -2 if rank is not None and rank > total * 0.5 else -1
    up = g.get("up")
    if up is None:
        v = None
    else:
        v = 2 if up >= 30 else 1 if up >= 10 else -2 if up <= -30 else -1 if up <= -10 else 0
        if (g.get("fv_conf") or 0) < 0.4:
            v = int(v / 2)                     # low-confidence fair value counts for less
    fw = g.get("fw")
    f = None if fw is None and not g.get("profit") else (1 if (fw or 0) >= 5 else -1 if (fw or 0) <= -3 or g.get("profit") == "Unprofitable" else 0)
    sent = g.get("sent")
    s = None if sent is None else 1 if sent >= 2 else -1 if sent <= -2 else 0
    return {"momentum": m, "valuation": v, "fundamentals": f, "sentiment": s}


def rating(g):
    """(Buy | Hold | Sell, conviction, total points, pillars) from the four pillars. Points: >= 3 Buy, <= -3 Sell, else Hold."""
    p = pillars(g)
    have = [x for x in p.values() if x is not None]
    t = sum(have)
    r = "Buy" if t >= 3 else "Sell" if t <= -3 else "Hold"
    conv = "Low" if len(have) <= 2 or abs(t) <= 1 else "High" if len(have) == 4 and abs(t) >= 4 else "Medium"
    return r, conv, t, p


def data_block(g):
    """The DATA text the model sees (and the only source of figures it may quote)."""
    r, conv, t, p = rating(g)
    L = [f"SYMBOL: {g['sym']}   COMPANY: {g.get('name') or 'n/a'}   SECTOR: {g.get('sector') or 'n/a'}   DATE (last close): {g.get('date', 'n/a')}",
         f"HOUSE SCORE (a starting point, not a required verdict): {r}, conviction {conv}   (house points {t:+d}: momentum {p['momentum']}, valuation {p['valuation']}, "
         f"fundamentals {p['fundamentals']}, sentiment {p['sentiment']}; None = no data)",
         f"PRICE: close {_usd(g.get('close'))}",
         f"FAIR VALUE: FairValue_Composite {_usd(g.get('fv'))}, FairValue_Low {_usd(g.get('fv_low'))}, FairValue_High {_usd(g.get('fv_high'))}, "
         f"Valuation_Confidence {_num(g.get('fv_conf'))}, MethodDispersion {_num(g.get('fv_disp'))}",
         f"IMPLIED UPSIDE vs price: to composite {_pct(g.get('up'))}, to low {_pct(g.get('up_low'))}, to high {_pct(g.get('up_high'))}",
         f"MOMENTUM: Strategy_Rank {_num(g.get('rank'), 0)} of {g.get('rank_total') or 'n/a'} (1 = best), RS_Score {_num(g.get('rs'), 1)}, "
         f"Strategy_Score {_num(g.get('score'), 1)}, 10-day stretch {_pct(g.get('stretch'))} vs its 10-day average (new buys are skipped above +15.0%), "
         f"RSI {_num(g.get('rsi'), 1)}, 50-day average {_usd(g.get('ma50'))}, 200-day average {_usd(g.get('ma200'))}",
         f"FUNDAMENTALS: Fundamental_Weight {_num(g.get('fw'), 1)} (scale -10 to +10), TTM net margin {_num(g.get('net_margin'), 1)}%, "
         f"TTM operating margin {_num(g.get('op_margin'), 1)}%, TTM gross margin {_num(g.get('gross_margin'), 1)}%, "
         f"revenue growth YoY {_pct(g.get('rev_growth'))}, EPS growth YoY {_pct(g.get('eps_growth'))}, debt-to-equity {_num(g.get('de'))}, "
         f"ROE {_num(g.get('roe'), 1)}%, P/E {_num(g.get('pe'), 1)}, profitability {g.get('profit') or 'n/a'}, latest quarter ended {g.get('fiscal') or 'n/a'}",
         f"NEWS: SentimentScore {_num(g.get('sent'), 1)} (scale -10 to +10); saved headlines {g.get('news_n', {}).get('positive', 0)} positive, "
         f"{g.get('news_n', {}).get('negative', 0)} negative, {g.get('news_n', {}).get('neutral', 0)} neutral"]
    for k, lab in (("news_pos", "positive"), ("news_neg", "negative")):
        for h in g.get(k) or []:
            L.append(f"  {lab} headline ({h['date']}, {h['source']}): {h['title']}")
    L.append(f"EARNINGS: next {g.get('next_ed') or 'n/a'}" + (f" (in {g['ed_days']} days)" if g.get("ed_days") is not None else "")
             + f", last {g.get('last_ed') or 'n/a'} (the live strategy does not newly buy within 5 days of earnings)")
    book = "n/a" if g.get("held") is None else "yes" if g["held"] else "no"
    rk = g.get("rank")
    L.append(f"LIVE BOOK: held now {book}; live rank {_num(rk, 0)}, top-10 cut {'inside' if rk is not None and rk <= 10 and (g.get('score') or 0) > 0 else 'outside'} "
             f"(score must also be above 0; no sector limit from Dec 18, 2026); do_not_buy {'YES' if g.get('do_not_buy') else 'no'}; "
             f"manual price block {_usd(g['manual_block']) if g.get('manual_block') else 'none'}; dashboard status: {g.get('status') or 'n/a'}")
    if g.get("qqq_above_200") is not None:
        L.append(f"MARKET: QQQ close {_usd(g.get('qqq'))}, its 200-day average {_usd(g.get('qqq_ma200'))}: QQQ is "
                 f"{'above' if g['qqq_above_200'] else 'below'} its 200-day average ({'risk-on' if g['qqq_above_200'] else 'risk-off'} backdrop)")
    if g.get("bot_signal"):
        L.append(f"BOT SIGNAL (the dashboard's existing signal for this stock): {g['bot_signal']}" + (f" ({g['bot_why']})" if g.get("bot_why") else ""))
    if g["gaps"]:
        L.append("DATA GAPS: " + "; ".join(g["gaps"]))
    return "\n".join(L)


# ----------------------------------------------------------------------------- the rules-based verdict (template)
def bot_view(g):
    """The bot's existing signal as BUY / HOLD / SELL (None when the stock is not ranked or no signal was passed)."""
    s = str(g.get("bot_signal") or "").strip().lower()
    if s == "buy":
        return "BUY"
    if s == "hold":
        return "HOLD"
    if s in ("sold", "sell", "score below 0", "blocked"):
        return "SELL"
    return None


def analyst_points(g):
    """Points behind the template verdict, and their breakdown.
    - momentum, valuation, fundamentals, sentiment: the four pillars (each -2..+2), missing = 0.
    - trend: +1 if the close is above both its 50- and 200-day averages, -1 if below both, else 0.
    - market: -1 when QQQ is below its 200-day average (risk-off), 0 otherwise or when unknown.
    - bot: +1 if the bot's signal is Buy, -1 if it is Sold / Sell / Score below 0 / Blocked, else 0.
    Verdict: total >= 3 BUY, <= -3 SELL, otherwise HOLD."""
    p = pillars(g)
    pts = {k: (v or 0) for k, v in p.items()}
    c, a50, a200 = g.get("close"), g.get("ma50"), g.get("ma200")
    pts["trend"] = 0
    if c and a50 and a200:
        pts["trend"] = 1 if c > a50 and c > a200 else -1 if c < a50 and c < a200 else 0
    elif c and a200:
        pts["trend"] = 1 if c > a200 else -1
    pts["market"] = -1 if g.get("qqq_above_200") is False else 0
    bv = bot_view(g)
    pts["bot"] = 1 if bv == "BUY" else -1 if bv == "SELL" else 0
    return sum(pts.values()), pts


def analyst_verdict(g):
    """(BUY | HOLD | SELL, conviction) from analyst_points. Conviction: Low with fewer than two pillars of data or
    |total| <= 2 (close to the line), High with all four pillars and |total| >= 5, else Medium."""
    t, _ = analyst_points(g)
    have = len([x for x in pillars(g).values() if x is not None])
    v = "BUY" if t >= 3 else "SELL" if t <= -3 else "HOLD"
    conv = "low" if have <= 2 or abs(t) <= 2 else "high" if have == 4 and abs(t) >= 5 else "medium"
    return v, conv


def _n0(x):
    return f"{abs(x):.0f}%"


def template_note(g):
    """The verdict note written from the data alone (no model): used when no LLM key works or the model's text is rejected.
    Same layout as the model note: verdict + bottom line, 3-5 plain-English reasons (at most one key number each),
    key risks, what would change my mind. The verdict comes from analyst_verdict (rules in analyst_points)."""
    v, conv = analyst_verdict(g)
    sym, name = g["sym"], g.get("name") or ""
    rk, tot = g.get("rank"), g.get("rank_total")
    up, c = g.get("up"), g.get("close")
    stretch = g.get("stretch")
    # bottom line
    bits = []
    if rk is not None:
        bits.append("strong momentum" if rk <= 10 and (g.get("score") or 0) > 0 else "weak momentum" if tot and rk > tot * 0.5 else "middling momentum")
    if up is not None:
        bits.append("a discount to fair value" if up >= 10 else "a price above fair value" if up <= -10 else "a price near fair value")
    if g.get("profit") == "Profitable":
        bits.append("solid profitability")
    elif g.get("profit") == "Unprofitable":
        bits.append("no profits yet")
    picture = ", ".join(bits[:-1]) + (" and " if len(bits) > 1 else "") + bits[-1] if bits else "thin data"
    lead = {"BUY": "We would be buyers", "SELL": "We would stay away or sell", "HOLD": "We would hold off for now"}[v]
    joiner = "despite" if (v == "BUY" and bits and ("weak momentum" in bits or "a price above fair value" in bits)) or \
                         (v != "BUY" and bits and bits[0] == "strong momentum") else "given"
    head = f"**{sym}{' · ' + name if name else ''}**\n\n**Verdict: {v}** — {lead} on {sym}: {picture} ({conv} conviction)." \
        .replace(f"on {sym}: ", f"on {sym} {joiner} " if bits else f"on {sym}: ")
    # reasons, in plain English, one key number at most
    why = []
    if rk is not None:
        of = f" of {tot}" if tot else ""
        if rk <= 10 and (g.get("score") or 0) > 0:
            why.append(f"Ranked #{rk:.0f}{of} on momentum" + (", though it is stretched after the recent run" if (stretch or 0) > 15
                                                          else ", and not yet overextended"))
        elif tot and rk > tot * 0.5:
            why.append(f"Momentum is weak, ranked #{rk:.0f}{of}")
        elif (g.get("score") or 0) <= 0:
            why.append(f"Relative strength is negative despite a middle-of-the-pack rank (#{rk:.0f}{of})")
        else:
            why.append(f"Momentum is positive but not leading, ranked #{rk:.0f}{of}")
    if up is not None:
        if up >= 10:
            why.append(f"About {_n0(up)} upside to fair value, leaving room to re-rate")
        elif up <= -10:
            why.append(f"Priced about {_n0(up)} above fair value, so limited upside")
        else:
            why.append("Trades close to fair value, so valuation is no strong driver either way")
    rg = g.get("rev_growth")
    if g.get("profit") == "Unprofitable":
        why.append("The company is losing money on a trailing basis")
    elif rg is not None and rg >= 20 and g.get("profit") == "Profitable":
        why.append(f"{'Exceptionally p' if rg >= 50 else 'P'}rofitable, with revenue growing about {_n0(rg)} a year")
    elif g.get("profit") == "Profitable" and (g.get("net_margin") or 0) >= 20:
        why.append(f"Highly profitable, with a net margin around {_n0(g['net_margin'])}")
    elif g.get("profit") == "Profitable":
        why.append("Profitable, with no major fundamental red flags" if (g.get("fw") or 0) > -3 else "Profitable, but the fundamentals score is weak")
    elif g.get("fw") is None:
        why.append(f"Fundamentals are not on file for {sym} yet, so the call rests on price and news")
    a50, a200 = g.get("ma50"), g.get("ma200")
    if c and a200:
        if c > a200 and (not a50 or c > a50):
            why.append("The trend is constructive: the price is above its 50- and 200-day averages" if a50 else "The trend is constructive: the price is above its 200-day average")
        elif c < a200 and (not a50 or c < a50):
            why.append("The trend is weak: the price is below its 50- and 200-day averages" if a50 else "The trend is weak: the price is below its 200-day average")
        else:
            why.append("The trend is mixed, with the price between its 50- and 200-day averages")
    sent = g.get("sent")
    if sent is not None and sent >= 2:
        why.append("News flow has been clearly positive")
    elif sent is not None and sent <= -2:
        why.append("News flow has been clearly negative")
    if g.get("qqq_above_200") is False:
        why.append("The market backdrop is soft, with QQQ below its 200-day average")
    if len(why) < 3:
        why.append("Too little data is on file for a stronger view")
    why = why[:5]
    # risks
    risk = []
    if up is not None and up <= -10:
        risk.append(f"Valuation: the price is about {_n0(up)} above fair value")
    if g.get("fv") and (g.get("fv_conf") or 1) < 0.5:
        risk.append("The fair-value estimate is low confidence")
    if (stretch or 0) > 15:
        risk.append(f"Stretched about {_n0(stretch)} above its 10-day average, so a pullback is possible")
    if c and a200 and c < a200:
        risk.append("The price is below its 200-day average")
    if rk is not None and tot and rk > tot * 0.5:
        risk.append("Momentum could keep lagging")
    if sent is not None and sent <= -2:
        risk.append("Negative news tone could weigh on the stock")
    if (g.get("de") or 0) > 1.5:
        risk.append(f"High leverage, with debt about {g['de']:.1f} times equity")
    if g.get("profit") == "Unprofitable":
        risk.append("Continued losses")
    if g.get("ed_days") is not None and 0 <= g["ed_days"] <= 10:
        risk.append(f"Earnings in {g['ed_days']} days could move the stock sharply")
    if g.get("do_not_buy"):
        risk.append("The stock is on the bot's do-not-buy list")
    if g.get("do_not_buy"):
        risk.insert(0, "The stock is on the bot's do-not-buy list")
    if not risk:
        risk.append("No major red flags in the dashboard data; a broad market sell-off is the main risk")
    risk = risk[:2]
    # what would change my mind
    if v == "BUY":
        change = "A break in momentum out of the leaders, or the price running well past fair value."
    elif v == "SELL":
        change = "Momentum turning back up with the price reclaiming its longer-term averages."
    elif rk is not None and tot and rk > tot * 0.5 and up is not None and up >= 10:
        change = "Momentum turning up while the discount to fair value holds."
    else:
        change = "Momentum moving into the leaders with the price at or below fair value, or a clear breakdown in the trend."
    out = [head, "**Why**\n" + "\n".join(f"- {w}" for w in why), "**Key risks**\n" + "\n".join(f"- {x}" for x in risk),
           f"**What would change my mind:** {change}"]
    held = {True: "held in the live book", False: "not held in the live book"}.get(g.get("held"))
    if held:
        out.append(f"*Live book: {held}.*")
    return "\n\n".join(out)


# ----------------------------------------------------------------------------- guard: no invented figures
_NUM = re.compile(r"(?<![A-Za-z_])[-+−]?\$?\d[\d,]*(?:\.\d+)?")


def _numbers(text):
    out = []
    for m in _NUM.findall(text or ""):
        try:
            out.append(float(m.replace("−", "-").replace("$", "").replace(",", "").replace("+", "")))
        except ValueError:
            pass
    return out


def unsupported_numbers(text, block, extra=(0, 1, 2, 3, 4, 5, 10, 15, 30, 50, 100, 200)):
    """Figures in text that are not in the data block (compared as absolute values, 0.6% or 0.05 tolerance; a whole number
    within 1.0 of a data figure counts as that figure rounded)."""
    ok = [abs(x) for x in _numbers(block)] + [float(x) for x in extra]
    bad = []
    for x in _numbers(text):
        x = abs(x)
        if any(abs(x - y) <= max(0.051, 0.006 * y) for y in ok):
            continue
        if x == int(x) and any(abs(x - y) <= 1.0 for y in ok):
            continue                                   # a data figure rounded to a whole number (79.4% -> 80%, or ">60%" for 60.7%)
        bad.append(x)
    return bad


# ----------------------------------------------------------------------------- checking the model's note
INTERNAL_NAMES = ("Strategy_Rank", "RS_Score", "Strategy_Score", "Fundamental_Weight", "SentimentScore", "FairValue_Composite",
                  "FairValue_Low", "FairValue_High", "Regime_On", "Valuation_Confidence")
_VERDICT = re.compile(r"Verdict:\s*\**\s*(BUY|HOLD|SELL)\b", re.I)


def verdict_of(text):
    """BUY / HOLD / SELL from the note's verdict line, or None."""
    m = _VERDICT.search(text or "")
    return m.group(1).upper() if m else None


def bullet_numbers(line):
    """How many key numbers a bullet quotes. A rank ("#10 of 128", "125 of 128") counts once; moving-average names
    ("50-day", "200-day", "10-day") and "F-35" are labels, not figures."""
    t = re.sub(r"#?\d+\s+of\s+\d+", " rank ", line)
    t = re.sub(r"\b\d+[-\u2010-\u2015 ]day\b", " ", t, flags=re.I)
    t = re.sub(r"\bF-\d+\b", " ", t)
    return len(_NUM.findall(t))


def crowded_bullets(text, limit=2):
    """Bullets that quote more than limit key numbers (a list of numbers instead of a reason)."""
    return [l.strip() for l in (text or "").splitlines() if l.strip().startswith(("-", "*", "\u2022")) and bullet_numbers(l) > limit]


def note_problems(text, block):
    """Why a model note is rejected ('' = accepted): an invented figure, no verdict line, internal field names, or bullets
    that list numbers instead of giving reasons."""
    bad = unsupported_numbers(text, block)
    if bad:
        return f"the model quoted figures that are not in the data ({', '.join(f'{x:g}' for x in bad[:4])})"
    if not verdict_of(text):
        return "the model did not give a BUY / HOLD / SELL verdict"
    names = [n for n in INTERNAL_NAMES if n.lower() in (text or "").lower()]
    if names:
        return f"the model listed internal field names ({', '.join(names[:3])})"
    if crowded_bullets(text):
        return "the model listed several numbers in one bullet instead of giving a plain-English reason"
    return ""


def bot_signal_line(res):
    """'Bot signal: X' when the note's verdict differs from the bot's existing signal, else ''."""
    bot = str((res.get("facts") or {}).get("bot_signal") or "").strip()
    v = verdict_of(res.get("text"))
    if not bot or not v or bot.lower() == "not ranked":
        return ""
    same = {"buy": "BUY", "hold": "HOLD", "sold": "SELL", "sell": "SELL", "score below 0": "SELL"}.get(bot.lower())
    return "" if same == v else f"*Bot signal: {bot.upper()}*"


# ----------------------------------------------------------------------------- cache (per symbol per day)
CACHE_VERSION = "v2"   # v2 = verdict-style notes (Dec 13, 2026); older number-dump notes (key "SYM|day") are never read again


def _cache_key(sym, day):
    return f"{CACHE_VERSION}|{sym}|{day}"

def _cache_load():
    try:
        with open(CACHE, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def cache_get(sym, day):
    e = _cache_load().get(_cache_key(sym, day))
    return e if isinstance(e, dict) and e.get("text") else None


def cache_put(sym, day, entry):
    try:
        d = _cache_load()
        oldest = str(date.fromisoformat(str(day)) - timedelta(days=KEEP_DAYS))
        keep = {k: v for k, v in d.items() if k.split("|")[-1] >= oldest}
        keep[_cache_key(sym, day)] = entry
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        tmp = CACHE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(keep, f, ensure_ascii=False)
        os.replace(tmp, CACHE)
    except Exception:
        pass                                           # a cache failure never matters


# ----------------------------------------------------------------------------- the model call
def _llm(messages, call=None):
    """{"text", "provider", "model"} or None. Same providers as the dashboard chat; hard wall-clock cap."""
    if call is None:
        try:
            from chatbot import llm
        except Exception:
            return None
        if not [p for p in llm.providers() if p[0] != "ollama"]:
            return None
        call = lambda m: llm.complete(m, budget=BUDGET)
    ex = ThreadPoolExecutor(max_workers=1)
    try:
        return ex.submit(call, messages).result(timeout=BUDGET + 5)
    except (FutureTimeout, Exception):
        return None
    finally:
        ex.shutdown(wait=False)


def build_note(ticker, ticker_df=None, signal="", why="", force=False, call=None, g=None):
    """The analyst note: {"text", "source": llm|cache|template, "provider", "model", "why": str, "facts", "block"}. Never raises."""
    try:
        g = g or gather(ticker, ticker_df, signal, why)
    except Exception as e:
        g = {"sym": str(ticker).upper(), "gaps": [f"data unavailable ({type(e).__name__})"], "today": str(datetime.now().date())}
    block = data_block(g)
    sym, day = g["sym"], g.get("date") or g.get("today")
    res = {"facts": g, "block": block, "provider": "", "model": "", "why": ""}
    if not force:
        hit = cache_get(sym, day)
        if hit:
            return {**res, "text": hit["text"], "source": "cache", "provider": hit.get("provider", ""), "model": hit.get("model", ""),
                    "why": f"saved {hit.get('made_at', '')}"}
    why_not = ""
    if len([x for x in pillars(g).values() if x is not None]) <= 1:
        why_not = "there is too little data on this stock yet (fewer than two of momentum, valuation, fundamentals and news) for a model-written note"
    elif call is None and time.time() - _failed_at[0] < RETRY_AFTER and not force:
        why_not = "the language model failed a moment ago; it will be retried soon"
    else:
        msgs = [{"role": "system", "content": PERSONA},
                {"role": "user", "content": "DATA\n" + block + "\n\n" + NOTE_FORMAT.format(sym=sym, name=f" ({g['name']})" if g.get("name") else "")}]
        for attempt in range(2):
            ans = _llm(msgs, call)
            if not ans or not ans.get("text"):
                why_not = "no language-model key answered (GROQ_API_KEY / GEMINI_API_KEY in .env)"
                _failed_at[0] = time.time()
                break
            problem = note_problems(ans["text"], block)
            if not problem:
                out = {"text": ans["text"].strip(), "provider": ans.get("provider", ""), "model": ans.get("model", "")}
                cache_put(sym, day, {**out, "made_at": datetime.now().strftime("%Y-%m-%d %H:%M")})
                return {**res, **out, "source": "llm"}
            why_not = problem
            msgs = msgs + [{"role": "assistant", "content": ans["text"]},
                           {"role": "user", "content": "Rewrite the note in the required layout, opening with **Verdict: BUY**, "
                                                       "**Verdict: HOLD** or **Verdict: SELL**. Use only figures from DATA, at most one key "
                                                       "number per bullet, and no internal field names."}]
    try:
        text = template_note(g)
    except Exception as e:
        text = f"**{sym}** — the note could not be written ({type(e).__name__}). Figures:\n\n" + block
    return {**res, "text": text, "source": "template", "why": why_not}


def follow_up(res, history, question, call=None):
    """Answer one follow-up in the same persona from the same data block: (text, provider) or (None, reason)."""
    system = PERSONA + ("\n- This is a follow-up question: answer in at most 120 words, same voice, same rules: plain English, "
                        "a judgment with reasons, few numbers, no internal field names.")
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": "DATA\n" + res["block"] + "\n\nYour note so far:\n" + res["text"]}]
    for q, a in history[-4:]:
        msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": str(question)[:400]})
    for attempt in range(2):
        ans = _llm(msgs, call)
        if not ans or not ans.get("text"):
            return None, "No language-model key answered, so follow-up questions are unavailable right now."
        if not unsupported_numbers(ans["text"], res["block"] + "\n" + res["text"] + "\n" + str(question)):
            return ans["text"].strip(), ans.get("provider", "")
        msgs = msgs + [{"role": "assistant", "content": ans["text"]},
                       {"role": "user", "content": "Use only figures from DATA, copied exactly. Answer again."}]
    return None, "The model's answer used figures that are not in the dashboard data, so it was discarded. Try rephrasing."


# ----------------------------------------------------------------------------- the pop-up
def _render(ticker, ticker_df, signal, why):
    sym = str(ticker).upper()
    top = st.columns([4, 1])
    top[0].markdown(f"### {sym}")
    force = top[1].button("Refresh", key=f"ai_refresh_{sym}", width="stretch")
    if force:
        st.session_state.pop(f"ai_hist_{sym}", None)
    with st.spinner(f"Writing the analyst note for {sym}…"):
        res = build_note(ticker, ticker_df, signal, why, force=force)
    st.markdown(escape_dollars(res["text"]))
    bot_line = bot_signal_line(res)
    if bot_line:
        st.markdown(escape_dollars(bot_line))
    if res["source"] == "template":
        st.caption("Template note written from dashboard data" + (f" — {res['why']}." if res["why"] else "."))
    else:
        who = f"{res['provider']} · {res['model']}".strip(" ·")
        st.caption(f"Written by {who or 'a language model'} from dashboard data" + (f" ({res['why']})" if res["source"] == "cache" else "")
                   + f" · prices as of {res['facts'].get('date', 'n/a')}")
    st.caption(DISCLAIMER)
    facts = res["facts"]
    heads = [(lab, facts.get(k) or []) for lab, k in (("Positive headlines", "news_pos"), ("Negative headlines", "news_neg"))]
    if any(h for _, h in heads):
        with st.expander("Saved headlines (no model)"):
            for lab, hs in heads:
                if hs:
                    st.markdown(escape_dollars(f"**{lab}**\n" + "\n".join(f"- {h['title']} — {h['source']}, {h['date']}" for h in hs)))
    with st.expander("Data used (every figure in the note comes from here)"):
        st.code(res["block"], language=None)
    hist = st.session_state.setdefault(f"ai_hist_{sym}", [])
    for q, a in hist:
        st.markdown(escape_dollars(f"**You:** {q}"))
        st.markdown(escape_dollars(a))
    with st.form(f"ai_followup_{sym}", clear_on_submit=True):
        q = st.text_input("Ask a follow-up (same analyst, same data)", key=f"ai_q_{sym}", placeholder=f"e.g. What would change your view on {sym}?")
        asked = st.form_submit_button("Ask")
    if asked and q.strip():
        with st.spinner("Thinking…"):
            text, info = follow_up(res, hist, q.strip())
        if text:
            hist.append((q.strip(), text))
            st.markdown(escape_dollars(f"**You:** {q.strip()}"))
            st.markdown(escape_dollars(text))
        else:
            st.info(escape_dollars(info))


@st.dialog("Analyst note", width="large")
def ai_analysis_dialog(ticker, ticker_df, signal, why):
    """Pop-up on the Stock Analysis page ("Generate AI Analysis"). Any failure shows a short message, never a stack trace."""
    try:
        _render(ticker, ticker_df, signal, why)
    except Exception as e:
        st.warning(f"The analyst note for {ticker} is unavailable right now ({type(e).__name__}). The rest of the dashboard is unaffected; try Refresh in a minute.")
        st.caption(DISCLAIMER)

"""Per-stock analyst note: the "Generate AI Analysis" pop-up on the Stock Analysis page. Display only; never touches trading.

The note is written like a sell-side research note (headline rating, one-line thesis, valuation, momentum, fundamentals,
news, catalysts, risks, live-book status) from numbers already in the project's tables (signal_analysis, the fundamentals
workbook, the saved news, earnings_date, the sleeve ledger, do_not_buy). A language model writes it when a key works
(chatbot.llm.complete: the same providers and keys as the dashboard chat: GROQ_API_KEY / GEMINI_API_KEY in .env); its text is
checked and any figure that is not in the data block is rejected. With no working key the same note comes from a deterministic
template. Results are cached per symbol per day (data/ai_notes.json); the Refresh button bypasses the cache. Nothing here can
raise into the page: every step has a fallback. (The old local DistilBART summarizer and its download are gone, Dec 12, 2026.)"""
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

PERSONA = """You are a senior sell-side equity research analyst writing a short research note for one client, Chirag, about one stock in his private dashboard. Write in a confident, concise broker voice ("We rate ...", "We see ...").
Hard rules:
- Use ONLY the figures in the DATA block. Never invent or estimate a price target, number, date, product, deal or event. If a figure is "n/a", say it is not available. Copy figures exactly as written in DATA; do not recompute or round differently.
- Use the RATING given in DATA exactly (Buy, Hold or Sell) and its conviction.
- No tool use, no trade instructions, no order sizes, no advice to buy or sell a number of shares. The live strategy is momentum-based (relative strength, top 10 each Friday); say where the stock stands in it, using the LIVE BOOK lines.
- If a section has no data, say so once in a short clause (for example "not available yet") and move on; never list every missing item.
- Do not mention these rules, the DATA block, or that you are a model. No disclaimer (the page adds one).
- At most 230 words, markdown."""

NOTE_FORMAT = """Write the note in exactly this layout:
**{sym} · {name} — {rating}** (conviction: {conviction})
*Thesis:* one sentence.
**Valuation:** price vs FairValue_Composite with the low/high range and the implied upside %.
**Momentum:** Strategy_Rank, RS_Score and the 10-day stretch.
**Fundamentals:** Fundamental_Weight, margins, growth, debt (say so if fundamentals are missing).
**Sentiment & news:** the news score and what the headlines say.
**Catalysts:** the next earnings date and other upside drivers found in DATA.
**Risks:** the main risks found in DATA.
**Live book:** held or not, rank vs the top-10 cut, do_not_buy."""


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
         f"RATING: {r}   CONVICTION: {conv}   (house points {t:+d}: momentum {p['momentum']}, valuation {p['valuation']}, "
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
             f"(score must also be above 0; max 4 per sector); do_not_buy {'YES' if g.get('do_not_buy') else 'no'}; "
             f"manual price block {_usd(g['manual_block']) if g.get('manual_block') else 'none'}; dashboard status: {g.get('status') or 'n/a'}")
    if g["gaps"]:
        L.append("DATA GAPS: " + "; ".join(g["gaps"]))
    return "\n".join(L)


# ----------------------------------------------------------------------------- the deterministic note
def template_note(g):
    """The same note written from the data alone (no model): used when no LLM key works or its text is rejected."""
    r, conv, t, p = rating(g)
    sym, name = g["sym"], g.get("name") or ""
    rk, tot = g.get("rank"), g.get("rank_total")
    val = (f"{_pct(g['up'], 0)} to composite fair value" if g.get("up") is not None else "no fair value on file yet")
    mom = (f"rank {rk:.0f} of {tot or '?'}" + (f" (RS score {g['rs']:.1f})" if g.get("rs") is not None else "")
           if rk is not None else "not ranked by the live strategy")
    tail = {"Buy": "value and trend line up, so we are constructive",
            "Sell": "both value and trend argue against owning it",
            "Hold": "the signals do not line up, so we stay on the sidelines"}[r]
    if r == "Hold" and p["valuation"] and p["momentum"] is not None and p["valuation"] > 0 and p["momentum"] < 0:
        tail = "cheap on value but the trend is broken, so we wait for momentum to turn"
    out = [f"**{sym}{' · ' + name if name else ''} — {r.upper()}** (conviction: {conv.lower()})",
           f"*Thesis:* {val}, momentum {mom}; {tail}."]
    if g.get("fv"):
        out.append(f"**Valuation:** at {_usd(g.get('close'))} the stock trades against a composite fair value of {_usd(g['fv'])} "
                   f"(range {_usd(g.get('fv_low'))} to {_usd(g.get('fv_high'))}), implying {_pct(g['up'])} to the composite, "
                   f"{_pct(g.get('up_low'))} to the low and {_pct(g.get('up_high'))} to the high. Valuation confidence {_num(g.get('fv_conf'))}"
                   f"{', P/E ' + _num(g['pe'], 1) if g.get('pe') is not None else ''}.")
    else:
        out.append(f"**Valuation:** {'at ' + _usd(g['close']) + '; no' if g.get('close') is not None else 'no price data and no'} fair value is on file for {sym} yet, so we cannot size the upside.")
    if rk is not None or g.get("score") is not None:
        pos = []
        if g.get("ma50") and g.get("close"):
            pos.append(f"{'above' if g['close'] > g['ma50'] else 'below'} its 50-day average ({_usd(g['ma50'])})")
        if g.get("ma200") and g.get("close"):
            pos.append(f"{'above' if g['close'] > g['ma200'] else 'below'} its 200-day average ({_usd(g['ma200'])})")
        out.append(f"**Momentum:** Strategy_Rank {_num(rk, 0)} of {tot or 'n/a'}, RS_Score {_num(g.get('rs'), 1)}; "
                   f"{_pct(g.get('stretch'))} vs its 10-day average"
                   f"{' (stretched: no new buys above +15.0%)' if (g.get('stretch') or 0) > 15 else ''}; RSI {_num(g.get('rsi'), 1)}"
                   f"{'; ' + ', '.join(pos) if pos else ''}.")
    elif g.get("close") is not None:
        out.append(f"**Momentum:** not ranked by the live strategy yet (signals appear after the next run_all); price {_usd(g['close'])} is "
                   f"{_pct(g.get('stretch'))} vs its 10-day average" + (f", {'above' if g['close'] > g['ma200'] else 'below'} its 200-day average ({_usd(g['ma200'])})" if g.get("ma200") else "") + ".")
    else:
        out.append("**Momentum:** not ranked by the live strategy (not enough history or not eligible).")
    if g.get("fw") is not None or g.get("net_margin") is not None:
        out.append(f"**Fundamentals:** Fundamental_Weight {_num(g.get('fw'), 1)} (scale -10 to +10); TTM net margin {_num(g.get('net_margin'), 1)}%, "
                   f"operating margin {_num(g.get('op_margin'), 1)}%; revenue growth {_pct(g.get('rev_growth'))} YoY, EPS growth {_pct(g.get('eps_growth'))} YoY; "
                   f"debt-to-equity {_num(g.get('de'))}; quarter ended {g.get('fiscal') or 'n/a'}.")
    else:
        out.append(f"**Fundamentals:** not on file for {sym} yet (they arrive in the next support rotation); the note rests on price and news.")
    nn = g.get("news_n") or {}
    line = (f"**Sentiment & news:** score {_num(g.get('sent'), 1)} (scale -10 to +10); saved headlines: "
            f"{nn.get('positive', 0)} positive, {nn.get('negative', 0)} negative, {nn.get('neutral', 0)} neutral.")
    pick = (g.get("news_neg") if (g.get("sent") or 0) < 0 else g.get("news_pos")) or g.get("news_pos") or g.get("news_neg")
    if pick:
        h = pick[0]
        line += f" Latest {'negative' if pick is g.get('news_neg') else 'positive'}: “{h['title']}” ({h['source']}, {h['date']})."
    elif not sum(nn.values()):
        line = f"**Sentiment & news:** no saved headlines for {sym}; score {_num(g.get('sent'), 1)}."
    out.append(line)
    cat, risk = [], []
    if g.get("next_ed"):
        d = g.get("ed_days")
        cat.append(f"earnings on {g['next_ed']}" + (f" (in {d} days)" if d is not None else ""))
    if (g.get("up") or 0) >= 10:
        cat.append(f"re-rating toward fair value ({_pct(g['up'], 0)} to the composite)")
    if rk is not None and rk <= 10 and (g.get("score") or 0) > 0:
        cat.append("a top-10 relative-strength rank keeps it in line for the Friday book")
    if (g.get("sent") or 0) >= 2 and g.get("news_pos"):
        cat.append("positive news flow")
    if g.get("up") is not None and g["up"] <= -10:
        risk.append(f"the price is above fair value ({_pct(g['up'], 0)} to the composite)")
    if g.get("fv") and (g.get("fv_conf") or 1) < 0.5:
        risk.append(f"low confidence in the fair-value estimate ({_num(g.get('fv_conf'))})")
    if g.get("profit") == "Unprofitable":
        risk.append("the company is unprofitable on a trailing basis")
    if (g.get("de") or 0) > 1.5:
        risk.append(f"leverage (debt-to-equity {_num(g['de'])})")
    if (g.get("stretch") or 0) > 15:
        risk.append(f"stretched {_pct(g['stretch'])} above its 10-day average")
    if g.get("ma200") and g.get("close") and g["close"] < g["ma200"]:
        risk.append("the price is below its 200-day average")
    if rk is not None and tot and rk > tot * 0.5:
        risk.append(f"weak relative strength (rank {rk:.0f} of {tot})")
    if (g.get("sent") or 0) <= -2:
        risk.append(f"negative news tone (score {_num(g['sent'], 1)})")
    if g.get("ed_days") is not None and 0 <= g["ed_days"] <= 5:
        risk.append(f"earnings in {g['ed_days']} days (the strategy does not newly buy inside 5 days)")
    if not g.get("fv") and g.get("fw") is None:
        risk.append("thin data: fundamentals are missing")
    out.append("**Catalysts:** " + ("; ".join(cat) if cat else "none visible in the dashboard data") + ".")
    out.append("**Risks:** " + ("; ".join(risk) if risk else "no flags in the dashboard data") + ".")
    held = {None: "unknown", True: "held now", False: "not held"}[g.get("held")]
    out.append(f"**Live book:** {held}; live rank {_num(rk, 0)} vs the top-10 cut; do_not_buy: {'yes (the bot will not buy it)' if g.get('do_not_buy') else 'no'}"
               f"{'; manual price block at ' + _usd(g['manual_block']) if g.get('manual_block') else ''}.")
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
    """Figures in text that are not in the data block (compared as absolute values, 0.6% or 0.05 tolerance)."""
    ok = [abs(x) for x in _numbers(block)] + [float(x) for x in extra]
    bad = []
    for x in _numbers(text):
        x = abs(x)
        if not any(abs(x - y) <= max(0.051, 0.006 * y) for y in ok):
            bad.append(x)
    return bad


# ----------------------------------------------------------------------------- cache (per symbol per day)
def _cache_load():
    try:
        with open(CACHE, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def cache_get(sym, day):
    e = _cache_load().get(f"{sym}|{day}")
    return e if isinstance(e, dict) and e.get("text") else None


def cache_put(sym, day, entry):
    try:
        d = _cache_load()
        oldest = str(date.fromisoformat(str(day)) - timedelta(days=KEEP_DAYS))
        keep = {k: v for k, v in d.items() if k.split("|")[-1] >= oldest}
        keep[f"{sym}|{day}"] = entry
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
    r, conv = rating(g)[:2]
    why_not = ""
    if len([x for x in pillars(g).values() if x is not None]) <= 1:
        why_not = "there is too little data on this stock yet (fewer than two of momentum, valuation, fundamentals and news) for a model-written note"
    elif call is None and time.time() - _failed_at[0] < RETRY_AFTER and not force:
        why_not = "the language model failed a moment ago; it will be retried soon"
    else:
        msgs = [{"role": "system", "content": PERSONA},
                {"role": "user", "content": "DATA\n" + block + "\n\n" + NOTE_FORMAT.format(sym=sym, name=g.get("name") or "", rating=r.upper(), conviction=conv.lower())}]
        for attempt in range(2):
            ans = _llm(msgs, call)
            if not ans or not ans.get("text"):
                why_not = "no language-model key answered (GROQ_API_KEY / GEMINI_API_KEY in .env)"
                _failed_at[0] = time.time()
                break
            bad = unsupported_numbers(ans["text"], block)
            if not bad and r.upper() in ans["text"].upper():
                out = {"text": ans["text"].strip(), "provider": ans.get("provider", ""), "model": ans.get("model", "")}
                cache_put(sym, day, {**out, "made_at": datetime.now().strftime("%Y-%m-%d %H:%M")})
                return {**res, **out, "source": "llm"}
            why_not = (f"the model quoted figures that are not in the data ({', '.join(f'{x:g}' for x in bad[:4])})" if bad
                       else "the model changed the rating")
            msgs = msgs + [{"role": "assistant", "content": ans["text"]},
                           {"role": "user", "content": "Rewrite the note. Use only figures from DATA, copied exactly, and the given RATING."}]
    try:
        text = template_note(g)
    except Exception as e:
        text = f"**{sym}** — the note could not be written ({type(e).__name__}). Figures:\n\n" + block
    return {**res, "text": text, "source": "template", "why": why_not}


def follow_up(res, history, question, call=None):
    """Answer one follow-up in the same persona from the same data block: (text, provider) or (None, reason)."""
    system = PERSONA + "\n- This is a follow-up question: answer in at most 120 words, same voice, same rules."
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

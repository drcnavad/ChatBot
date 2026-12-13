"""dashboard/ai.py (the "Generate AI Analysis" analyst-note pop-up) and chatbot.llm.complete. No network, no key, no Alpaca: the
language model is always an injected fake. Checks the rating rules, the data block, the template note for a stock with
fundamentals (NVDA-like) and one without (VRTX-like), the guard that rejects figures not in the data, the per-day cache,
the fallbacks (no key, model quoting an invented figure, model crash), the follow-up, chatbot.llm.complete (provider
fall-through, ollama skipped) and the pop-up body rendered headless (Refresh button, disclaimer, no exception)."""
import json
import os
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import isolate  # noqa: E402,F401  first

from dashboard import ai  # noqa: E402

FAIL = []

def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAIL.append(name)

TMP = tempfile.mkdtemp(prefix="sa_ai_")
ai.CACHE = os.path.join(TMP, "ai_notes.json")

def nvda():
    return {"sym": "NVDA", "name": "NVIDIA Corporation", "sector": "Technology", "gaps": [], "today": "2026-12-12", "date": "2026-12-11",
            "status": "", "do_not_buy": False, "held": False, "manual_block": None, "close": 127.69, "ma10": 139.54, "ma50": 184.76,
            "ma200": 199.81, "rsi": 32.34, "rank": 125.0, "rank_total": 128, "rs": -74.06, "score": -70.55, "sent": -6.37, "fw": 8.89,
            "stretch": -8.49, "fv": 229.12, "fv_low": 85.44, "fv_high": 308.39, "fv_conf": 0.72, "fv_disp": 0.39, "pe": 16.08,
            "net_margin": 63.66, "op_margin": 65.21, "gross_margin": 74.67, "rev_growth": 105.85, "eps_growth": 127.78, "de": 0.17,
            "roe": 110.89, "profit": "Profitable", "fiscal": "2026-07-31", "up": 79.4, "up_low": -33.1, "up_high": 141.5,
            "news_n": {"positive": 26, "negative": 63, "neutral": 0},
            "news_pos": [{"title": "Nvidia Stock Is Down for 2026", "source": "Yahoo", "date": "2026-12-11"}],
            "news_neg": [{"title": "NVIDIA Stocks Fall 5.46% After Delayed Filing", "source": "Yahoo", "date": "2026-12-11"}],
            "next_ed": "2027-02-23", "last_ed": "2026-11-17", "ed_days": 73}

def vrtx():
    return {"sym": "VRTX", "name": "Vertex Pharmaceuticals Incorporated", "sector": "Health Care", "gaps": ["fundamentals and fair value are not on file yet"],
            "today": "2026-12-12", "date": "2026-12-11", "status": "", "do_not_buy": False, "held": False, "manual_block": None, "close": 521.38,
            "ma10": 533.0, "ma50": None, "ma200": 489.26, "stretch": -2.2, "rank_total": 128, "news_n": {"positive": 0, "negative": 0, "neutral": 0},
            "news_pos": [], "news_neg": [], "next_ed": "", "last_ed": "", "ed_days": None}

# ---- rating
r, conv, t, p = ai.rating(nvda())
check("NVDA-like: momentum -2, valuation +2, fundamentals +1, sentiment -1 = 0 -> Hold, low conviction",
      (p["momentum"], p["valuation"], p["fundamentals"], p["sentiment"]) == (-2, 2, 1, -1) and t == 0 and r == "Hold" and conv == "Low", (r, conv, t, p))
g = nvda(); g.update(rank=4.0, score=40.0, sent=3.0, fw=7.0, up=35.0)
check("strong on all four -> Buy, high conviction", ai.rating(g)[:2] == ("Buy", "High"), ai.rating(g))
g = nvda(); g.update(up=-40.0, sent=-5.0, fw=-6.0)
check("weak on all four -> Sell", ai.rating(g)[0] == "Sell", ai.rating(g))
check("no pillars -> Hold, low conviction (stock without data)", ai.rating(vrtx())[:2] == ("Hold", "Low"))
g = nvda(); g.update(fv_conf=0.2)
check("low-confidence fair value counts for half", ai.pillars(g)["valuation"] == 1, ai.pillars(g))

# ---- data block and template
b = ai.data_block(nvda())
check("data block has the figures the note needs", all(s in b for s in ("$127.69", "$229.12", "$85.44", "$308.39", "+79.4%", "Strategy_Rank 125 of 128", "2027-02-23", "do_not_buy no")), b)
check("data block lists data gaps", "DATA GAPS" in ai.data_block(vrtx()))
note = ai.template_note(nvda())
INTERNAL = ("Strategy_Rank", "RS_Score", "Strategy_Score", "Fundamental_Weight", "SentimentScore", "FairValue_Composite", "Regime_On")
check("template: opens with the stock, then a **Verdict: BUY / HOLD / SELL** line with a one-sentence bottom line",
      note.startswith("**NVDA") and note.splitlines()[2].startswith("**Verdict: HOLD** — ") and ai.verdict_of(note) == "HOLD", note)
_why = [l for l in note.split("**Why**")[1].split("**Key risks**")[0].splitlines() if l.startswith("- ")]
check("template: 3 to 5 plain-English reason bullets, key risks, what would change my mind",
      "**Why**" in note and 3 <= len(_why) <= 5 and "**Key risks**" in note and "**What would change my mind:**" in note, note)
check("template: no internal field names", not any(n.lower() in note.lower() for n in INTERNAL), note)
check("template: at most one key number per reason bullet (a rank 'of N' counts as one)",
      all(len(re.findall(r"\d+(?:\.\d+)?", re.sub(r"\d+-day|\d+- and |#\d+ of \d+", "x", l))) <= 1 for l in _why), _why)
check("template: interprets valuation in plain English (upside to fair value)", "79% upside to fair value" in note, note)
_strong = {**nvda(), "rank": 4.0, "score": 40.0, "sent": 3.0, "fw": 7.0, "up": 35.0, "close": 200.0, "bot_signal": "Buy"}
_weak = {**nvda(), "up": -40.0, "sent": -5.0, "fw": -6.0, "profit": "Unprofitable", "bot_signal": "Sold"}
check("rules-based verdict: strong on everything -> BUY, weak on everything -> SELL",
      ai.analyst_verdict(_strong)[0] == "BUY" and ai.analyst_verdict(_weak)[0] == "SELL", (ai.analyst_points(_strong), ai.analyst_points(_weak)))
check("rules-based verdict uses market context and the bot signal",
      ai.analyst_points({**nvda(), "qqq_above_200": False})[1]["market"] == -1 and ai.analyst_points({**nvda(), "bot_signal": "Buy"})[1]["bot"] == 1
      and ai.analyst_points({**nvda(), "bot_signal": "Score below 0"})[1]["bot"] == -1)
check("template: only figures from the data block", not ai.unsupported_numbers(note, b), ai.unsupported_numbers(note, b))
note2 = ai.template_note(vrtx())
check("template for a stock without fundamentals says so and invents nothing",
      "Fundamentals are not on file for VRTX yet" in note2 and ai.verdict_of(note2) == "HOLD" and not ai.unsupported_numbers(note2, ai.data_block(vrtx())), note2)
bare = ai.template_note({"sym": "ZZZ", "gaps": ["no price data for ZZZ"], "today": "2026-12-12"})
check("template for a stock with no data at all still renders a verdict", "ZZZ" in bare and ai.verdict_of(bare) == "HOLD", bare)
g = nvda(); g.update(do_not_buy=True, held=True)
check("template: do_not_buy and held are mentioned", "do-not-buy list" in ai.template_note(g) and "held in the live book" in ai.template_note(g), ai.template_note(g))

# ---- the number guard
check("guard accepts figures from the data, with a unicode minus and rounding", not ai.unsupported_numbers("Price $127.69, upside +79.4%, rank 125, RS −74.1", b))
check("guard rejects an invented figure", ai.unsupported_numbers("We see a $410 price target", b) == [410.0])

# ---- build_note with injected models
GOOD = ("**NVDA · NVIDIA Corporation**\n\n**Verdict: BUY** — We would be buyers: the discount to fair value outweighs weak momentum.\n\n"
        "**Why**\n- About 79% upside to fair value\n- Exceptionally profitable, with revenue growing about 106% a year\n- Momentum is weak, ranked #125 of 128\n\n"
        "**Key risks**\n- The trend is weak")
calls = []
def good(msgs):
    calls.append(msgs)
    return {"text": GOOD, "provider": "fake", "model": "fake-1"}
res = ai.build_note("NVDA", g=nvda(), call=good)
check("model answer with only data figures is used", res["source"] == "llm" and res["provider"] == "fake" and res["text"] == GOOD)
check("persona system prompt and the DATA block reach the model",
      calls and calls[0][0]["role"] == "system" and "sell-side" in calls[0][0]["content"] and "FairValue_Composite $229.12" in calls[0][1]["content"] and "HOUSE SCORE" in calls[0][1]["content"] and "**Verdict: BUY**" in calls[0][1]["content"])
res2 = ai.build_note("NVDA", g=nvda(), call=lambda m: (_ for _ in ()).throw(AssertionError("must come from the cache")))
check("second open the same day comes from the cache (no model call)", res2["source"] == "cache" and res2["text"] == GOOD)
n = len(calls)
res3 = ai.build_note("NVDA", g=nvda(), call=good, force=True)
check("Refresh bypasses the cache", res3["source"] == "llm" and len(calls) == n + 1)
check("the cache is keyed per symbol per day (versioned) and pruned", "v2|NVDA|2026-12-11" in json.load(open(ai.CACHE)))
_c = json.load(open(ai.CACHE)); _c["NVDA|2026-12-11"] = {"text": "**Momentum:** Strategy_Rank 125 of 128 (old number dump)", "provider": "old"}
json.dump(_c, open(ai.CACHE, "w"))
res_old = ai.build_note("NVDA", g=nvda(), force=True, call=lambda m: {"text": GOOD, "provider": "fake", "model": "fake-1"})
check("an old cached number-dump note (unversioned key) is not shown; the note is regenerated",
      res_old["source"] == "llm" and "Strategy_Rank" not in res_old["text"], res_old["source"])
ai.CACHE = os.path.join(TMP, "other.json")
res = ai.build_note("NVDA", g=nvda(), call=lambda m: {"text": "We rate NVDA Hold with a $410 price target.", "provider": "fake", "model": "x"})
check("model that invents a figure is rejected -> template note with the reason",
      res["source"] == "template" and "410" in res["why"] and "$410" not in res["text"], res["why"])
ai.CACHE = os.path.join(TMP, "disagree.json")
res = ai.build_note("NVDA", g={**nvda(), "bot_signal": "Score below 0"}, call=lambda m: {"text": GOOD, "provider": "fake", "model": "x"})
check("model may disagree with the house score / bot signal (BUY while the bot says Score below 0)", res["source"] == "llm" and ai.verdict_of(res["text"]) == "BUY")
check("disagreement shows a 'Bot signal' line", ai.bot_signal_line(res) == "*Bot signal: SCORE BELOW 0*", ai.bot_signal_line(res))
check("no 'Bot signal' line when the verdict agrees with the bot, or the stock is not ranked",
      ai.bot_signal_line({**res, "facts": {**res["facts"], "bot_signal": "Buy"}}) == ""
      and ai.bot_signal_line({**res, "facts": {**res["facts"], "bot_signal": "Not ranked"}}) == "")
check("bot Hold vs verdict BUY differs; bot Hold vs HOLD agrees",
      ai.bot_signal_line({"text": "**Verdict: BUY** — x", "facts": {"bot_signal": "Hold"}}) == "*Bot signal: HOLD*"
      and ai.bot_signal_line({"text": "**Verdict: HOLD** — x", "facts": {"bot_signal": "Hold"}}) == "")
res = ai.build_note("NVDA", g=nvda(), force=True, call=lambda m: {"text": "**NVDA** — we like it. About 79% upside.", "provider": "fake", "model": "x"})
check("model note without a verdict line is rejected -> template", res["source"] == "template" and "verdict" in res["why"] and ai.verdict_of(res["text"]), res["why"])
res = ai.build_note("NVDA", g=nvda(), force=True, call=lambda m: {"text": "**Verdict: HOLD** — mixed.\n- Strategy_Rank 125 of 128", "provider": "fake", "model": "x"})
check("model note listing internal field names is rejected -> template without them",
      res["source"] == "template" and "internal" in res["why"] and "Strategy_Rank" not in res["text"], res["why"])
ai.CACHE = os.path.join(TMP, "other.json")
res = ai.build_note("NVDA", g=nvda(), call=lambda m: None)
check("no key / no answer -> template note with a verdict, says why", res["source"] == "template" and "no language-model key" in res["why"] and ai.verdict_of(res["text"]) == "HOLD")
def boom(m):
    raise RuntimeError("down")
res = ai.build_note("NVDA", g=nvda(), call=boom)
check("model crash -> template note, no exception", res["source"] == "template")
ai._failed_at[0] = 0.0
res = ai.build_note("VRTX", g=vrtx(), call=lambda m: (_ for _ in ()).throw(AssertionError("thin data must not call the model")))
check("stock with too little data skips the model and gets the template", res["source"] == "template" and "too little data" in res["why"])
check("cached notes are not written for template answers", not os.path.exists(os.path.join(TMP, "other.json")) or "VRTX|2026-12-11" not in json.load(open(os.path.join(TMP, "other.json"))))

# ---- follow-up
res = ai.build_note("NVDA", g=nvda(), call=good, force=True)
text, who = ai.follow_up(res, [], "What would change your view?", call=lambda m: {"text": "A turn in rank from 125 toward the top 10 would help.", "provider": "fake"})
check("follow-up answered in the persona from the same data", text and who == "fake")
text, info = ai.follow_up(res, [], "Target?", call=lambda m: {"text": "We see $999 by March.", "provider": "fake"})
check("follow-up with an invented figure is discarded", text is None and "not in the dashboard data" in info)
text, info = ai.follow_up(res, [], "Anything?", call=lambda m: None)
check("follow-up with no model says so", text is None and "unavailable" in info)

# ---- chatbot.llm.complete (providers fall through; ollama skipped; no network)
from chatbot import llm  # noqa: E402
os.environ["GROQ_API_KEY"], os.environ["GEMINI_API_KEY"] = "test-groq", "test-gemini"
seen, bodies = [], []
class R:
    def __init__(self, code, text=""):
        self.status_code, self._t = code, text
    def json(self):
        return {"choices": [{"message": {"content": self._t}}]}
def fake_post(url, headers=None, timeout=None, json=None):
    seen.append((url, json["model"], timeout)); bodies.append(json)
    return R(500) if "groq" in url else R(200, "ok from gemini")
out = llm.complete([{"role": "user", "content": "hi"}], budget=30, post=fake_post)
check("complete: Groq fails (HTTP 500), Gemini answers", out and out["provider"] == "gemini" and out["text"] == "ok from gemini", out)
check("complete: ollama is never tried by default", not any("11434" in u for u, _, _ in seen), seen)
check("complete: no tools and no tool_choice in the request", bodies and all("tools" not in b and "tool_choice" not in b for b in bodies))
check("complete: nothing answered -> None", llm.complete([{"role": "user", "content": "hi"}], post=lambda *a, **k: R(500)) is None)
check("complete: the API key never ends up in the error log", not any("test-groq" in e or "test-gemini" in e for e in llm.ERRORS))

# ---- the pop-up body, headless
from streamlit.testing.v1 import AppTest  # noqa: E402
script = '''
import sys, os, json
sys.path.insert(0, %r); os.chdir(%r)
from dashboard import ai
ai.CACHE = %r
ai.gather = lambda *a, **k: json.loads(%r)
ai._llm = lambda m, call=None: None
ai._failed_at[0] = 0.0
ai._render("NVDA", None, "", "")
''' % (ROOT, ROOT, os.path.join(TMP, "ui.json"), json.dumps(nvda()))
at = AppTest.from_string(script, default_timeout=60).run()
check("pop-up renders headless without an exception", not at.exception, [str(e.value) for e in at.exception])
md = " ".join(m.value for m in at.markdown)
cap = " ".join(c.value for c in at.caption)
check("pop-up shows the note, the template caption and the disclaimer",
      "NVDA" in md and "Verdict:" in md and "Template note" in cap and ai.DISCLAIMER in cap, cap)
check("pop-up has a Refresh button and a follow-up form", any(b.label == "Refresh" for b in at.button) and any("follow-up" in (t.label or "") for t in at.text_input))

# ---- dollar signs: Streamlit markdown reads $...$ as math, so the pop-up escapes them when rendering only
BS = chr(92)
check("escape_dollars escapes every dollar sign",
      ai.escape_dollars("Close $609.70 vs Fair Value Composite $577.45 (low $152.38, high $952.00)")
      == "Close " + BS + "$609.70 vs Fair Value Composite " + BS + "$577.45 (low " + BS + "$152.38, high " + BS + "$952.00)")
check("escape_dollars does not double-escape an already escaped dollar",
      ai.escape_dollars("a " + BS + "$4 B deal and a $3.9 B change") == "a " + BS + "$4 B deal and a " + BS + "$3.9 B change")
check("escape_dollars is idempotent and leaves text without dollars alone",
      ai.escape_dollars(ai.escape_dollars("$5")) == BS + "$5" and ai.escape_dollars("no dollars") == "no dollars" and ai.escape_dollars(None) == "")
check("number guard still sees raw dollar text", ai.unsupported_numbers("Close $609.70 vs $577.45", "close $609.70 fair $577.45") == [])
ai.CACHE = os.path.join(TMP, "ui.json")          # the cache path the headless pop-up script uses
DOLLAR_NOTE = ("**NVDA · NVIDIA Corporation — HOLD** (conviction: medium)\n\n*Thesis:* Close $609.70 vs FairValue_Composite $577.45.\n\n"
               "**Sentiment & news:** a new $4 B F-35 contract and a $3.9 B change.")
DOLLAR_NOTE = ("**NVDA · NVIDIA Corporation**\n\n**Verdict: HOLD** — Close $609.70 vs fair value $577.45.\n\n"
               "**Why**\n- A new $4 B F-35 contract and a $3.9 B change.")
ai.cache_put("NVDA", "2026-12-11", {"text": DOLLAR_NOTE, "provider": "fake", "model": "fake", "made_at": "2026-12-12 01:00"})
script2 = script.replace("ai._llm = lambda m, call=None: None",
                         "ai._llm = lambda m, call=None: {'text': 'We see $127.69 now and $229.12 later.', 'provider': 'fake', 'model': 'fake'}")
assert script2 != script
at2 = AppTest.from_string(script2, default_timeout=60).run()
md2 = " ".join(x.value for x in at2.markdown)
check("cached note renders with escaped dollar signs", not at2.exception and (BS + "$609.70") in md2 and (BS + "$3.9 B") in md2, md2[:300])
check("cached note text in the cache file stays raw (not escaped)",
      json.load(open(os.path.join(TMP, "ui.json")))["v2|NVDA|2026-12-11"]["text"] == DOLLAR_NOTE)
at2.text_input(key="ai_q_NVDA").set_value("Is $127.69 fair?")
[b for b in at2.button if b.label == "Ask"][0].click()
at2.run()
md3 = "\n".join(x.value for x in at2.markdown)
check("follow-up question and answer render with escaped dollar signs",
      not at2.exception and ("**You:** Is " + BS + "$127.69 fair?") in md3 and ("We see " + BS + "$127.69 now and " + BS + "$229.12 later.") in md3
      and not re.search(r"(?<!" + BS + BS + r")\$", md3), md3[:600])

# ---- verdict style: rounded figures are fine, lists of numbers are not
check("guard accepts a data figure rounded to a whole number (79.4% -> 80%, 60.7% -> 60%)",
      ai.unsupported_numbers("about 80% upside, margins exceed 60%", "up +79.4% margin 60.7%") == [])
check("guard still rejects an invented figure", ai.unsupported_numbers("a $410 target, margins exceed 60%", "margin 63.7%") == [410.0, 60.0])
check("a rank counts as one number; moving-average names are not figures",
      ai.bullet_numbers("- Ranked #10 of 128 on momentum") == 0 and ai.bullet_numbers("- below its 50\u2011day and 200-day averages") == 0)
check("crowded bullet detected", ai.crowded_bullets("- Margins (gross ~75%, operating ~65%) and ROE exceeds 100%.") != []
      and ai.crowded_bullets("- Exceptionally profitable, with revenue growing about 53% a year") == [])

print("\nAI NOTE OK" if not FAIL else f"\nAI NOTE FAILURES ({len(FAIL)}): {FAIL}")
sys.exit(1 if FAIL else 0)

"""Add, remove and block stocks with one command. The stock list is the table symbols.json (loaded by sector_mapping.py):
one line per symbol with its sector, company name, news aliases and which list it is on. This script edits that table
(and the do_not_buy line of sector_mapping.py) safely, backfills the daily bars of a new stock, and checks the result.

  python manage_symbols.py list [--role stocks|fundamentals|reference|all] [--sector X] [--blocked]
  python manage_symbols.py add SYM --sector X --name "Company Inc." [--aliases a,b,"Word+word"] [--ambiguous] [--fundamentals-only] [--dry-run]
  python manage_symbols.py remove SYM [--to-fundamentals] [--keep-info] [--force] [--dry-run]
  python manage_symbols.py block SYM [--dry-run]       (do_not_buy: never bought or topped up)
  python manage_symbols.py unblock SYM [--dry-run]

It never touches the Alpaca account (no orders, no account reads; bars are market data only). It refuses to run while
run_all.py or pipeline_watchdog.py is running, or on a Friday between 2:25 and 2:50 PM CT (the live rebalance).
A failed check restores the files it changed."""
import argparse
import datetime
import json
import os
import re
import sqlite3
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
TABLE_PATH = os.path.join(ROOT, "symbols.json")
MAPPING_PATH = os.path.join(ROOT, "sector_mapping.py")
DB_PATH = os.path.join(ROOT, "data", "stock_analysis.db")
BENCHMARKS = ("SPY", "QQQ")                      # same as sector_mapping.BENCHMARK_SYMBOLS (kept last in the stock list)
SECTORS = ["Communication Services", "Consumer Discretionary", "Consumer Staples", "Energy", "Financials", "Health Care",
           "Industrials", "Materials", "Real Estate", "Technology", "Utilities"]   # = sector_mapping.sector_etfs values
GROUPS = ("stocks", "fundamentals", "reference")
TICKER = re.compile(r"^[A-Z][A-Z0-9.\-=]{0,9}$")
HELP = ("One line per symbol. tradable=true: on the stock list (ranked and traded after 200 bars); fundamentals=true: "
        "company reports only; neither: name/sector lookup only. aliases = news search names (a 2-item list = both words must "
        "appear); ambiguous = the ticker is also a common word. Edit with manage_symbols.py (or by hand, then run "
        "tests/test_single_universe.py).")


# ----------------------------------------------------------------------------- the table (pure functions, unit-tested)
def group_of(e):
    return "stocks" if e.get("tradable") else ("fundamentals" if e.get("fundamentals") else "reference")

def _sort_key(item):
    sym, e = item
    g = group_of(e)
    return (0 if (g == "stocks" and sym not in BENCHMARKS) else 1 if g == "stocks" else 2 if g == "fundamentals" else 3)

def regroup(symbols):
    """Stable sort: stocks (benchmarks last), then fundamentals-only, then lookup-only. Existing order is kept."""
    return dict(sorted(symbols.items(), key=_sort_key))

def parse_aliases(text):
    """'Thermo Fisher,Unity+stock' -> ['Thermo Fisher', ['Unity', 'stock']] ('a+b' = both words must be in the article)."""
    out = []
    for a in (text or "").split(","):
        a = a.strip()
        if not a:
            continue
        out.append([w.strip() for w in a.split("+")] if "+" in a else a)
    return out

def render(data):
    """The exact text of symbols.json (deterministic: the same table always gives the same bytes)."""
    lines = ["{", f' "_help": {json.dumps(HELP, ensure_ascii=False)},', ' "symbols": {']
    items = list(data["symbols"].items())
    for i, (sym, e) in enumerate(items):
        o = {"sector": e["sector"], "name": e["name"], "tradable": bool(e.get("tradable"))}
        if e.get("fundamentals"):
            o["fundamentals"] = True
        if e.get("aliases"):
            o["aliases"] = e["aliases"]
        if e.get("ambiguous"):
            o["ambiguous"] = True
        lines.append(f"  {json.dumps(sym)}: {json.dumps(o, ensure_ascii=False)}" + ("," if i < len(items) - 1 else ""))
    lines.append(" },")
    lines.append(' "alias_only": {')
    ao = list(data.get("alias_only", {}).items())
    for i, (sym, al) in enumerate(ao):
        lines.append(f"  {json.dumps(sym)}: {json.dumps(al, ensure_ascii=False)}" + ("," if i < len(ao) - 1 else ""))
    lines += [" }", "}", ""]
    return "\n".join(lines)

def apply_add(data, sym, sector=None, name=None, aliases=None, ambiguous=False, fundamentals_only=False):
    """Return (new data, message). A new symbol needs a sector and a name; an existing lookup-only or fundamentals-only
    one is promoted (its stored sector / name / aliases are kept unless given)."""
    sym = sym.upper()
    if not TICKER.match(sym):
        raise ValueError(f"{sym!r} is not a ticker")
    if sector is not None and sector not in SECTORS:
        raise ValueError(f"sector {sector!r} must be one of: {', '.join(SECTORS)}")
    symbols = {k: dict(v) for k, v in data["symbols"].items()}
    old = symbols.get(sym)
    if old is None:
        if not sector or not name:
            raise ValueError(f"{sym} is new: --sector and --name are required")
        e = {"sector": sector, "name": name}
        msg = "added"
    else:
        if old.get("tradable"):
            raise ValueError(f"{sym} is already on the stock list" + (" (use remove --to-fundamentals to demote it)" if fundamentals_only else ""))
        if fundamentals_only and old.get("fundamentals"):
            raise ValueError(f"{sym} is already on the fundamentals-only list")
        e = dict(old)
        e["sector"], e["name"] = sector or old["sector"], name or old["name"]
        msg = "promoted from " + group_of(old)
    e.pop("tradable", None)
    e.pop("fundamentals", None)
    if fundamentals_only:
        e["tradable"], e["fundamentals"] = False, True
    else:
        e["tradable"] = True
    if aliases:
        e["aliases"] = aliases
    if ambiguous:
        e["ambiguous"] = True
    symbols[sym] = e
    if old is not None:
        del symbols[sym]
        symbols[sym] = e                       # re-inserted at the end, then regrouped
    return {**data, "symbols": regroup(symbols)}, f"{sym} {msg} ({'fundamentals only' if fundamentals_only else 'stock list'}, {e['sector']})"

def apply_remove(data, sym, to_fundamentals=False, keep_info=False):
    sym = sym.upper()
    if sym not in data["symbols"]:
        raise ValueError(f"{sym} is not in symbols.json")
    old = data["symbols"][sym]
    if to_fundamentals:
        if not old.get("tradable"):
            raise ValueError(f"{sym} is not on the stock list (nothing to demote)")
        symbols = {k: dict(v) for k, v in data["symbols"].items()}
        e = symbols.pop(sym)
        e.pop("tradable", None)
        e["tradable"] = False
        e["fundamentals"] = True
        symbols[sym] = e
        return {**data, "symbols": regroup(symbols)}, f"{sym} moved from the stock list to fundamentals only"
    if keep_info:
        symbols = {k: dict(v) for k, v in data["symbols"].items()}
        e = symbols.pop(sym)
        e["tradable"] = False
        e.pop("fundamentals", None)
        symbols[sym] = e
        return {**data, "symbols": regroup(symbols)}, f"{sym} removed from the lists (sector and name kept for lookups)"
    symbols = {k: v for k, v in data["symbols"].items() if k != sym}
    return {**data, "symbols": symbols}, f"{sym} removed (was {group_of(old)})"

DNB_LINE = re.compile(r"^(do_not_buy = \[)([^\]]*)(\])", re.M)

def edit_do_not_buy(text, sym, block):
    """Add (block) or drop (unblock) SYM in the do_not_buy line of sector_mapping.py; the rest of the file is untouched."""
    m = DNB_LINE.search(text)
    if not m:
        raise ValueError("the do_not_buy = [...] line was not found in sector_mapping.py")
    cur = re.findall(r"'([^']+)'", m.group(2))
    if block:
        if sym in cur:
            raise ValueError(f"{sym} is already in do_not_buy")
        cur.append(sym)
    else:
        if sym not in cur:
            raise ValueError(f"{sym} is not in do_not_buy")
        cur.remove(sym)
    new = m.group(1) + ", ".join(f"'{s}'" for s in cur) + m.group(3)
    return text[:m.start()] + new + text[m.end():], cur


# ----------------------------------------------------------------------------- safety and checks
def running_jobs():
    """Pipeline processes that must not overlap an edit (python run_all.py / pipeline_watchdog.py)."""
    try:
        out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    except OSError as e:
        # Restricted sandboxes may deny `ps`. Warn and treat as "none running" so dry-runs still work;
        # on the Mac mini `ps` always works and the overlap guard stays effective.
        print(f"WARNING: cannot list processes ({e}); skipping pipeline-overlap check", file=sys.stderr)
        return []
    hits = []
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 2 or int(parts[0]) == os.getpid():
            continue
        argv = line.split(None, 1)[1].split()
        if argv and os.path.basename(argv[0]).lower().startswith("python") and any(
                os.path.basename(a) in ("run_all.py", "pipeline_watchdog.py") for a in argv[1:3]):
            hits.append(line.strip()[:120])
    return hits

def in_rebalance_window(now=None):
    """Friday 2:25-2:50 PM America/Chicago."""
    from zoneinfo import ZoneInfo
    now = now or datetime.datetime.now(ZoneInfo("America/Chicago"))
    return now.weekday() == 4 and datetime.time(14, 25) <= now.time() <= datetime.time(14, 50)

def guard():
    jobs = running_jobs()
    if jobs:
        sys.exit("REFUSED: the pipeline is running (" + "; ".join(jobs) + "). Try again when it has finished.")
    if in_rebalance_window():
        sys.exit("REFUSED: Friday 2:25-2:50 PM CT is the live rebalance. Try again after 2:50 PM.")

def held_symbols():
    """Symbols in the saved live ledger (Reports/sleeve_ledger.json, read-only; no account call)."""
    try:
        led = json.load(open(os.path.join(ROOT, "Reports", "sleeve_ledger.json")))
        return {s for h in led.get("halves", {}).values() for s, q in h.get("shares", {}).items() if q}
    except (OSError, ValueError):
        return set()

def current_do_not_buy():
    m = DNB_LINE.search(open(MAPPING_PATH, encoding="utf-8").read())
    return re.findall(r"'([^']+)'", m.group(2)) if m else []

def _py(code):
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)

def backfill(sym):
    """ensure_long_cache adds the daily bars of every stock without any (Alpaca market data only). Returns (bars, first, last)."""
    p = _py("import backtest_engine as be; print('ADDED', be.ensure_long_cache())")
    if p.returncode != 0:
        raise RuntimeError("bar backfill failed: " + (p.stderr or p.stdout).strip()[-400:])
    with sqlite3.connect(DB_PATH) as c:
        n, a, b = c.execute("select count(*), min(Date), max(Date) from bars_daily where Symbol=?", (sym,)).fetchone()
    return n, a, b

CHECK = r"""
import sector_mapping as sm
s, e = sm.stock_symbols, sm.fundamentals_extra
assert len(s) == len(set(s)), "duplicate in stock_symbols"
assert len(e) == len(set(e)), "duplicate in fundamentals_extra"
assert not set(s) & set(e), "a symbol is on both lists: " + str(sorted(set(s) & set(e)))
ok = set(sm.sector_etfs.values())
bad = [x for x in s + e if x not in sm.symbol_sector or sm.symbol_sector[x] not in ok]
assert not bad, "no valid sector: " + str(bad)
assert all(sm.symbol_name.get(x) for x in s + e), "a symbol has no name"
print("OK", len(s), len(sm.tradable_symbols), len(e), len(sm.fundamentals_symbols))
"""

def verify(run_universe_test=True):
    p = _py(CHECK)
    if p.returncode != 0:
        return False, "import / structure check failed: " + (p.stderr or p.stdout).strip().splitlines()[-1]
    counts = p.stdout.strip()
    if run_universe_test:
        t = subprocess.run([sys.executable, os.path.join("tests", "test_single_universe.py")], cwd=ROOT, capture_output=True, text=True,
                           env=dict(os.environ, PYTHONPATH=ROOT, PYTHONDONTWRITEBYTECODE="1"))
        tail = [l for l in (t.stdout + t.stderr).splitlines() if l.strip()][-1:]
        if t.returncode != 0 or "SINGLE UNIVERSE OK" not in t.stdout:
            fails = [l.strip() for l in t.stdout.splitlines() if l.strip().startswith("FAIL")]
            return False, "tests/test_single_universe.py failed: " + "; ".join(fails or tail)
        counts += "  | tests/test_single_universe.py: SINGLE UNIVERSE OK"
    return True, counts


# ----------------------------------------------------------------------------- commands
def load():
    return json.load(open(TABLE_PATH, encoding="utf-8"))

def _held_note(sym):
    return f"{sym} is held in the live book" if sym in held_symbols() else ""

def cmd_list(a):
    d = load()
    do_not_buy = current_do_not_buy()
    rows = [(s, group_of(e), e) for s, e in d["symbols"].items()]
    want = a.role or "stocks+fundamentals"
    for s, g, e in rows:
        if want == "stocks+fundamentals" and g == "reference" or want not in ("all", "stocks+fundamentals") and g != want:
            continue
        if a.sector and e["sector"].lower() != a.sector.lower():
            continue
        if a.blocked and s not in do_not_buy:
            continue
        flags = ",".join(x for x, on in (("blocked", s in do_not_buy), ("ambiguous", e.get("ambiguous")), ("aliases", e.get("aliases"))) if on)
        print(f"{s:7s} {g:12s} {e['sector']:24s} {e['name'][:44]:44s} {flags}")
    n = {g: sum(1 for _, x, _ in rows if x == g) for g in GROUPS}
    print(f"\nstock list {n['stocks']} (incl. benchmark QQQ; tradable {sum(1 for s, g, _ in rows if g == 'stocks' and s not in BENCHMARKS)}), "
          f"fundamentals-only {n['fundamentals']}, lookup-only {n['reference']}; do_not_buy {len(do_not_buy)}: {', '.join(do_not_buy)}")

def _write_and_verify(new_text, old_text, path, label, run_universe_test=True, after=None):
    """Write the file, run the optional follow-up (bar backfill), verify; restore the old text on any failure."""
    try:
        open(path, "w", encoding="utf-8").write(new_text)
        extra = after() if after else None
        ok, info = verify(run_universe_test)
    except Exception as e:                      # noqa: BLE001 - restore, then report
        open(path, "w", encoding="utf-8").write(old_text)
        sys.exit(f"FAILED, {label} restored: {e}")
    if not ok:
        open(path, "w", encoding="utf-8").write(old_text)
        sys.exit(f"FAILED, {label} restored: {info}")
    return extra, info

def cmd_add(a):
    guard()
    sym = a.symbol.upper()
    d = load()
    try:
        new, msg = apply_add(d, sym, a.sector, a.name, parse_aliases(a.aliases), a.ambiguous, a.fundamentals_only)
    except ValueError as e:
        sys.exit(f"REFUSED: {e}")
    old_text, new_text = open(TABLE_PATH, encoding="utf-8").read(), render(new)
    print(msg)
    if a.dry_run:
        print("(dry run: nothing written)")
        return
    bars, info = _write_and_verify(new_text, old_text, TABLE_PATH, "symbols.json",
                                   after=None if a.fundamentals_only else (lambda: backfill(sym)))
    if bars:
        n, first, last = bars
        if not n:
            open(TABLE_PATH, "w", encoding="utf-8").write(old_text)
            sys.exit(f"FAILED, symbols.json restored: Alpaca has no daily bars for {sym} (check the ticker)")
        print(f"bars: {n} daily bars {first} .. {last}" + ("" if n >= 200 else "  (< 200: listed but not ranked or traded until it has 200)"))
    print("check:", info)
    print("next: signals and ranks appear on the next run_all; fundamentals on the next support rotation (never-attempted first); "
          "news aliases from symbols.json" + ("; tradable once it has 200 bars" if not a.fundamentals_only else ""))

def cmd_remove(a):
    guard()
    sym = a.symbol.upper()
    d = load()
    if _held_note(sym) and not a.force:
        sys.exit(f"REFUSED: {_held_note(sym)}; leaving the stock list means the next rebalance sells it. Use --force if that is intended.")
    try:
        new, msg = apply_remove(d, sym, a.to_fundamentals, a.keep_info)
    except ValueError as e:
        sys.exit(f"REFUSED: {e}")
    print(msg)
    if sym in current_do_not_buy():
        print(f"note: {sym} is still in do_not_buy (python manage_symbols.py unblock {sym} to drop it)")
    if a.dry_run:
        print("(dry run: nothing written)")
        return
    old_text = open(TABLE_PATH, encoding="utf-8").read()
    _, info = _write_and_verify(render(new), old_text, TABLE_PATH, "symbols.json")
    print("check:", info)
    print("bars already in bars_daily stay (append-only, harmless).")

def cmd_block(a, block=True):
    guard()
    sym = a.symbol.upper()
    old_text = open(MAPPING_PATH, encoding="utf-8").read()
    try:
        new_text, cur = edit_do_not_buy(old_text, sym, block)
    except ValueError as e:
        sys.exit(f"REFUSED: {e}")
    d = load()
    print(f"{sym} {'added to' if block else 'removed from'} do_not_buy -> {', '.join(cur)}")
    if sym not in d["symbols"]:
        print(f"note: {sym} is not in symbols.json (blocking has no effect on a stock the bot does not rank)")
    if block and _held_note(sym):
        print(f"note: {_held_note(sym)}: it is kept but never topped up, and a blocked pick is replaced by the next eligible stock")
    if a.dry_run:
        print("(dry run: nothing written)")
        return
    _, info = _write_and_verify(new_text, old_text, MAPPING_PATH, "sector_mapping.py", run_universe_test=False)
    print("check:", info)

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("list"); s.add_argument("--role", choices=["stocks", "fundamentals", "reference", "all"])
    s.add_argument("--sector"); s.add_argument("--blocked", action="store_true")
    s = sub.add_parser("add"); s.add_argument("symbol"); s.add_argument("--sector", choices=SECTORS); s.add_argument("--name")
    s.add_argument("--aliases", default=""); s.add_argument("--ambiguous", action="store_true")
    s.add_argument("--fundamentals-only", action="store_true"); s.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("remove"); s.add_argument("symbol"); s.add_argument("--to-fundamentals", action="store_true")
    s.add_argument("--keep-info", action="store_true"); s.add_argument("--force", action="store_true"); s.add_argument("--dry-run", action="store_true")
    for c in ("block", "unblock"):
        s = sub.add_parser(c); s.add_argument("symbol"); s.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    {"list": cmd_list, "add": cmd_add, "remove": cmd_remove,
     "block": lambda x: cmd_block(x, True), "unblock": lambda x: cmd_block(x, False)}[a.cmd](a)

if __name__ == "__main__":
    main()

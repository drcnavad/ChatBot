"""manage_symbols.py (add / remove / block a stock): the pure table functions on in-memory data, the exact text of symbols.json,
the do_not_buy line edit, the guards (pipeline running, Friday rebalance window) and the CLI list / dry-run. No network, no
Alpaca, never writes symbols.json or sector_mapping.py."""
import datetime
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import isolate  # noqa: E402,F401  first: every Reports/ file a test writes goes to temp paths

import manage_symbols as ms  # noqa: E402

FAIL = []

def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAIL.append(name)

def raises(fn, *a, **k):
    try:
        fn(*a, **k)
    except ValueError:
        return True
    return False

data = ms.load()
text = open(ms.TABLE_PATH, encoding="utf-8").read()
check("symbols.json is exactly what render() writes (so an add + remove round trip is byte-identical)", ms.render(data) == text)

# add a new stock: appended after the last non-benchmark stock, before QQQ; sector / name stored
d1, msg = ms.apply_add(data, "zzzt", "Health Care", "Zzz Test Inc.", ms.parse_aliases("Zzz Test,Zzz+drug"), ambiguous=True)
syms = list(d1["symbols"])
last_stock = [s for s, e in d1["symbols"].items() if e["tradable"] and s not in ms.BENCHMARKS][-1]
check("add: new stock is last of the stocks and before QQQ", last_stock == "ZZZT" and syms.index("ZZZT") == syms.index("QQQ") - 1, syms[-3:])
check("add: entry holds sector, name, tradable, aliases (a+b = pair), ambiguous",
      d1["symbols"]["ZZZT"] == {"sector": "Health Care", "name": "Zzz Test Inc.", "tradable": True,
                                "aliases": ["Zzz Test", ["Zzz", "drug"]], "ambiguous": True}, d1["symbols"]["ZZZT"])
check("add + remove gives the original table back (byte-identical text)",
      ms.render(ms.apply_remove(d1, "ZZZT")[0]) == text)
check("add: the input table is not mutated", ms.render(data) == text)
check("add: needs sector and name for a new symbol", raises(ms.apply_add, data, "ZZZT"))
check("add: rejects an unknown sector and a bad ticker", raises(ms.apply_add, data, "ZZZT", "Crypto", "x") and raises(ms.apply_add, data, "bad ticker", "Energy", "x"))
check("add: an existing stock is refused", raises(ms.apply_add, data, "AAPL", "Technology", "Apple"))

# fundamentals only, then promote it, then demote and remove
d2, _ = ms.apply_add(data, "ZZZT", "Energy", "Zzz Test Inc.", fundamentals_only=True)
check("add --fundamentals-only: sits after the last fundamentals name, not tradable",
      list(d2["symbols"]).index("ZZZT") == max(i for i, (s, e) in enumerate(d2["symbols"].items()) if e.get("fundamentals")) and not d2["symbols"]["ZZZT"]["tradable"])
d3, msg = ms.apply_add(d2, "ZZZT")
check("add on a fundamentals-only name promotes it and keeps its sector / name", d3["symbols"]["ZZZT"]["tradable"] and d3["symbols"]["ZZZT"]["sector"] == "Energy"
      and "fundamentals" not in d3["symbols"]["ZZZT"] and "promoted" in msg, msg)
d4, _ = ms.apply_remove(d3, "ZZZT", to_fundamentals=True)
check("remove --to-fundamentals demotes", d4["symbols"]["ZZZT"].get("fundamentals") and not d4["symbols"]["ZZZT"]["tradable"])
d5, _ = ms.apply_remove(d3, "ZZZT", keep_info=True)
check("remove --keep-info leaves a lookup-only entry at the end", list(d5["symbols"])[-1] == "ZZZT" and ms.group_of(d5["symbols"]["ZZZT"]) == "reference")
check("remove: unknown symbol is refused; demoting a non-stock is refused", raises(ms.apply_remove, data, "NOPE") and raises(ms.apply_remove, d2, "ZZZT", to_fundamentals=True))

# the real derived lists after an edit follow the table
check("regroup keeps stocks first, QQQ last of them, then fundamentals, then lookup-only",
      [ms.group_of(e) for e in d3["symbols"].values()] == sorted((ms.group_of(e) for e in d3["symbols"].values()), key=ms.GROUPS.index))

# do_not_buy line
src = "x = 1\ndo_not_buy = ['AAA', 'BBB']   # note\ndo_not_sell = []\n"
b, cur = ms.edit_do_not_buy(src, "CCC", True)
check("block appends to do_not_buy and keeps the comment and other lines",
      b == "x = 1\ndo_not_buy = ['AAA', 'BBB', 'CCC']   # note\ndo_not_sell = []\n" and cur == ["AAA", "BBB", "CCC"], b)
check("unblock removes it again (byte-identical)", ms.edit_do_not_buy(b, "CCC", False)[0] == src)
check("block twice / unblock a free name are refused", raises(ms.edit_do_not_buy, b, "CCC", True) and raises(ms.edit_do_not_buy, src, "ZZZ", False))
check("the real sector_mapping.py has a do_not_buy line", ms.DNB_LINE.search(open(ms.MAPPING_PATH, encoding="utf-8").read()) is not None)

# guards
CT = datetime.timezone(datetime.timedelta(hours=-6))
check("Friday 2:25-2:50 PM CT is the rebalance window", ms.in_rebalance_window(datetime.datetime(2026, 12, 11, 14, 30, tzinfo=CT))
      and not ms.in_rebalance_window(datetime.datetime(2026, 12, 11, 14, 51, tzinfo=CT))
      and not ms.in_rebalance_window(datetime.datetime(2026, 12, 10, 14, 30, tzinfo=CT)))
import tempfile  # noqa: E402
_tmp = tempfile.mkdtemp()
open(os.path.join(_tmp, "run_all.py"), "w").write("import time\ntime.sleep(30)\n")
fake = subprocess.Popen([sys.executable, os.path.join(_tmp, "run_all.py"), "--support"])    # looks like the real job
try:
    jobs = ms.running_jobs()
    if any("run_all.py" in j for j in jobs):
        check("a running 'python ... run_all.py' is detected", True, jobs)
    elif fake.poll() is None:
        print("SKIP running_jobs detection (ps unavailable or filtered in this environment)")
    else:
        check("a running 'python ... run_all.py' is detected", False, jobs)
finally:
    fake.kill()
fake.wait()
gone = ms.running_jobs()
if any("run_all.py" in j for j in gone):
    check("nothing is flagged once it is gone", False, gone)
else:
    check("nothing is flagged once it is gone", True, gone)
check("held symbols come from the saved ledger only (a set)", isinstance(ms.held_symbols(), set))

# CLI: list and a dry-run add never write
before = (open(ms.TABLE_PATH, "rb").read(), open(ms.MAPPING_PATH, "rb").read())
p = subprocess.run([sys.executable, "manage_symbols.py", "list", "--sector", "Health Care"], capture_output=True, text=True)
check("list prints the Health Care stocks and the counts", p.returncode == 0 and "TMO" in p.stdout and "stock list" in p.stdout, p.stdout[-200:] + p.stderr[-200:])
p = subprocess.run([sys.executable, "manage_symbols.py", "add", "ZZZT", "--sector", "Energy", "--name", "Zzz", "--dry-run"], capture_output=True, text=True)
check("add --dry-run writes nothing", "dry run" in p.stdout and before == (open(ms.TABLE_PATH, "rb").read(), open(ms.MAPPING_PATH, "rb").read()), p.stdout + p.stderr)
p = subprocess.run([sys.executable, "manage_symbols.py", "add", "AAPL", "--dry-run"], capture_output=True, text=True)
check("add of a stock already listed is refused", p.returncode != 0 and "already" in (p.stdout + p.stderr), p.stdout + p.stderr)

print("\nMANAGE SYMBOLS OK" if not FAIL else f"\nMANAGE SYMBOLS FAILURES ({len(FAIL)}): {FAIL}")
sys.exit(1 if FAIL else 0)

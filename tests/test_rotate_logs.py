"""rotate_logs.py: size-based rotation of the launchd logs that is safe next to a writing job (copy, then empty in place;
launchd opens its logs with O_APPEND). Temp files only."""
import gzip, os, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
D = tempfile.mkdtemp(prefix="sa_logs_")
os.environ["STOCK_ANALYSIS_LOG_DIR"] = D
import rotate_logs as rl

FAIL = []
def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({info})" if info and not ok else ""))
    if not ok: FAIL.append(name)

def gz(p): return gzip.open(p, "rb").read()
big = os.path.join(D, "launchd_evening.log")
line = b"2026-12-02 08:00:00 CT: idle\n"

# a writer that holds the file open append-only, like launchd
fd = os.open(big, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
for i in range(40): os.write(fd, line * 30)                       # 36,000 bytes
small = os.path.join(D, "launchd_morning.log"); open(small, "wb").write(b"x" * 100)
runlog = os.path.join(D, "run_20261202_080000.log"); open(runlog, "wb").write(b"y" * 5000)
before = open(big, "rb").read()

check("under the limit: left alone", rl.rotate_file(small, max_bytes=1000) == 0 and os.path.getsize(small) == 100)
check("missing file: no error", rl.rotate_file(os.path.join(D, "nope.log"), max_bytes=10) == 0)
moved = rl.rotate_file(big, max_bytes=1000, keep=3)
check("over the limit: moved into .1.gz, the log emptied in place", moved == len(before) and gz(big + ".1.gz") == before and os.path.getsize(big) == 0)
os.write(fd, b"after rotation\n")                                  # the still-open writer keeps working, no hole
data = open(big, "rb").read()
check("writer open during the rotation: next line lands at offset 0 (no sparse hole, nothing lost)", data == b"after rotation\n", data[:40])

for k in range(5):                                                 # keep 3: .1 newest, .3 oldest, older ones dropped
    os.write(fd, (b"round %d\n" % k) * 200)
    rl.rotate_file(big, max_bytes=100, keep=3)
names = sorted(n for n in os.listdir(D) if n.startswith("launchd_evening.log."))
check("only 3 old copies kept", names == ["launchd_evening.log.1.gz", "launchd_evening.log.2.gz", "launchd_evening.log.3.gz"], names)
check("newest copy is the last round", gz(big + ".1.gz").startswith(b"round 4"))
check("no .tmp left behind", not [n for n in os.listdir(D) if n.endswith(".tmp")])
os.close(fd)

check("log_files: launchd_*.log/.err and streamlit_*.log only (no run_*.log, no .gz)",
      [os.path.basename(p) for p in rl.log_files(D)] == ["launchd_evening.log", "launchd_morning.log"], rl.log_files(D))
rc = rl.main(["--dry-run"])
check("main --dry-run returns 0 and changes nothing", rc == 0 and open(runlog, "rb").read() == b"y" * 5000)
check("run logs untouched", os.path.getsize(runlog) == 5000)
print("ROTATE LOGS OK" if not FAIL else f"ROTATE LOGS FAILED: {FAIL}")
sys.exit(1 if FAIL else 0)

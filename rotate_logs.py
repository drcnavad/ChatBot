"""Size-based rotation of the launchd log files in Reports/logs (launchd_*.log / launchd_*.err / streamlit_*.log).

    python rotate_logs.py            # rotate every file over 1 MB, keep 3 gzipped old copies (.1.gz newest)
    python rotate_logs.py --dry-run  # only say what would rotate

Safe next to a job that is writing right now: launchd opens its log files with O_APPEND, so the file is COPIED to
<name>.1.gz first and then emptied in place (the bytes a job appended during the copy are kept). The job's next write
simply lands at the new end of the file; nothing is renamed or deleted under it, and no hole is left. At worst a line
written in the microseconds between the final read and the truncate is lost. Run daily by com.stockanalysis.logrotate.
The per-run logs (run_*.log, about 3 KB each) are not touched. No trading, no network."""
import argparse
import fcntl
import glob
import gzip
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.environ.get("STOCK_ANALYSIS_LOG_DIR") or os.path.join(ROOT, "Reports", "logs")
PATTERNS = ("launchd_*.log", "launchd_*.err", "streamlit_*.log")
MAX_BYTES = 1_000_000
KEEP = 3


def _old(path, n):
    return f"{path}.{n}.gz"


def rotate_file(path, max_bytes=MAX_BYTES, keep=KEEP):
    """Rotate one file if it is over max_bytes. Returns the number of bytes moved into <path>.1.gz (0 = left alone)."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return 0
    if size <= max_bytes:
        return 0
    for n in range(keep, 0, -1):                                  # .2.gz -> .3.gz, .1.gz -> .2.gz (the oldest falls off)
        src = _old(path, n)
        if os.path.exists(src):
            if n == keep:
                os.remove(src)
            else:
                os.replace(src, _old(path, n + 1))
    tmp = _old(path, 1) + ".tmp"
    with open(path, "rb") as f, gzip.open(tmp, "wb", compresslevel=6) as g:
        shutil.copyfileobj(f, g, length=1 << 20)
        copied = f.tell()                                         # everything up to here is in the archive
    os.replace(tmp, _old(path, 1))
    with open(path, "r+b") as f:                                  # empty it in place; keep what arrived meanwhile
        f.seek(copied)
        tail = f.read()
        f.seek(0)
        f.write(tail)
        f.truncate(len(tail))
    return copied


def log_files(log_dir=None):
    d = log_dir or LOG_DIR
    out = set()
    for pat in PATTERNS:
        out |= set(glob.glob(os.path.join(d, pat)))
    return sorted(p for p in out if not p.endswith(".gz"))


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--dry-run", action="store_true")
    a.add_argument("--max-bytes", type=int, default=MAX_BYTES)
    a.add_argument("--keep", type=int, default=KEEP)
    args = a.parse_args(argv)
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, ".rotate.lock"), "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)      # one rotation at a time
        except OSError:
            print("another rotation is running - skipped")
            return 0
        total = 0
        for p in log_files():
            size = os.path.getsize(p)
            if size <= args.max_bytes:
                continue
            if args.dry_run:
                print(f"would rotate {os.path.basename(p)} ({size:,} bytes)")
                continue
            moved = rotate_file(p, args.max_bytes, args.keep)
            total += moved
            print(f"rotated {os.path.basename(p)}: {moved:,} bytes -> {os.path.basename(_old(p, 1))}")
        if not total and not args.dry_run:
            print("nothing to rotate")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""CLI:  python -m rank_agent run [--no-train] [--as-of YYYY-MM-DD]   (daily: score journal, retrain if due, rank)
       python -m rank_agent train [--backtest]                            (champion/challenger retrain)
       python -m rank_agent report                                        (re-run walk-forward + report.md)
Read-only research agent: never places orders, never edits project tables or code outside rank_agent/data/."""
import argparse
import time
import os
import sys
from datetime import datetime, timedelta

os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("RANK_AGENT_THREADS", "4"))

from rank_agent import config as C  # noqa: E402


def _pipeline_busy():
    import subprocess
    p = subprocess.run(["pgrep", "-f", "run_all.py|pipeline_watchdog.py"], capture_output=True, text=True)
    return bool(p.stdout.strip())


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rank_agent")
    ap.add_argument("cmd", choices=["run", "train", "report"])
    ap.add_argument("--no-train", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--as-of")
    ap.add_argument("--force", action="store_true", help="run even while the pipeline runs")
    a = ap.parse_args(argv)
    waited = 0
    while _pipeline_busy() and not a.force:
        if waited >= C.BUSY_WAIT_MAX_MIN:
            print(f"run_all.py / pipeline_watchdog.py still running after {waited} min: giving up today.")
            return 2
        print(f"run_all.py / pipeline_watchdog.py is running: waiting {C.BUSY_WAIT_STEP_MIN} min ...", flush=True)
        time.sleep(C.BUSY_WAIT_STEP_MIN * 60)
        waited += C.BUSY_WAIT_STEP_MIN
    from rank_agent import model as Mdl
    if a.cmd == "train":
        Mdl.train(backtest=True if a.backtest else None)
        return 0
    if a.cmd == "report":
        W, syms, df, dates = Mdl.load_dataset()
        e, b = Mdl.load_current()
        if b is None:
            print("no model yet: python -m rank_agent train")
            return 1
        Mdl.run_backtest(df, dates, b["features"], W, syms)
        print(f"wrote {C.REPORT}")
        return 0
    from rank_agent import data as D, journal, rank
    W = D.load_wide()
    n = journal.score(W)
    print(f"scored {n} journal rows")
    e = Mdl.current_entry()
    due = e is None or datetime.strptime(e["created_ct"], "%Y-%m-%d %H:%M") < datetime.now() - timedelta(days=C.RETRAIN_EVERY_DAYS)
    if due and not a.no_train:
        Mdl.train(W=W)
    R = rank.daily(as_of=a.as_of, W=W)
    print(R[["rank", "symbol", "horizon_name", "win_prob", "expected_return", "entry_style", "entry_price", "target", "stop",
             "confidence"]].head(15).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())


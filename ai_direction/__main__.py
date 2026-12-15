"""python -m ai_direction run [--no-validate]   build today's AI Direction table (+ walk-forward validation)
python -m ai_direction validate               re-run only the walk-forward validation
Read-only for trading: never places orders. Refuses to run while run_all.py / pipeline_watchdog.py is running."""
import subprocess
import sys


def busy():
    r = subprocess.run(["pgrep", "-f", "run_all.py|pipeline_watchdog.py"], capture_output=True, text=True)
    return bool(r.stdout.strip())


def main(argv):
    cmd = argv[0] if argv else "run"
    if busy() and "--force" not in argv:
        print("run_all.py / pipeline_watchdog.py is running; try again when it finishes.")
        return 2
    from ai_direction import direction as X
    if cmd == "run":
        table, val = X.run(validate_too="--no-validate" not in argv)
        print(table["Call"].value_counts().to_string())
        return 0
    if cmd == "validate":
        import json
        from ai_direction import config as C, features as F, model as M
        W, syms, df, dates = F.dataset()
        oos = M.walk_forward(df, dates)
        C.DATA_DIR.mkdir(parents=True, exist_ok=True)
        oos.to_csv(C.OOS_FILE)
        C.VALIDATION.write_text(json.dumps(X.validate(oos), indent=1))
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Point every Reports/ file a test could write at fresh temp paths. tests/run_tests.py does this per test file; a test
that imports this module FIRST (before any project module, whose paths are read at import) is also safe run by hand."""
import os
import tempfile

ISOLATE = (
    ("STOCK_ANALYSIS_RUN_LOG", "run_log.csv"),
    ("STOCK_ANALYSIS_EARNINGS_STOP_STATE", "earnings_stop_state.json"),
    ("STOCK_ANALYSIS_SLEEVE_LEDGER", "sleeve_ledger.json"),
    ("STOCK_ANALYSIS_SLEEVE_PLAN", "sleeve_plan.csv"),
    ("STOCK_ANALYSIS_DECISION_RANKS", "decision_ranks.csv"),
    ("STOCK_ANALYSIS_MANUAL_ORDERS", "manual_orders.json"),
    ("STOCK_ANALYSIS_MANUAL_BLOCK", "manual_block.json"),
    ("STOCK_ANALYSIS_TARGET_SELLS", "target_sells.json"),
    ("STOCK_ANALYSIS_DECISION_SKIPS", "decision_skips.csv"),
    ("STOCK_ANALYSIS_LEDGER_HISTORY", "ledger_history"),
    ("STOCK_ANALYSIS_FILL_RECAP", "fill_recap.csv"),
    ("STOCK_ANALYSIS_FILL_RECAP_SUMMARY", "fill_recap_summary.csv"),
    ("STOCK_ANALYSIS_PENDING_ORDERS", "live_pending_orders.json"),
    ("STOCK_ANALYSIS_AH_BUYS", "manual_ah_buys.json"),
    ("STOCK_ANALYSIS_PAUSE_FILE", "TRADING_PAUSED"),        # trading_pause.py kill switch: tests never see the real one
)


def temp_paths():
    """{env var: brand-new temp path} (files must not exist yet: empty files break the JSON loaders)."""
    d = tempfile.mkdtemp(prefix="sa_test_")
    return {key: os.path.join(d, name) for key, name in ISOLATE}


for _k, _v in temp_paths().items():   # keeps paths run_tests.py already set
    os.environ.setdefault(_k, _v)

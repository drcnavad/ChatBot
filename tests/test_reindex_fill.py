"""forward_test builds its bool 'soon' / 'full' calendars with reindex(fill_value=False): same values as the old
reindex().fillna(False).astype(bool) for bool inputs, and no pandas downcasting FutureWarning (it filled the launchd log)."""
import os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np
import pandas as pd

src = pd.DataFrame({"A": [True, False, True], "B": [False, False, True]}, index=pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03"]))
idx = pd.to_datetime(["2026-12-02", "2026-12-03", "2026-12-04"])      # one new day
cols = ["B", "C"]                                                     # one new column
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    old = src.reindex(index=idx, columns=cols).fillna(False).astype(bool)
with warnings.catch_warnings():
    warnings.simplefilter("error")
    new = src.reindex(index=idx, columns=cols, fill_value=False).astype(bool)
assert new.equals(old) and all(new.dtypes == bool), (old, new)
s = pd.Series([True, False], index=idx[:2])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    old_s = s.reindex(idx).fillna(False).astype(bool)
with warnings.catch_warnings():
    warnings.simplefilter("error")
    new_s = s.reindex(idx, fill_value=False).astype(bool)
assert new_s.equals(old_s)
src_text = open(os.path.join(ROOT, "forward_test.py")).read()
assert ".reindex(index=dates, columns=cols).fillna(False)" not in src_text and "fillna(False).astype(bool))   # live: held" not in src_text
print("PASS reindex(fill_value=False) == reindex().fillna(False).astype(bool), warning-free")
print("REINDEX FILL OK")

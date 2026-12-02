"""frames.concat_rows and the pandas "will raise / will change" fixes behind it: the order tables keep exactly the dtypes and values
they had, and the FutureWarnings are gone. The expected dtypes below were taken from the code as it was before the change
(pandas 2.3, warnings silenced), so a pandas upgrade that changes the rule fails here and says which table moved."""
import os
import sys
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import isolate  # noqa: E402,F401  first: every Reports/ file a test writes goes to temp paths
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from frames import concat_rows  # noqa: E402
import paper_trade as pt  # noqa: E402

FAIL = []

def check(what, ok, got=""):
    print(("PASS " if ok else "FAIL ") + what + ("" if ok else f"  -> {got}"))
    if not ok:
        FAIL.append(what)

def same(a, b):
    return (list(a.columns) == list(b.columns) and (a.dtypes == b.dtypes).all() and a.shape == b.shape
            and all(((a[c].isna() == b[c].isna()) & ((a[c] == b[c]) | a[c].isna())).all() for c in a.columns))

def raw(frames):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.concat(frames, ignore_index=True)

A = pd.DataFrame({"Symbol": ["A", "B"], "Shares": [1, 2], "Px": [1.5, 2.5], "Id": ["x", "y"], "E": [1.0, 2.0]})
cases = {
    "empty object frame + full": [pd.DataFrame({c: pd.Series(dtype=object) for c in A.columns}), A],
    "full + empty": [A, pd.DataFrame(columns=A.columns)],
    "empty typed + full": [A.iloc[0:0], A],
    "all-NA object column + float": [A, A.assign(E=None)],
    "float + all-NA object column": [A.assign(E=None), A],
    "all-NA numeric in an int column": [A, A.assign(Shares=np.nan)],
    "all-NA text column": [A, A.assign(Id=None)],
    "new column": [A, A.assign(New=[1, 2])],
    "new all-NA column": [A, A.assign(New=[None, None])],
    "column missing in the second": [A, A.drop(columns=["Px"])],
    "three frames": [A.iloc[0:0], A, A.assign(E=None, Id=None)],
    "one frame": [A],
    "all empty": [A.iloc[0:0], pd.DataFrame(columns=A.columns)],
    "dates": [pd.DataFrame({"d": pd.to_datetime(["2026-01-01"])}), pd.DataFrame({"d": [pd.NaT]})],
}
for name, fr in cases.items():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = concat_rows(fr)
    check(f"concat_rows == pd.concat, dtypes and values: {name}", same(out, raw(fr)) and not [x for x in w if issubclass(x.category, FutureWarning)],
          (dict(out.dtypes.astype(str)), dict(raw(fr).dtypes.astype(str)), [str(x.message)[:50] for x in w]))

# the three live shapes
sell_res = pd.DataFrame({c: pd.Series(dtype=object) for c in ["Symbol", "Side", "Shares", "Order_ID", "Bid", "Fill_Price"]})
buy_res = pd.DataFrame({"Symbol": ["AAA"], "Side": ["BUY"], "Shares": [7], "Order_ID": ["o1"], "Bid": [99.5], "Fill_Price": [None]})
out = concat_rows([sell_res, buy_res])
check("no sells + one buy (the evening sequence): Shares object, Bid float64, values unchanged",
      dict(out.dtypes.astype(str)) == {"Symbol": "object", "Side": "object", "Shares": "object", "Order_ID": "object", "Bid": "float64", "Fill_Price": "object"}
      and out["Shares"].tolist() == [7] and out["Bid"].tolist() == [99.5], dict(out.dtypes.astype(str)))
old_log = pd.DataFrame({"Symbol": ["A"], "Shares": [3], "Equity": [1000.0]})
new_log = pd.DataFrame({"Symbol": ["B", "C"], "Shares": [1.5, 2.0], "Equity": [None, None], "Fill_Price": [10.0, 11.0]})
out = concat_rows([old_log, new_log])
check("order log rewritten with a new column and an all-NA Equity: Equity float64, Shares float64, Fill_Price float64",
      dict(out.dtypes.astype(str)) == {"Symbol": "object", "Shares": "float64", "Equity": "float64", "Fill_Price": "float64"}
      and out["Equity"].isna().tolist() == [False, True, True], dict(out.dtypes.astype(str)))
hold = pd.DataFrame({"Symbol": ["AAA"], "Price": [10.0], "This week $": [1.0]})
summ = pd.DataFrame([{"Symbol": "QQQ", "Price": None, "This week $": None, "This week %": 1.2}])
out = concat_rows([hold, summ], sort=False)
check("contribution table + summary rows: Price/This week $ float64, new This week % float64",
      dict(out.dtypes.astype(str)) == {"Symbol": "object", "Price": "float64", "This week $": "float64", "This week %": "float64"}, dict(out.dtypes.astype(str)))

# apply_buying_power_guard: the whole-number-column-gets-a-fraction upcast, now explicit
def mk(sh, dt):
    return pd.DataFrame({"Symbol": ["AAA", "BBB"], "Side": ["BUY", "BUY"], "Shares": pd.Series(sh, dtype=dt), "Price": [100.0, 50.0], "Est_Value": [1000.0, 500.0],
                         "Current_Shares": pd.Series([0, 2], dtype="int64"), "Target_Shares": [10, 5], "Target_Weight_%": [5, 5], "Target_Value": [1000, 500]})
for name, d, frac, dts, shares, tgt in (
        ("whole shares, int plan", mk([10, 10], "int64"), False, ("int64", "int64"), [7, 7], [7, 9]),
        ("fractional, int plan", mk([10, 10], "int64"), True, ("float64", "float64"), [7.92, 7.92], [7.92, 9.92]),
        ("fractional, float plan", mk([10.0, 10.0], "float64"), True, ("float64", "float64"), [7.92, 7.92], [7.92, 9.92])):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = pt.apply_buying_power_guard(d, 1200, fractional=frac)
    check(f"buying-power guard, {name}: same dtypes and values as before, no pandas warning",
          (str(r["Shares"].dtype), str(r["Target_Shares"].dtype)) == dts and r["Shares"].tolist() == shares and r["Target_Shares"].tolist() == tgt
          and r["Est_Value"].tolist() == [round(shares[0] * 100, 2), round(shares[1] * 50, 2)] and not w, (r.dtypes.astype(str).to_dict(), [str(x.message)[:60] for x in w]))

print(f"\n{len(FAIL)} failed" if FAIL else "\nFRAMES OK")
sys.exit(1 if FAIL else 0)

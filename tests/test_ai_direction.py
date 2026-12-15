"""AI Direction (ai_direction/): labels use only future bars, features never look ahead, the purge gap is h+1, calls follow
the 55/45 thresholds, the calibrator never flips the model's ranking, the table has one row per stock with the requested
columns, and the dashboard page sorts by Up % / Down %. Synthetic bars only: no DB, no network."""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ai_direction import config as C          # noqa: E402
from ai_direction import direction as X       # noqa: E402
from ai_direction import features as F        # noqa: E402
from ai_direction import model as M           # noqa: E402


def synthetic(n=420, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n)
    syms = ["AAA", "BBB", "CCC", "SPY", "QQQ", "XLK"]
    W = {k: pd.DataFrame(index=dates, columns=syms, dtype=float) for k in ("Open", "High", "Low", "Close", "Volume")}
    for s in syms:
        c = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.02, n)))
        o = c * (1 + rng.normal(0, 0.005, n))
        W["Close"][s] = c
        W["Open"][s] = o
        W["High"][s] = np.maximum(o, c) * (1 + abs(rng.normal(0, 0.01, n)))
        W["Low"][s] = np.minimum(o, c) * (1 - abs(rng.normal(0, 0.01, n)))
        W["Volume"][s] = rng.integers(1e6, 5e6, n).astype(float)
    return W, ["AAA", "BBB", "CCC"]


def test_labels_next_open_and_future_only():
    W, syms = synthetic()
    Y = F.labels(W, syms)
    d = W["Close"].index
    t, s, h = d[250], "AAA", 10
    want = W["Close"][s].iloc[260] / W["Open"][s].iloc[251] - 1 - C.ROUND_TRIP
    assert abs(Y.loc[(t, s), "ret_10"] - want) < 1e-12
    assert Y.loc[(t, s), "up_10"] == float(want > 0)
    hi = W["High"][s].iloc[251:261].max() / W["Open"][s].iloc[251] - 1
    lo = W["Low"][s].iloc[251:261].min() / W["Open"][s].iloc[251] - 1
    assert abs(Y.loc[(t, s), "hi_10"] - hi) < 1e-12 and abs(Y.loc[(t, s), "lo_10"] - lo) < 1e-12
    assert Y.loc[(d[-3], s), ["ret_5", "up_5"]].isna().all()      # outcome not known yet
    print("ok labels")


def test_features_no_lookahead():
    W, syms = synthetic()
    full = F.build(W, syms)
    cut = W["Close"].index[330]
    part = F.build({k: v.loc[:cut] for k, v in W.items()}, syms)
    a = full.loc[full.index.get_level_values("Date") <= cut, F.FEATURES]
    b = part.loc[a.index, F.FEATURES]
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9)
    print("ok no look-ahead")


def test_purge_gap_and_calls():
    for h in C.HORIZONS:
        assert M.train_cutoff(1000, h) + h < 1000 and 1000 - M.train_cutoff(1000, h) == h + 1
    assert list(X.call_of(np.array([0.55, 0.549, 0.45, 0.451, 0.5]))) == ["Up", "No clear call", "Down", "No clear call", "No clear call"]
    print("ok purge + calls")


def test_calibrator_never_flips():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.2, 0.8, 2000)
    y_inv = (rng.uniform(size=2000) > p).astype(int)        # outcomes run against the raw probability
    c = M.Calibrator().fit(p, y_inv)
    out = c.predict(np.sort(p))
    assert c.flat and np.allclose(out, out[0])
    y_ok = (rng.uniform(size=2000) < p).astype(int)
    c2 = M.Calibrator().fit(p, y_ok)
    o2 = c2.predict(np.sort(p))
    assert not c2.flat and np.all(np.diff(o2) >= -1e-12)
    print("ok calibrator")


def test_stop_caps():
    assert np.isclose(X.stop_pct(np.array([0.2]), 5)[0], C.STOP_CAP[5])
    assert np.isclose(X.stop_pct(np.array([0.0001]), 20)[0], C.STOP_FLOOR * C.STOP_CAP[20])
    print("ok stops")


def test_dashboard_view_sorts():
    from dashboard.ai_direction import view, SHOW
    t = pd.DataFrame({"Symbol": ["A", "B", "C"], "Up %": [52.0, 48.0, 55.0], "Down %": [48.0, 52.0, 45.0],
                      "Call": ["No clear call"] * 3})
    assert list(view(t, "Up %")["Symbol"]) == ["C", "A", "B"]
    assert list(view(t, "Down %")["Symbol"]) == ["B", "A", "C"]
    assert SHOW[:3] == ["Symbol", "Entry date", "Buy price"]
    from dashboard.page import PAGES
    assert "AI Direction" in PAGES
    print("ok dashboard view")


if __name__ == "__main__":
    for f in [v for k, v in dict(globals()).items() if k.startswith("test_")]:
        f()
    print("test_ai_direction: all passed")

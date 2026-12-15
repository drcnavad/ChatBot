"""One pooled gradient-boosting classifier per horizon (all stocks together), purged walk-forward validation and
out-of-sample probability calibration (Platt scaling on a held-out slice just before each test block)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from ai_direction import config as C
from ai_direction.features import FEATURES

PARAMS = dict(max_iter=200, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=500, l2_regularization=2.0)


def train_cutoff(test_start, h):
    """Last position a training row may have for a test block starting at test_start: a row at p settles at p + h, so
    p <= test_start - h - 1 keeps every training label closed at least one session before the block (purge gap h + 1)."""
    return test_start - h - 1


def fit(df, h):
    d = df[df[f"up_{h}"].notna()]
    with threadpool_limits(C.N_THREADS):
        return HistGradientBoostingClassifier(**PARAMS, random_state=0).fit(
            d[FEATURES].to_numpy(np.float32), d[f"up_{h}"].to_numpy().astype(int))


def raw_prob(m, X):
    with threadpool_limits(C.N_THREADS):
        return m.predict_proba(X[FEATURES].to_numpy(np.float32))[:, 1]


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class Calibrator:
    """Out-of-sample calibration on a held-out slice: Platt scaling (logistic on the logit of the raw probability), but
    never with a negative slope. The raw model's skill is tiny and changes sign between periods, so a slice where it
    happened to be inverted would otherwise turn the model's low-probability stocks into high Up %. When the fitted slope
    is <= 0 the calibrator is flat at the slice's base rate ("no usable signal in the calibration year")."""
    def fit(self, p, y):
        y = np.asarray(y).astype(int)
        self.lr = LogisticRegression(C=1e3).fit(_logit(p).reshape(-1, 1), y)
        self.slope = float(self.lr.coef_[0][0])
        self.flat = self.slope <= 0
        self.base = float(y.mean())
        return self

    def predict(self, p):
        if self.flat:
            return np.full(len(p), self.base)
        return self.lr.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


def walk_forward(df, dates, horizons=C.HORIZONS, log=print):
    """Out-of-sample predictions for every row from WF_FIRST_TEST on. Per block and horizon:
    inner model trained before the calibration slice (purge h+1) -> raw probs on the slice -> calibrator;
    outer model trained on everything up to the block start (purge h+1) -> raw probs on the block -> calibrated."""
    first = int(dates.searchsorted(pd.Timestamp(C.WF_FIRST_TEST)))
    parts = []
    for s in range(first, len(dates), C.WF_STEP):
        e = min(s + C.WF_STEP, len(dates))
        te = df[(df["dpos"] >= s) & (df["dpos"] < e)]
        pr = pd.DataFrame(index=te.index)
        for h in horizons:
            cut = train_cutoff(s, h)
            cal = df[(df["dpos"] > cut - C.CAL_DAYS) & (df["dpos"] <= cut) & df[f"up_{h}"].notna()]
            inner = fit(df[df["dpos"] <= train_cutoff(int(cal["dpos"].min()), h)], h)
            platt = Calibrator().fit(raw_prob(inner, cal), cal[f"up_{h}"])
            outer = fit(df[df["dpos"] <= cut], h)
            pr[f"raw_{h}"] = raw_prob(outer, te)
            pr[f"cal_{h}"] = platt.predict(pr[f"raw_{h}"].to_numpy())
        parts.append(pr)
        log(f"  walk-forward block {dates[s].date()} .. {dates[e - 1].date()} done")
    oos = pd.concat(parts)
    keep = ["dpos"] + [f"{k}_{h}" for h in horizons for k in ("ret", "up")]
    return oos.join(df[keep])


def production_models(df, horizons=C.HORIZONS):
    """Models for today's table: per horizon, the calibrator from the latest slice (inner model trained before it) and
    the final model trained on every settled row."""
    last = int(df["dpos"].max())
    out = {}
    for h in horizons:
        settled_end = last - h                      # last position whose h-day label is known
        cal = df[(df["dpos"] > settled_end - C.CAL_DAYS) & (df["dpos"] <= settled_end) & df[f"up_{h}"].notna()]
        inner = fit(df[df["dpos"] <= train_cutoff(int(cal["dpos"].min()), h)], h)
        platt = Calibrator().fit(raw_prob(inner, cal), cal[f"up_{h}"])
        out[h] = (fit(df, h), platt)
    return out

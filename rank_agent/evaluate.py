"""Common out-of-sample metrics for experiments: per horizon rank IC, top-minus-bottom decile spread, and the
non-overlapping top-10 basket Sharpe after costs. Shared by experiments and the report."""
import numpy as np
import pandas as pd

from rank_agent import config as C
from rank_agent import model as Mdl
from rank_agent import report


def metrics(df, oos, W):
    d = df.join(oos, how="inner")
    out = {}
    for h in C.HORIZONS:
        x = d[d[f"ret_{h}"].notna()].copy()
        m = Mdl.eval_frame(x, h)
        x["dec"] = x.groupby("dpos")[f"pred_ex_{h}"].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
        topd = x[x["dec"] == 9][f"ret_{h}"].mean()
        botd = x[x["dec"] == 0][f"ret_{h}"].mean()
        B = report.baskets(d, W, h)
        st = report._stats(B["top10"], h)
        su = report._stats(B["universe"], h)
        out[h] = {"ic": m.get("ic"), "spread": round(float(topd - botd), 5), "top10_sharpe": round(float(st.get("sharpe", np.nan)), 3),
                  "top10_cagr": round(float(st.get("cagr", np.nan)), 4), "univ_sharpe": round(float(su.get("sharpe", np.nan)), 3),
                  "univ_cagr": round(float(su.get("cagr", np.nan)), 4)}
    out["avg_ic"] = round(float(np.mean([out[h]["ic"] for h in C.HORIZONS])), 4)
    out["avg_spread"] = round(float(np.mean([out[h]["spread"] for h in C.HORIZONS])), 5)
    out["avg_top10_sharpe"] = round(float(np.mean([out[h]["top10_sharpe"] for h in C.HORIZONS])), 3)
    return out


def fmt(m):
    return " | ".join(f"h{h}: IC {m[h]['ic']:+.4f} spread {m[h]['spread'] * 100:+.2f}% Sharpe {m[h]['top10_sharpe']:.2f}"
                      for h in C.HORIZONS) + f" || avg IC {m['avg_ic']:+.4f} spread {m['avg_spread'] * 100:+.2f}% Sharpe {m['avg_top10_sharpe']:.2f}"


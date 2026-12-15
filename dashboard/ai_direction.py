"""AI Direction page (read-only): one row per stock with the chance it closes higher (Up %) or lower (Down %) than the
next-day open after costs, the call, projected high / low, hold, sell date and stop-loss. Reads ai_direction/data/
(written by  python -m ai_direction run ); never trades."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parent.parent / "ai_direction" / "data"
SHOW = ["Symbol", "Entry date", "Buy price", "Projected high", "Projected low", "Hold (days)", "Sell date", "Stop-loss",
        "Up %", "Down %", "Call", "Expected return %", "Confidence note"]


@st.cache_data(ttl=300, show_spinner=False)
def _load(stamp):
    latest = DATA / "latest.csv"
    t = pd.read_csv(latest) if latest.exists() else pd.DataFrame()
    v = json.loads((DATA / "validation.json").read_text()) if (DATA / "validation.json").exists() else {}
    return t, v


def view(t, sort_by="Up %", ascending=False):
    """The display table, sorted (used by the page and the test)."""
    cols = [c for c in SHOW if c in t.columns]
    v = t[cols].copy()
    if sort_by in v.columns:
        v = v.sort_values([sort_by, "Symbol"], ascending=[ascending, True], kind="stable")
    return v.reset_index(drop=True)


def render_ai_direction():
    stamp = max([p.stat().st_mtime for p in DATA.glob("*") if p.is_file()] or [0])
    t, val = _load(stamp)
    st.subheader("AI Direction · up or down, and how confident")
    st.caption("Research only: display view, never places orders, and the live strategy does not use it. Up = the close on "
               "the sell date is above the next-day open (9:00 AM CT) after 0.2% costs; Down % = 100 − Up %. "
               "Call: Up at 55% or more, Down at 45% or less, otherwise No clear call. Not investment advice.")
    if t.empty:
        st.info("No table yet. Run  python -m ai_direction run  on the Mac mini.")
        return
    counts = t["Call"].value_counts()
    c = st.columns(5)
    c[0].metric("As of close", str(t["As of"].iloc[0]))
    c[1].metric("Stocks", len(t))
    c[2].metric("Up calls", int(counts.get("Up", 0)))
    c[3].metric("Down calls", int(counts.get("Down", 0)))
    c[4].metric("No clear call", int(counts.get("No clear call", 0)))
    if val.get("horizons"):
        worse = [h for h, x in val["horizons"].items() if x["brier_calibrated"] >= x["brier_constant_base"]]
        if len(worse) == len(val["horizons"]):
            st.warning("Walk-forward test " + val.get("oos_from", "")[:4] + "–" + val.get("oos_to", "")[:4] +
                       ": the calibrated probabilities were no more accurate than simply using the historical share of "
                       "up moves, and stocks called Down did not fall more often than stocks called Up. Treat the "
                       "Up % / Down % as close to each stock's base rate, not as a reliable forecast.")
    s1, s2, s3 = st.columns([2, 2, 3])
    sort_by = s1.selectbox("Sort by", ["Up %", "Down %", "Symbol", "Expected return %", "Hold (days)"], index=0)
    order = s2.radio("Order", ["Highest first", "Lowest first"], horizontal=True)
    calls = s3.multiselect("Show calls", ["Up", "Down", "No clear call"], default=["Up", "Down", "No clear call"])
    tt = t[t["Call"].isin(calls)] if calls else t
    v = view(tt, sort_by, ascending=(order == "Lowest first"))
    money = st.column_config.NumberColumn(format="$%.2f")
    st.dataframe(v, hide_index=True, width="stretch", height=640, column_config={
        "Buy price": money, "Projected high": money, "Projected low": money, "Stop-loss": money,
        "Up %": st.column_config.NumberColumn(format="%.1f%%"), "Down %": st.column_config.NumberColumn(format="%.1f%%"),
        "Expected return %": st.column_config.NumberColumn(format="%+.2f%%")})
    st.caption("Buy price = the entry day's open; until that open is known it is estimated by the last close. Projected "
               "high / low = the typical (median) highest and lowest price during the hold, from the stock's own history "
               "scaled by its current typical daily range, capped per hold. Sell date = close of the last day of the hold "
               "(an earlier sale if the stop-loss is hit). Expected return = average past net return of out-of-sample "
               "predictions with a similar Up %. Click a column header to sort as well.")
    if val.get("horizons"):
        with st.expander("How accurate were the probabilities in testing (walk-forward, out of sample)", expanded=False):
            rows = []
            for h, x in val["horizons"].items():
                rows.append({"Hold (days)": int(h), "Base rate up %": round(x["base_up"] * 100, 1),
                             "Brier raw": x["brier_raw"], "Brier calibrated": x["brier_calibrated"],
                             "Brier base rate": x["brier_constant_base"], "AUC": x["auc_raw"],
                             "Raw model > 50% share %": round(x["raw_share_above_50"] * 100, 1)})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption("Brier = average squared error of the probability (lower is better). AUC 0.5 = no skill.")
            h = st.selectbox("Calibration table for hold (days)", list(val["horizons"]), index=0)
            cal = pd.DataFrame(val["horizons"][h]["calibration"]["calibrated"])
            st.dataframe(cal.rename(columns={"bin": "Up % bin", "n": "Predictions", "predicted": "Mean predicted up",
                                             "actual": "Actual up share"}), hide_index=True, width="stretch")
            calls = pd.DataFrame(val["horizons"][h]["calls"]).T
            st.dataframe(calls.rename(columns={"n": "Predictions", "share": "Share", "mean_p": "Mean Up prob",
                                               "up_rate": "Actual up share", "mean_ret": "Mean net return"}),
                         width="stretch")

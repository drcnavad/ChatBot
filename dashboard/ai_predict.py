"""AI Predict tab (read-only): the rank_agent's latest daily ranking (every stock in rank order with best hold period,
entry, exit, win probability, expected return and realized P/L of its past predictions), the model's track record and
the agent self-improvement log. Reads only rank_agent/data/ files; never trades. Refresh: python -m rank_agent run."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parent.parent / "rank_agent" / "data"


@st.cache_data(ttl=300)
def _load(stamp):
    files = sorted((DATA / "rankings").glob("*.csv"))
    R = pd.read_csv(files[-1]) if files else pd.DataFrame()
    j = pd.read_csv(DATA / "journal.csv") if (DATA / "journal.csv").exists() else pd.DataFrame()
    reg = json.loads((DATA / "registry.json").read_text()) if (DATA / "registry.json").exists() else {}
    tr = json.loads((DATA / "track_record.json").read_text()) if (DATA / "track_record.json").exists() else {}
    log = []
    if (DATA / "actions_log.jsonl").exists():
        log = [json.loads(x) for x in (DATA / "actions_log.jsonl").read_text().splitlines() if x.strip()]
    rep = (DATA / "report.md").read_text() if (DATA / "report.md").exists() else ""
    return R, j, reg, tr, log, rep


def _past(j):
    if j.empty or "actual_return" not in j:
        return pd.DataFrame(columns=["symbol", "Past preds", "Past win %", "Past avg P/L %"])
    s = j[j["actual_return"].notna() & j["is_best"].astype(str).str.lower().isin(["true", "1"])]
    g = s.groupby("symbol")
    return pd.DataFrame({"Past preds": g.size(), "Past win %": g["actual_win"].mean() * 100,
                         "Past avg P/L %": g["actual_return"].mean() * 100}).reset_index()


def render_ai_predict():
    stamp = max([p.stat().st_mtime for p in DATA.rglob("*") if p.is_file()] or [0])
    R, j, reg, tr, log, rep = _load(stamp)
    st.subheader("AI Predict · self-learning ranking agent")
    st.caption("Research only: the agent never places orders and the live strategy does not use it. Returns are net of "
               "0.1% per side; entry = next session. Not investment advice.")
    if R.empty:
        st.info("No ranking yet. Run 'python -m rank_agent train' then 'python -m rank_agent run' on the Mac mini.")
        return
    cur = next((m for m in reg.get("models", []) if m["id"] == reg.get("current")), {})
    if "entry_date" not in R:      # rankings written before Dec 13 afternoon: derive the dates from the NYSE calendar
        from backtest_engine import next_sessions
        from rank_agent import config as _C0
        nxt = next_sessions(pd.Timestamp(R["as_of"].iloc[0]), _C0.MAX_HORIZON + 1)
        R["entry_date"] = str(nxt[0].date())
        R["sell_date"] = [str(nxt[int(h) - 1].date()) for h in R["best_horizon"]]
    for col, default in (("vol_excluded", False), ("rank_score", float("nan")), ("fill_prob", 1.0), ("expected_exit_price", float("nan")), ("target_pct", float("nan")), ("stop_pct", float("nan"))):
        if col not in R:           # ranking written before the Dec 13 entry-price fix
            R[col] = default
    import sector_mapping as _sm      # live do-not-buy list + the agent's bad-data exclusions: never shown as picks
    from rank_agent import config as _C
    drop = set(_sm.do_not_buy) | set(_C.BAD_DATA_EXCLUDE)
    excluded_now = sorted(set(R["symbol"]) & drop)
    R = R[~R["symbol"].isin(drop)].copy()
    R["rank"] = range(1, len(R) + 1)
    st.markdown("#### Top 10 buyable")
    st.caption("The agent's 10 highest-ranked stocks. Do-not-buy stocks and stocks with bad price data are excluded from "
               "the ranking. Buy on the entry day (next trading session); planned sell = close after the best hold period. "
               "Entry = the price the plan buys at (next open is estimated by the last close); Exp. return and Expected sell "
               "price both come from that entry, net of 0.2% costs. Fill chance = how often that entry order filled in past "
               "model-positive signals (a pullback / breakout order may not fill; the rank counts an unfilled order as 0). "
               "Target and stop are capped per hold period (see Full ranking note). Research only: the agent does not "
               "trade and the live Friday strategy is unchanged.")
    B = R.head(10)
    money = lambda v: "" + chr(36) + format(v, ",.2f")
    STYLE = {"market": "Next open", "pullback": "Pullback limit", "breakout": "Breakout stop"}
    EXIT = {"time": "Time exit", "target_stop": "Target/stop, else time"}
    pct = lambda frac: (frac * 100).map("{:+.1f}%".format)
    st.dataframe(pd.DataFrame({
        "Rank": B["rank"], "Symbol": B["symbol"], "Best hold": B["horizon_name"],
        "Entry day": B["entry_date"], "Entry style": B["entry_style"].map(STYLE), "Entry price": B["entry_price"].map(money),
        "Fill chance %": (B["fill_prob"] * 100).round(0),
        "Planned sell": B["sell_date"], "Expected sell price": B["expected_exit_price"].map(money),
        "Exp. return % (from entry)": (B["expected_return"] * 100).round(2),
        "Target": B["target"].map(money) + " (" + pct(B["target_pct"]) + ")",
        "Stop": B["stop"].map(money) + " (-" + (B["stop_pct"] * 100).map("{:.1f}%".format) + ")",
        "Exit rule": B["exit_style"].map(EXIT),
        "Win prob %": (B["win_prob"] * 100).round(1), "Confidence": B["confidence"]}), hide_index=True, width='stretch')
    if excluded_now:
        st.caption("Excluded from this ranking (do-not-buy or bad data): " + ", ".join(excluded_now))
    st.markdown("#### Full ranking")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ranking as of", str(R["as_of"].iloc[0]))
    c2.metric("Stocks ranked", len(R))
    c3.metric("Model", cur.get("id", "?"), help=cur.get("reason", ""))
    c4.metric("Scored predictions", tr.get("scored", 0))
    tc = " / ".join(f"+{_C.target_cap(h) * 100:g}%" for h in _C.HORIZONS)
    sc = " / ".join(f"-{_C.stop_cap(h) * 100:g}%" for h in _C.HORIZONS)
    st.caption(f"Target / stop = robust ATR (median daily range) x sqrt(hold days), capped per hold period: target at most {tc} "
               f"and stop at most {sc} for " + " / ".join(str(h) for h in _C.HORIZONS) + f"-day holds, and never below {_C.BAND_FLOOR * 100:g}% of the cap. "
               "Rank = fill chance x expected return from the entry price, per hold day; the most volatile 20% of stocks (63-day volatility) are ranked last.")
    T = R.merge(_past(j), on="symbol", how="left")
    view = pd.DataFrame({
        "Rank": T["rank"], "Symbol": T["symbol"], "Best hold": T["horizon_name"],
        "Entry": T["entry_style"].map(STYLE) + " $" + T["entry_price"].map("{:,.2f}".format),
        "Fill chance %": (T["fill_prob"] * 100).round(0),
        "Expected sell $": T["expected_exit_price"], "Exp. return % (from entry)": (T["expected_return"] * 100).round(2),
        "Target $": T["target"], "Stop $": T["stop"], "Exit": T["exit_style"].map(EXIT),
        "Win prob %": (T["win_prob"] * 100).round(1), "Too volatile": T["vol_excluded"] if "vol_excluded" in T else False,
        "Confidence": T["confidence"], "Past preds": T["Past preds"].fillna(0).astype(int),
        "Past win %": T["Past win %"].round(1), "Past avg P/L %": T["Past avg P/L %"].round(2),
        "Entry day": T["entry_date"], "Planned sell": T["sell_date"],
        "Why": T["top_reasons"]})
    st.dataframe(view, hide_index=True, width='stretch', height=560)
    with st.expander("Track record of live predictions (filled in as hold periods end)", expanded=False):
        if not tr.get("scored"):
            st.write("No prediction has reached the end of its hold period yet.")
        else:
            st.write("Best-horizon picks overall:", tr.get("best_overall"))
            st.dataframe(pd.DataFrame(tr.get("by_rank_bucket", {})).T, width='stretch')
            st.dataframe(pd.DataFrame(tr.get("by_horizon", {})).T, width='stretch')
            st.dataframe(pd.DataFrame(tr.get("calibration", {})).T, width='stretch')
    with st.expander("Agent self-improvement log", expanded=True):
        if not log:
            st.write("No actions logged yet.")
        for e in reversed(log[-60:]):
            icon = {"promoted": "✅", "rejected": "⛔", "refreshed": "🔄", "retrain": "🧠", "features_changed": "🧩",
                    "horizon_changes": "⏱️", "horizon_switch": "🔀", "scored": "📊", "backtest": "📈", "ranked": "🏁",
                    "experiment": "🧪", "experiment_kept": "🧪✅", "experiment_rejected": "🧪⛔", "forward_paper": "📒"}.get(e.get("event"), "•")
            st.markdown(f"{icon} **{e.get('time_ct')} · {e.get('event')}** · {e.get('summary', '')}".replace("$", "\\$"))
            extra = {k: v for k, v in e.items() if k not in ("time_ct", "event", "summary")}
            if extra and e.get("event") in ("promoted", "rejected", "refreshed", "features_changed", "horizon_changes", "retrain",
                                                 "experiment", "experiment_kept", "experiment_rejected", "horizon_switch"):
                with st.popover("details"):
                    st.json(extra)
    if rep:
        with st.expander("Walk-forward backtest report", expanded=False):
            st.markdown(rep.replace("$", "\\$"))


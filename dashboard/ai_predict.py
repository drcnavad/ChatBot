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
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ranking as of", str(R["as_of"].iloc[0]))
    c2.metric("Stocks ranked", len(R))
    c3.metric("Model", cur.get("id", "?"), help=cur.get("reason", ""))
    c4.metric("Scored predictions", tr.get("scored", 0))
    T = R.merge(_past(j), on="symbol", how="left")
    view = pd.DataFrame({
        "Rank": T["rank"], "Symbol": T["symbol"], "Best hold": T["horizon_name"],
        "Entry": T["entry_style"].map({"market": "Next open", "pullback": "Pullback limit", "breakout": "Breakout stop"})
        + " $" + T["entry_price"].map("{:,.2f}".format),
        "Target $": T["target"], "Stop $": T["stop"], "Exit": T["exit_style"].map({"time": "Time exit", "target_stop": "Target/stop, else time"}),
        "Win prob %": (T["win_prob"] * 100).round(1), "Exp. return %": (T["expected_return"] * 100).round(2),
        "Confidence": T["confidence"], "Past preds": T["Past preds"].fillna(0).astype(int),
        "Past win %": T["Past win %"].round(1), "Past avg P/L %": T["Past avg P/L %"].round(2),
        "Do-not-buy": T["do_not_buy"].map({True: "blocked", False: ""}), "Why": T["top_reasons"]})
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
                    "horizon_changes": "⏱️", "scored": "📊", "backtest": "📈", "ranked": "🏁"}.get(e.get("event"), "•")
            st.markdown(f"{icon} **{e.get('time_ct')} · {e.get('event')}** · {e.get('summary', '')}".replace("$", "\\$"))
            extra = {k: v for k, v in e.items() if k not in ("time_ct", "event", "summary")}
            if extra and e.get("event") in ("promoted", "rejected", "refreshed", "features_changed", "horizon_changes", "retrain"):
                with st.popover("details"):
                    st.json(extra)
    if rep:
        with st.expander("Walk-forward backtest report", expanded=False):
            st.markdown(rep.replace("$", "\\$"))


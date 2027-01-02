"""Purpose: the FL-IDS dashboard. Shows the alerts stored by the alert engine, live and offline.

Run (from the repo root):
    streamlit run dashboard/app.py
Start the alert engine in a second terminal (python -m alerts.alert_engine) and the page
updates by itself. Only local files are used, so no internet connection is needed.
"""
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

import config
from alerts.severity_rules import LEVELS

SEVERITY_COLOURS = {"Low": "#2a9d8f", "Medium": "#e9c46a", "High": "#e76f51", "Critical": "#b00020"}

st.set_page_config(page_title="FL-IDS Dashboard", page_icon="🛡️", layout="wide")


def load(query):
    if not Path(config.ALERT_DB_PATH).exists():
        return pd.DataFrame()
    conn = sqlite3.connect(config.ALERT_DB_PATH, timeout=10)
    try:
        return pd.read_sql_query(query, conn)
    except Exception:
        return pd.DataFrame()
    finally:
        conn.close()


def colour_severity(value):
    c = SEVERITY_COLOURS.get(value)
    return f"background-color: {c}; color: {'black' if value == 'Medium' else 'white'}" if c else ""


def render(severities, families, rows):
    alerts = load("SELECT * FROM alerts ORDER BY id")
    batches = load("SELECT * FROM batches ORDER BY id")
    if batches.empty:
        st.info("No data yet. In another terminal run:  python -m alerts.alert_engine")
        return

    flows = int(batches["flows"].sum())
    n_alerts = int(batches["alerts"].sum())
    attacks = int(batches["true_attack"].sum())
    benign = int(batches["true_benign"].sum())
    detected = int(batches["detected"].sum())
    false_alarms = int(batches["false_alarms"].sum())
    urgent = int((alerts["severity_rank"] >= 2).sum()) if not alerts.empty else 0

    c = st.columns(5)
    c[0].metric("Flows scanned", f"{flows:,}")
    c[1].metric("Alerts raised", f"{n_alerts:,}")
    c[2].metric("High + Critical", f"{urgent:,}")
    c[3].metric("Detection rate", f"{detected / attacks:.1%}" if attacks else "n/a",
                help="Share of real attacks that raised an alert (replay mode, true labels known).")
    c[4].metric("False alarm rate", f"{false_alarms / benign:.1%}" if benign else "n/a",
                help="Share of normal flows that raised an alert.")

    if alerts.empty:
        st.success("No alerts so far. Traffic looks normal.")
        return

    shown = alerts[alerts["severity"].isin(severities) & alerts["family"].isin(families)]

    left, mid, right = st.columns(3)
    with left:
        st.subheader("Alerts by attack family")
        st.bar_chart(shown["family"].value_counts())
    with mid:
        st.subheader("Alerts by severity")
        by_sev = shown["severity"].value_counts().reindex(LEVELS).fillna(0).astype(int)
        try:
            import altair as alt
            st.altair_chart(alt.Chart(by_sev.rename("alerts").rename_axis("severity").reset_index())
                            .mark_bar().encode(
                                x=alt.X("severity:N", sort=LEVELS, title=None),
                                y=alt.Y("alerts:Q", title=None),
                                color=alt.Color("severity:N", legend=None, scale=alt.Scale(
                                    domain=LEVELS, range=[SEVERITY_COLOURS[k] for k in LEVELS]))),
                            width="stretch")
        except Exception:
            st.bar_chart(by_sev)
    with right:
        st.subheader("Alerts over time")
        per_batch = batches.set_index("id")["alerts"]
        st.line_chart(per_batch)
        st.caption("Alerts per scanned batch of flows.")

    st.subheader(f"Latest alerts ({len(shown):,} match the filters)")
    table = (shown.sort_values("id", ascending=False).head(rows)
             [["ts", "flow_id", "severity", "family", "score", "confidence", "reason", "true_label"]]
             .rename(columns={"ts": "time", "flow_id": "flow", "true_label": "actual (demo only)"}))
    try:
        st.dataframe(table.style.map(colour_severity, subset=["severity"])
                     .format({"score": "{:.3f}", "confidence": "{:.2f}"}),
                     hide_index=True)
    except Exception:
        st.dataframe(table, hide_index=True)


st.title("🛡️ Federated Learning Intrusion Detection System")
st.caption("Alerts from the federated model. Runs fully offline from local files.")

with st.sidebar:
    st.header("View")
    refresh = st.slider("Refresh every (seconds)", 1, 10, 2)
    severities = st.multiselect("Severity", LEVELS, default=LEVELS)
    known = load("SELECT DISTINCT family FROM alerts")
    family_options = sorted(known["family"].tolist()) if not known.empty else []
    families = st.multiselect("Attack family", family_options, default=family_options)
    rows = st.slider("Rows in the alert table", 10, 200, 25)
    st.divider()
    st.caption(f"Alert log: {config.ALERT_DB_PATH.name}")

st.fragment(run_every=refresh)(lambda: render(severities, families or family_options, rows))()

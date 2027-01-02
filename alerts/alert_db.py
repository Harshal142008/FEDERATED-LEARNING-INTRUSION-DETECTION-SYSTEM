"""Purpose: the local SQLite alert log (one file, no server, no internet).

Two tables:
  alerts   one row per alert raised
  batches  one row per group of flows that was scanned (lets the dashboard show totals,
           detection rate and false alarm rate, not only the alerts)
"""
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    flow_id INTEGER,
    family TEXT NOT NULL,
    score REAL,
    confidence REAL,
    severity TEXT NOT NULL,
    severity_rank INTEGER NOT NULL,
    reason TEXT,
    true_label TEXT,
    is_false_alarm INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS batches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    flows INTEGER,
    alerts INTEGER,
    true_attack INTEGER DEFAULT 0,
    true_benign INTEGER DEFAULT 0,
    detected INTEGER DEFAULT 0,
    false_alarms INTEGER DEFAULT 0
);
"""


def connect(path=None):
    path = Path(path or config.ALERT_DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.executescript(SCHEMA)
    return conn


def add_alerts(conn, rows):
    """rows: list of dicts with the alert fields."""
    conn.executemany(
        "INSERT INTO alerts (ts, flow_id, family, score, confidence, severity, severity_rank,"
        " reason, true_label, is_false_alarm) VALUES (:ts, :flow_id, :family, :score,"
        " :confidence, :severity, :severity_rank, :reason, :true_label, :is_false_alarm)", rows)


def add_batch(conn, ts, flows, alerts, true_attack=0, true_benign=0, detected=0, false_alarms=0):
    conn.execute(
        "INSERT INTO batches (ts, flows, alerts, true_attack, true_benign, detected, false_alarms)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        (ts, flows, alerts, true_attack, true_benign, detected, false_alarms))

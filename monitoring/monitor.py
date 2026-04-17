"""
monitor.py
Logging, audit trail, and feedback loop for the EarlyAssist system.

Stores:
    - Every prediction with timestamp
    - Human approval decisions
    - Intervention outcomes (accepted / rejected / defaulted)
    - Model drift metrics

Uses SQLite for simplicity (swap to PostgreSQL/DynamoDB in production).
"""

import sqlite3
import json
import datetime
from pathlib import Path
from dataclasses import dataclass

DB_PATH = Path(__file__).parent / "earlyassist_audit.db"


# ──────────────────────────────────────────────────────────────────────────────
# DATABASE SETUP
# ──────────────────────────────────────────────────────────────────────────────

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id     TEXT NOT NULL,
    risk_score      INTEGER,
    risk_probability REAL,
    risk_category   TEXT,
    model_votes     TEXT,          -- JSON
    top_factors     TEXT,          -- JSON
    intervention    TEXT,          -- JSON
    created_at      TEXT,
    session_id      TEXT
);

CREATE TABLE IF NOT EXISTS human_decisions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id   INTEGER REFERENCES predictions(id),
    customer_id     TEXT,
    decision        TEXT,          -- "approved" | "rejected" | "modified"
    modified_action TEXT,
    reviewer_id     TEXT,
    notes           TEXT,
    decided_at      TEXT
);

CREATE TABLE IF NOT EXISTS outcomes (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id     TEXT NOT NULL,
    prediction_date TEXT,
    intervention_sent TEXT,
    customer_response TEXT,        -- "accepted" | "ignored" | "called_back"
    defaulted_within_30d INTEGER,  -- 1 / 0 (filled after 30 days)
    outcome_recorded_at TEXT
);

CREATE TABLE IF NOT EXISTS model_metrics (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    metric_name     TEXT,
    metric_value    REAL,
    cohort_date     TEXT,
    recorded_at     TEXT
);
"""


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_connection() as conn:
        conn.executescript(SCHEMA)


# ──────────────────────────────────────────────────────────────────────────────
# AUDIT LOGGER
# ──────────────────────────────────────────────────────────────────────────────

class AuditLogger:
    """Logs predictions and decisions to the audit database."""

    def __init__(self):
        init_db()

    # ── Log prediction ────────────────────────────────────────────────────────
    def log_prediction(
        self,
        customer_id: str,
        risk_score: int,
        risk_probability: float,
        risk_category: str,
        model_votes: dict,
        top_factors: list[dict],
        intervention: dict,
        session_id: str = "api",
    ) -> int:
        with get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO predictions
                    (customer_id, risk_score, risk_probability, risk_category,
                     model_votes, top_factors, intervention, created_at, session_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    customer_id, risk_score, risk_probability, risk_category,
                    json.dumps(model_votes),
                    json.dumps(top_factors),
                    json.dumps(intervention),
                    datetime.datetime.utcnow().isoformat(),
                    session_id,
                ),
            )
            return cursor.lastrowid

    # ── Log human decision ────────────────────────────────────────────────────
    def log_human_decision(
        self,
        prediction_id: int,
        customer_id: str,
        decision: str,          # "approved" | "rejected" | "modified"
        modified_action: str | None = None,
        reviewer_id: str = "human_reviewer",
        notes: str = "",
    ) -> int:
        with get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO human_decisions
                    (prediction_id, customer_id, decision, modified_action,
                     reviewer_id, notes, decided_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prediction_id, customer_id, decision, modified_action,
                    reviewer_id, notes,
                    datetime.datetime.utcnow().isoformat(),
                ),
            )
            return cursor.lastrowid

    # ── Log outcome (feedback loop) ───────────────────────────────────────────
    def log_outcome(
        self,
        customer_id: str,
        prediction_date: str,
        intervention_sent: str,
        customer_response: str,          # "accepted" | "ignored" | "called_back"
        defaulted_within_30d: int | None = None,
    ) -> int:
        with get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO outcomes
                    (customer_id, prediction_date, intervention_sent,
                     customer_response, defaulted_within_30d, outcome_recorded_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    customer_id, prediction_date, intervention_sent,
                    customer_response, defaulted_within_30d,
                    datetime.datetime.utcnow().isoformat(),
                ),
            )
            return cursor.lastrowid

    # ── Log metric ────────────────────────────────────────────────────────────
    def log_metric(self, name: str, value: float, cohort_date: str | None = None):
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO model_metrics (metric_name, metric_value, cohort_date, recorded_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    name, value,
                    cohort_date or datetime.date.today().isoformat(),
                    datetime.datetime.utcnow().isoformat(),
                ),
            )

    # ── Retrieve recent predictions ───────────────────────────────────────────
    def recent_predictions(self, limit: int = 50) -> list[dict]:
        with get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    # ── Feedback summary ──────────────────────────────────────────────────────
    def feedback_summary(self) -> dict:
        with get_connection() as conn:
            total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            high  = conn.execute(
                "SELECT COUNT(*) FROM predictions WHERE risk_category='High'"
            ).fetchone()[0]
            approved = conn.execute(
                "SELECT COUNT(*) FROM human_decisions WHERE decision='approved'"
            ).fetchone()[0]
            outcomes = conn.execute(
                "SELECT customer_response, COUNT(*) AS cnt FROM outcomes GROUP BY customer_response"
            ).fetchall()
            defaults = conn.execute(
                "SELECT SUM(defaulted_within_30d) FROM outcomes WHERE defaulted_within_30d IS NOT NULL"
            ).fetchone()[0] or 0

        return {
            "total_predictions": total,
            "high_risk_count": high,
            "human_approved_count": approved,
            "outcome_breakdown": {row["customer_response"]: row["cnt"] for row in outcomes},
            "confirmed_defaults": int(defaults),
        }

    # ── Pending human approvals ───────────────────────────────────────────────
    def pending_approvals(self) -> list[dict]:
        """Predictions requiring human review that haven't been decided yet."""
        with get_connection() as conn:
            rows = conn.execute(
                """
                SELECT p.*
                FROM predictions p
                LEFT JOIN human_decisions h ON p.id = h.prediction_id
                WHERE p.risk_category IN ('High', 'Medium')
                  AND h.id IS NULL
                ORDER BY p.risk_score DESC, p.id DESC
                LIMIT 100
                """
            ).fetchall()
        return [dict(r) for r in rows]


# ──────────────────────────────────────────────────────────────────────────────
# MAIN (demo)
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logger = AuditLogger()

    # Simulate a log entry
    pid = logger.log_prediction(
        customer_id="CUST99999",
        risk_score=83,
        risk_probability=0.83,
        risk_category="High",
        model_votes={"xgboost": 0.82, "lightgbm": 0.85},
        top_factors=[{"feature": "income_drop_ratio", "shap_value": 0.31}],
        intervention={"primary_action": "relationship_manager_escalation"},
    )
    print(f"Logged prediction ID: {pid}")

    did = logger.log_human_decision(
        prediction_id=pid,
        customer_id="CUST99999",
        decision="approved",
        reviewer_id="RM_001",
        notes="Verified income drop via salary slip. Escalating.",
    )
    print(f"Logged decision ID  : {did}")

    oid = logger.log_outcome(
        customer_id="CUST99999",
        prediction_date=datetime.date.today().isoformat(),
        intervention_sent="relationship_manager_escalation",
        customer_response="accepted",
        defaulted_within_30d=0,
    )
    print(f"Logged outcome ID   : {oid}")

    summary = logger.feedback_summary()
    print(f"\nFeedback summary: {summary}")

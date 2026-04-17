"""
stream_simulator.py
Simulates a streaming customer risk timeline.

Shows how a customer's risk score evolves month-over-month
as their financial situation changes — mimicking a Kafka/Kinesis stream.

Can be used:
  - Standalone (generates a CSV timeline for any customer)
  - In the Streamlit dashboard for live risk animation
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import datetime
import time
from dataclasses import dataclass
from typing import Generator
from models.risk_scorer import RiskScorer

SCORER = RiskScorer()

# ──────────────────────────────────────────────────────────────────────────────
# EVENT TYPES that can happen to a customer over time
# ──────────────────────────────────────────────────────────────────────────────

LIFE_EVENTS = {
    "income_shock":   {"income_drop_ratio": 0.45, "emi_to_income_ratio_mul": 1.8,  "label": "💸 Income Shock"},
    "job_loss":       {"income_drop_ratio": 0.80, "employment_type": "Unemployed", "label": "❌ Job Loss"},
    "loan_taken":     {"active_loans_add": 1,      "debt_to_income_mul": 1.3,      "label": "🏦 New Loan Taken"},
    "spending_binge": {"spending_spike_ratio": 1.9, "savings_depletion_rate": 0.4, "label": "🛍️ Spending Binge"},
    "missed_payment": {"late_payment_count_add": 1, "days_past_due": 12,           "label": "⚠️ Missed Payment"},
    "recovery":       {"income_drop_ratio": 0.0,   "late_payment_count_set": 0,    "label": "✅ Income Recovery"},
    "emi_restructure":{"emi_to_income_ratio_mul": 0.70,                             "label": "🔄 EMI Restructured"},
    "loan_paid_off":  {"active_loans_add": -1,     "debt_to_income_mul": 0.80,     "label": "💚 Loan Paid Off"},
    "normal":         {                                                              "label": "📅 Stable Month"},
}

# ──────────────────────────────────────────────────────────────────────────────
# DATA CLASSES
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class TimelinePoint:
    month: int
    date: str
    risk_score: int
    risk_category: str
    risk_probability: float
    event: str
    event_label: str
    customer_snapshot: dict

    def to_dict(self):
        return {
            "month": self.month,
            "date": self.date,
            "risk_score": self.risk_score,
            "risk_category": self.risk_category,
            "risk_probability": self.risk_probability,
            "event": self.event,
            "event_label": self.event_label,
        }


# ──────────────────────────────────────────────────────────────────────────────
# SIMULATOR
# ──────────────────────────────────────────────────────────────────────────────

class StreamSimulator:
    """
    Simulates month-by-month risk score evolution for a customer.

    Supports two modes:
      - batch:     Returns full timeline as a list (for charts)
      - streaming: Yields one point at a time with configurable delay (live demo)
    """

    def __init__(self, seed: int = 42):
        SCORER.load()
        self.rng = np.random.default_rng(seed)

    # ── Batch simulation ──────────────────────────────────────────────────────
    def simulate(
        self,
        customer: dict,
        months: int = 12,
        scenario: str = "gradual_stress",
        intervention_month: int | None = None,
    ) -> list[TimelinePoint]:
        """
        Simulate `months` months of risk evolution.

        scenario options:
          - "gradual_stress"   : Slow deterioration → crisis → intervention
          - "sudden_shock"     : Sudden income shock → recovery
          - "stacking_trap"    : Progressive loan stacking
          - "success_story"    : Intervention works, customer recovers
          - "random_walk"      : Random events each month
        """
        timeline: list[TimelinePoint] = []
        state = dict(customer)
        event_sequence = self._get_event_sequence(scenario, months, intervention_month)

        base_date = datetime.date.today().replace(day=1) - datetime.timedelta(days=months * 30)

        for month_idx, event_key in enumerate(event_sequence, 1):
            state = self._apply_event(state, event_key)
            state = self._add_natural_noise(state)

            try:
                result = SCORER.score(state)
            except Exception:
                continue

            month_date = base_date + datetime.timedelta(days=(month_idx - 1) * 30)
            event_label = LIFE_EVENTS.get(event_key, {}).get("label", "📅 Stable Month")

            timeline.append(TimelinePoint(
                month=month_idx,
                date=month_date.strftime("%b %Y"),
                risk_score=result.risk_score,
                risk_category=result.risk_category,
                risk_probability=result.risk_probability,
                event=event_key,
                event_label=event_label,
                customer_snapshot=dict(state),
            ))

        return timeline

    # ── Streaming generator (for real-time display) ───────────────────────────
    def stream(
        self,
        customer: dict,
        months: int = 12,
        scenario: str = "gradual_stress",
        delay_seconds: float = 0.5,
    ) -> Generator[TimelinePoint, None, None]:
        """
        Yields one TimelinePoint at a time with a configurable delay.
        Use this in Streamlit with st.empty() + time.sleep() for live updates.
        """
        timeline = self.simulate(customer, months=months, scenario=scenario)
        for point in timeline:
            yield point
            time.sleep(delay_seconds)

    # ── Scenario event sequences ──────────────────────────────────────────────
    def _get_event_sequence(
        self, scenario: str, months: int, intervention_month: int | None
    ) -> list[str]:

        if scenario == "gradual_stress":
            seq = (
                ["normal"] * 2
                + ["spending_binge"]
                + ["normal"]
                + ["missed_payment"]
                + ["loan_taken"]
                + ["income_shock"]
                + ["missed_payment"]
                + ["normal"] * (months - 8)
            )
        elif scenario == "sudden_shock":
            mid = months // 2
            seq = ["normal"] * (mid - 1) + ["job_loss"] + ["missed_payment"] + ["recovery"] + ["normal"] * (months - mid - 2)
        elif scenario == "stacking_trap":
            seq = ["normal", "loan_taken", "normal", "loan_taken", "spending_binge",
                   "loan_taken", "missed_payment", "missed_payment"] + ["normal"] * (months - 8)
        elif scenario == "success_story":
            int_m = intervention_month or (months // 2)
            seq = (["normal"] * 2 + ["income_shock", "missed_payment", "loan_taken"]
                   + ["normal"] * max(0, int_m - 5)
                   + ["emi_restructure", "recovery", "loan_paid_off"]
                   + ["normal"] * max(0, months - int_m - 3))
        else:   # random_walk
            choices = list(LIFE_EVENTS.keys())
            weights = [0.40, 0.05, 0.08, 0.08, 0.08, 0.10, 0.05, 0.06, 0.10]
            weights = weights[:len(choices)]
            weights = [w / sum(weights) for w in weights]
            seq = list(self.rng.choice(choices, size=months, p=weights))

        return seq[:months]

    # ── Apply a life event to customer state ──────────────────────────────────
    @staticmethod
    def _apply_event(state: dict, event_key: str) -> dict:
        state = dict(state)
        event = LIFE_EVENTS.get(event_key, {})

        for key, val in event.items():
            if key == "label":
                continue
            if key.endswith("_mul"):
                base_key = key[:-4]
                state[base_key] = max(0, float(state.get(base_key, 0)) * val)
            elif key.endswith("_add"):
                base_key = key[:-4]
                state[base_key] = max(0, float(state.get(base_key, 0)) + val)
            elif key.endswith("_set"):
                base_key = key[:-4]
                state[base_key] = val
            else:
                state[key] = val

        # Recalculate dependent fields
        inc = max(1, state.get("income_last_month", state.get("monthly_income", 1)))
        emi = state.get("monthly_emi", 0)
        state["emi_to_income_ratio"] = round(emi / inc, 4)
        state["debt_to_income"] = round(
            state.get("total_outstanding_debt", 0) / max(1, state.get("monthly_income", 1) * 12), 4
        )
        state["income_drop_ratio"] = round(
            max(0, state.get("monthly_income", 0) - state.get("income_last_month", state.get("monthly_income", 0)))
            / max(1, state.get("monthly_income", 1)), 4
        )
        return state

    # ── Small month-to-month noise ────────────────────────────────────────────
    def _add_natural_noise(self, state: dict) -> dict:
        state = dict(state)
        state["spending_spike_ratio"] = float(np.clip(
            state.get("spending_spike_ratio", 1.0) + self.rng.normal(0, 0.04), 0.5, 2.5
        ))
        state["savings_balance"] = max(0, float(
            state.get("savings_balance", 0) * (1 + self.rng.normal(0, 0.03))
        ))
        return state

    # ── Convert timeline to DataFrame ─────────────────────────────────────────
    @staticmethod
    def to_dataframe(timeline: list[TimelinePoint]) -> pd.DataFrame:
        return pd.DataFrame([t.to_dict() for t in timeline])


# ──────────────────────────────────────────────────────────────────────────────
# QUICK TEST
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sim = StreamSimulator()

    customer = {
        "customer_id": "STREAM_DEMO",
        "age": 32, "employment_type": "Salaried",
        "monthly_income": 55_000, "income_last_month": 55_000,
        "income_drop_ratio": 0.0, "credit_score": 680,
        "active_loans": 2, "total_outstanding_debt": 400_000,
        "monthly_emi": 10_000, "debt_to_income": 0.61,
        "savings_balance": 80_000, "savings_depletion_rate": 0.03,
        "avg_monthly_spend": 30_000, "spending_spike_ratio": 1.0,
        "late_payment_count": 0, "days_past_due": 0,
        "payment_cycling": 0, "new_loan_inquiries": 0,
        "loan_stacking": 0, "emi_to_income_ratio": 0.18,
        "debt_acceleration_velocity": 0.0, "funding_source_dependency": 0.0,
    }

    print("Simulating 12-month risk timeline (gradual_stress scenario):\n")
    timeline = sim.simulate(customer, months=12, scenario="gradual_stress")
    df = sim.to_dataframe(timeline)

    print(f"{'Month':<8} {'Date':<12} {'Score':<8} {'Category':<12} {'Event'}")
    print("-" * 60)
    for _, row in df.iterrows():
        print(f"M{int(row['month']):<7} {row['date']:<12} {int(row['risk_score']):<8} {row['risk_category']:<12} {row['event_label']}")

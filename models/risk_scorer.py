"""
risk_scorer.py
Loads trained models and scores new customers.

Produces:
    - risk_score (0–100)
    - risk_category (Low / Medium / High)
    - raw_probability (0–1)
    - model_votes dict
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import joblib
import json
from pathlib import Path
from dataclasses import dataclass, asdict
# Must be imported so joblib can unpickle the saved ensemble
from models.attention_ensemble import AttentionEnsemble  # noqa: F401

MODELS_DIR = Path(__file__).parent


# ──────────────────────────────────────────────────────────────────────────────
# THRESHOLDS
# ──────────────────────────────────────────────────────────────────────────────

LOW_THRESHOLD    = 0.30   # P < 0.30 → Low
HIGH_THRESHOLD   = 0.60   # P ≥ 0.60 → High
# Medium: 0.30 ≤ P < 0.60


# ──────────────────────────────────────────────────────────────────────────────
# RESULT DATACLASS
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class RiskResult:
    customer_id: str
    risk_score: int          # 0–100
    risk_probability: float  # raw probability
    risk_category: str       # Low / Medium / High
    model_votes: dict        # XGB / LGB probabilities
    requires_human_review: bool

    def to_dict(self):
        return asdict(self)


# ──────────────────────────────────────────────────────────────────────────────
# SCORER
# ──────────────────────────────────────────────────────────────────────────────

class RiskScorer:
    """Singleton-friendly inference wrapper for the EarlyAssist ensemble."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    def load(self) -> "RiskScorer":
        if self._loaded:
            return self
        self.xgb      = joblib.load(MODELS_DIR / "xgb_model.pkl")
        self.lgb      = joblib.load(MODELS_DIR / "lgb_model.pkl")
        self.ensemble = joblib.load(MODELS_DIR / "ensemble.pkl")
        self.pipeline = joblib.load(MODELS_DIR / "pipeline.pkl")

        with open(MODELS_DIR / "model_meta.json") as f:
            self.meta = json.load(f)

        self._loaded = True
        return self

    # ── score a single customer dict ─────────────────────────────────────────
    def score(self, customer: dict) -> RiskResult:
        self.load()

        X = self.pipeline.transform_dict(customer, scale=False)

        p_xgb = float(self.xgb.predict_proba(X)[:, 1][0])
        p_lgb = float(self.lgb.predict_proba(X)[:, 1][0])

        proba_mat = np.array([[p_xgb, p_lgb]])
        p_ensemble = float(self.ensemble.predict_proba(proba_mat)[0])

        risk_score = int(round(p_ensemble * 100))
        risk_category = self._categorise(p_ensemble)
        requires_review = p_ensemble >= HIGH_THRESHOLD

        return RiskResult(
            customer_id=customer.get("customer_id", "UNKNOWN"),
            risk_score=risk_score,
            risk_probability=round(p_ensemble, 4),
            risk_category=risk_category,
            model_votes={"xgboost": round(p_xgb, 4), "lightgbm": round(p_lgb, 4)},
            requires_human_review=requires_review,
        )

    # ── score a batch (DataFrame) ─────────────────────────────────────────────
    def score_batch(self, df) -> list[RiskResult]:
        self.load()
        X, _ = self.pipeline.transform(df, scale=False)
        p_xgb = self.xgb.predict_proba(X)[:, 1]
        p_lgb = self.lgb.predict_proba(X)[:, 1]
        proba_mat = np.stack([p_xgb, p_lgb], axis=1)
        p_ens = self.ensemble.predict_proba(proba_mat)

        results = []
        for i, row in enumerate(df.itertuples()):
            p = float(p_ens[i])
            results.append(RiskResult(
                customer_id=getattr(row, "customer_id", f"IDX{i}"),
                risk_score=int(round(p * 100)),
                risk_probability=round(p, 4),
                risk_category=self._categorise(p),
                model_votes={
                    "xgboost": round(float(p_xgb[i]), 4),
                    "lightgbm": round(float(p_lgb[i]), 4),
                },
                requires_human_review=p >= HIGH_THRESHOLD,
            ))
        return results

    @staticmethod
    def _categorise(p: float) -> str:
        if p < LOW_THRESHOLD:
            return "Low"
        if p < HIGH_THRESHOLD:
            return "Medium"
        return "High"


# ──────────────────────────────────────────────────────────────────────────────
# QUICK TEST
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    scorer = RiskScorer().load()

    test_cases = [
        {
            "customer_id": "DEMO_LOW",
            "age": 35, "employment_type": "Salaried",
            "monthly_income": 80_000, "income_last_month": 78_000,
            "income_drop_ratio": 0.025,
            "credit_score": 750, "active_loans": 1,
            "total_outstanding_debt": 300_000, "monthly_emi": 6_000,
            "debt_to_income": 0.31,
            "savings_balance": 200_000, "savings_depletion_rate": 0.01,
            "avg_monthly_spend": 40_000, "spending_spike_ratio": 1.05,
            "late_payment_count": 0, "days_past_due": 0,
            "payment_cycling": 0, "new_loan_inquiries": 0,
            "loan_stacking": 0, "emi_to_income_ratio": 0.075,
            "debt_acceleration_velocity": 0.01,
            "funding_source_dependency": 0.0,
        },
        {
            "customer_id": "DEMO_HIGH",
            "age": 29, "employment_type": "Self-Employed",
            "monthly_income": 25_000, "income_last_month": 12_000,
            "income_drop_ratio": 0.52,
            "credit_score": 520, "active_loans": 4,
            "total_outstanding_debt": 800_000, "monthly_emi": 22_000,
            "debt_to_income": 2.67,
            "savings_balance": 5_000, "savings_depletion_rate": 0.65,
            "avg_monthly_spend": 30_000, "spending_spike_ratio": 1.55,
            "late_payment_count": 4, "days_past_due": 28,
            "payment_cycling": 1, "new_loan_inquiries": 3,
            "loan_stacking": 1, "emi_to_income_ratio": 1.83,
            "debt_acceleration_velocity": 0.35,
            "funding_source_dependency": 1.8,
        },
    ]

    for tc in test_cases:
        r = scorer.score(tc)
        print(f"\nCustomer: {r.customer_id}")
        print(f"  Risk Score   : {r.risk_score}/100")
        print(f"  Probability  : {r.risk_probability:.1%}")
        print(f"  Category     : {r.risk_category}")
        print(f"  Needs Review : {r.requires_human_review}")
        print(f"  Model votes  : {r.model_votes}")

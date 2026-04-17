# ```python
"""
explainer.py
SHAP-based explainability for the EarlyAssist risk engine.

✔ Uses XGBoost Booster (NOT sklearn wrapper)
✔ Fully compatible with SHAP TreeExplainer
✔ Produces human-readable explanations
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import shap
import joblib
import xgboost as xgb

from pathlib import Path
from dataclasses import dataclass, field

MODELS_DIR = Path(__file__).parent.parent / "models"


# ──────────────────────────────────────────────────────────────────────────────
# FEATURE LABELS
# ──────────────────────────────────────────────────────────────────────────────

FEATURE_LABELS = {
    "age": "Customer age",
    "monthly_income": "Monthly income",
    "income_drop_ratio": "Recent income drop",
    "credit_score": "Credit score",
    "active_loans": "Number of active loans",
    "total_outstanding_debt": "Total outstanding debt",
    "monthly_emi": "Monthly EMI obligation",
    "debt_to_income": "Debt-to-income ratio",
    "savings_balance": "Savings balance",
    "savings_depletion_rate": "Savings depletion rate",
    "avg_monthly_spend": "Average monthly spending",
    "spending_spike_ratio": "Spending spike ratio",
    "late_payment_count": "Late payments (6 months)",
    "days_past_due": "Days past due",
    "new_loan_inquiries": "Loan inquiries",
    "emi_to_income_ratio": "EMI-to-income ratio",
    "debt_acceleration_velocity": "Debt growth rate",
    "funding_source_dependency": "Credit dependency",
    "payment_cycling": "Payment cycling",
    "loan_stacking": "Loan stacking",
    "employment_type_encoded": "Employment type",
    "stress_index": "Financial stress index",
    "affordability_gap": "Affordability gap",
    "credit_utilisation": "Credit utilisation",
    "behaviour_risk_score": "Behaviour risk",
    "credit_score_norm": "Normalized credit score",
    "debt_service_coverage": "Debt coverage ratio",
}


# ──────────────────────────────────────────────────────────────────────────────
# DATA STRUCTURES
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class FactorExplanation:
    feature: str
    label: str
    shap_value: float
    customer_value: float
    direction: str
    magnitude: str
    narrative: str


@dataclass
class ExplanationResult:
    customer_id: str
    risk_score: int
    risk_category: str
    base_value: float
    top_factors: list[FactorExplanation] = field(default_factory=list)
    all_shap_values: dict = field(default_factory=dict)
    summary_text: str = ""

    def to_dict(self):
        return {
            "customer_id": self.customer_id,
            "risk_score": self.risk_score,
            "risk_category": self.risk_category,
            "base_value": round(self.base_value, 4),
            "summary_text": self.summary_text,
            "top_factors": [
                {
                    "feature": f.feature,
                    "label": f.label,
                    "shap_value": round(f.shap_value, 4),
                    "customer_value": f.customer_value,
                    "direction": f.direction,
                    "magnitude": f.magnitude,
                    "narrative": f.narrative,
                }
                for f in self.top_factors
            ],
        }


# ──────────────────────────────────────────────────────────────────────────────
# EXPLAINER
# ──────────────────────────────────────────────────────────────────────────────

class EarlyAssistExplainer:

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    # ──────────────────────────────────────────────────────────────────────────
    # LOAD MODELS
    # ──────────────────────────────────────────────────────────────────────────

    def load(self):

        if self._loaded:
            return self

        # Load pipeline
        self.pipeline = joblib.load(MODELS_DIR / "pipeline.pkl")

        # ✅ Load XGBoost Booster (CRITICAL FIX)
        booster = xgb.Booster()
        booster.load_model(str(MODELS_DIR / "xgb_booster.json"))

        # SHAP explainer
        self.shap_explainer = shap.TreeExplainer(
            booster,
            feature_perturbation="tree_path_dependent"
        )

        self.feature_names = self.pipeline.feature_names

        self._loaded = True
        return self

    # ──────────────────────────────────────────────────────────────────────────
    # MAIN EXPLAIN FUNCTION
    # ──────────────────────────────────────────────────────────────────────────

    def explain(
        self,
        customer: dict,
        risk_score: int = 0,
        risk_category: str = "Unknown",
        top_n: int = 6,
    ) -> ExplanationResult:

        self.load()

        # Transform input
        X = self.pipeline.transform_dict(customer, scale=False)
        X_df = pd.DataFrame(X, columns=self.feature_names)

        # SHAP values
        sv = self.shap_explainer.shap_values(X_df)

        if isinstance(sv, list):
            sv_pos = sv[1][0]
            base_val = self.shap_explainer.expected_value[1]
        else:
            sv_pos = sv[0]
            base_val = self.shap_explainer.expected_value

        base_val = float(base_val)

        # Map SHAP values
        shap_dict = {
            fn: float(sv_pos[i])
            for i, fn in enumerate(self.feature_names)
        }

        # Sort by importance
        sorted_feats = sorted(
            shap_dict.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )

        factors = []

        for feat, sv_val in sorted_feats[:top_n]:

            idx = self.feature_names.index(feat)
            cust_val = float(X[0][idx])

            label = FEATURE_LABELS.get(
                feat,
                feat.replace("_", " ").title()
            )

            direction = (
                "increases_risk" if sv_val > 0 else "decreases_risk"
            )

            magnitude = (
                "high" if abs(sv_val) > 0.15
                else "medium" if abs(sv_val) > 0.06
                else "low"
            )

            narrative = self._build_narrative(
                feat, cust_val, sv_val, customer
            )

            factors.append(
                FactorExplanation(
                    feature=feat,
                    label=label,
                    shap_value=sv_val,
                    customer_value=round(cust_val, 4),
                    direction=direction,
                    magnitude=magnitude,
                    narrative=narrative,
                )
            )

        # Build summary
        risk_drivers = [
            f.label for f in factors
            if f.direction == "increases_risk"
        ][:3]

        summary = self._build_summary(
            customer,
            risk_score,
            risk_category,
            risk_drivers
        )

        return ExplanationResult(
            customer_id=customer.get("customer_id", "UNKNOWN"),
            risk_score=risk_score,
            risk_category=risk_category,
            base_value=base_val,
            top_factors=factors,
            all_shap_values={
                k: round(v, 5) for k, v in shap_dict.items()
            },
            summary_text=summary,
        )

    # ──────────────────────────────────────────────────────────────────────────
    # NARRATIVE GENERATION
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _build_narrative(feat, val, shap_val, customer):

        direction = "↑ increases" if shap_val > 0 else "↓ reduces"

        templates = {
            "income_drop_ratio": f"Income dropped by {val:.0%} — {direction} risk.",
            "late_payment_count": f"{int(val)} late payments — {direction} risk.",
            "emi_to_income_ratio": f"EMI is {val:.0%} of income — {direction} risk.",
            "savings_depletion_rate": f"Savings falling at {val:.0%}/month — {direction} risk.",
            "spending_spike_ratio": f"Spending spike {val:.2f}× — {direction} risk.",
            "debt_to_income": f"Debt ratio {val:.2f}x — {direction} risk.",
            "credit_score": f"Credit score {val:.0f} — {direction} risk.",
        }

        return templates.get(
            feat,
            f"{feat.replace('_', ' ').title()} = {val:.3f} — {direction} risk."
        )

    # ──────────────────────────────────────────────────────────────────────────
    # SUMMARY
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _build_summary(customer, risk_score, risk_category, drivers):

        name = customer.get("customer_id", "Customer")

        if risk_category == "High":
            urgency = "requires immediate attention"
        elif risk_category == "Medium":
            urgency = "should be monitored"
        else:
            urgency = "is financially stable"

        drivers_text = (
            ", ".join(drivers[:2]) +
            (f", and {drivers[2]}" if len(drivers) > 2 else "")
            if drivers else "no major risk drivers"
        )

        return (
            f"{name} has a risk score of {risk_score}/100 "
            f"({risk_category}). Customer {urgency}. "
            f"Key drivers: {drivers_text}."
        )


# ──────────────────────────────────────────────────────────────────────────────
# TEST
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    customer = {
        "customer_id": "TEST_001",
        "age": 30,
        "monthly_income": 30000,
        "income_drop_ratio": 0.4,
        "credit_score": 550,
        "active_loans": 3,
        "debt_to_income": 2.5,
        "late_payment_count": 2,
    }

    explainer = EarlyAssistExplainer().load()

    result = explainer.explain(
        customer,
        risk_score=72,
        risk_category="High"
    )

    print("\nSummary:")
    print(result.summary_text)

    print("\nTop Factors:")
    for f in result.top_factors:
        print(f"{f.label}: {f.shap_value:+.3f}")
# ```

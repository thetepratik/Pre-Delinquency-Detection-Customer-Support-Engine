"""
whatif_engine.py
"What-If" Scenario Analysis Engine

Given a customer's current risk score, this engine answers:
  - "What single action would reduce their risk the MOST?"
  - "What happens if their income recovers by X%?"
  - "How many points would paying off one loan save?"

Approach:
  - Perturb each feature by a realistic delta
  - Re-score after each perturbation
  - Rank improvements by score reduction
  - Return a sorted action roadmap with business narratives
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
from dataclasses import dataclass, asdict
from models.risk_scorer import RiskScorer
from typing import Optional

SCORER = RiskScorer()


# ──────────────────────────────────────────────────────────────────────────────
# PERTURBATION CATALOGUE
# Defines realistic "what-if" actions a customer or bank could take.
# Each entry: (feature_key, delta_type, delta_value, label, narrative)
# ──────────────────────────────────────────────────────────────────────────────

PERTURBATIONS = [
    # (feature,                   type,   delta,   label,                          narrative)
    ("income_drop_ratio",         "set",  0.0,    "Income fully recovers",          "Customer's income returns to original level — removes income-drop stress."),
    ("late_payment_count",        "set",  0,      "All late payments cleared",      "Customer clears all overdue payments — direct hit on payment history signal."),
    ("payment_cycling",           "set",  0,      "Stop payment cycling",           "Customer starts paying full balance instead of minimum — eliminates cycling risk."),
    ("loan_stacking",             "set",  0,      "No new loan applications",       "Customer stops applying for new loans — stacking signal removed."),
    ("new_loan_inquiries",        "set",  0,      "No new credit inquiries",        "Zero new credit inquiries in next 90 days."),
    ("emi_to_income_ratio",       "mul",  0.70,   "EMI reduced by 30% (restructure)","Bank offers EMI restructuring — reduces monthly burden by 30%."),
    ("active_loans",              "add",  -1,     "Close one loan account",         "Customer pays off / closes one active loan."),
    ("savings_depletion_rate",    "set",  0.0,    "Savings stabilise",              "Customer stops depleting savings — stability signal improves."),
    ("spending_spike_ratio",      "set",  1.0,    "Spending returns to normal",     "Customer's discretionary spending normalises."),
    ("income_drop_ratio",         "set",  0.15,   "Partial income recovery (50%)",  "Income partially recovers — 50% of lost income restored."),
    ("debt_to_income",            "mul",  0.80,   "Debt reduced by 20%",            "Customer makes lump-sum payment, reducing total debt by 20%."),
    ("credit_score",              "add",  50,     "Credit score improves +50 pts",  "Customer's credit score improves by 50 points over 6 months."),
    ("days_past_due",             "set",  0,      "Current on all payments",        "Customer brings all accounts current — clears DPD signal."),
    ("savings_balance",           "mul",  2.0,    "Savings doubled",                "Customer builds savings buffer — doubles current savings balance."),
    ("funding_source_dependency", "set",  0.0,    "Stops credit-funded expenses",   "Customer stops using credit to fund daily expenses."),
    ("debt_acceleration_velocity","set",  0.0,    "No new debt accumulation",       "Customer stops accumulating new debt — velocity drops to zero."),
]


@dataclass
class WhatIfScenario:
    rank: int
    action: str
    narrative: str
    feature_changed: str
    original_score: int
    new_score: int
    score_reduction: int
    pct_improvement: float
    feasibility: str       # "immediate" | "short_term" | "medium_term"
    owner: str             # "customer" | "bank" | "both"

    def to_dict(self):
        return asdict(self)


@dataclass
class WhatIfReport:
    customer_id: str
    original_score: int
    original_category: str
    top_scenarios: list[WhatIfScenario]
    best_single_action: WhatIfScenario
    combined_estimate: int       # estimated score if ALL top-3 applied
    recommendation_summary: str

    def to_dict(self):
        return {
            "customer_id": self.customer_id,
            "original_score": self.original_score,
            "original_category": self.original_category,
            "best_single_action": self.best_single_action.to_dict(),
            "combined_estimate": self.combined_estimate,
            "recommendation_summary": self.recommendation_summary,
            "top_scenarios": [s.to_dict() for s in self.top_scenarios],
        }


# ──────────────────────────────────────────────────────────────────────────────
# FEASIBILITY + OWNER CLASSIFICATION
# ──────────────────────────────────────────────────────────────────────────────

_FEASIBILITY = {
    "income_drop_ratio":           ("medium_term", "customer"),
    "late_payment_count":          ("immediate",   "customer"),
    "payment_cycling":             ("immediate",   "customer"),
    "loan_stacking":               ("immediate",   "customer"),
    "new_loan_inquiries":          ("immediate",   "customer"),
    "emi_to_income_ratio":         ("short_term",  "bank"),
    "active_loans":                ("medium_term", "customer"),
    "savings_depletion_rate":      ("short_term",  "customer"),
    "spending_spike_ratio":        ("immediate",   "customer"),
    "debt_to_income":              ("medium_term", "both"),
    "credit_score":                ("medium_term", "customer"),
    "days_past_due":               ("immediate",   "customer"),
    "savings_balance":             ("medium_term", "customer"),
    "funding_source_dependency":   ("short_term",  "customer"),
    "debt_acceleration_velocity":  ("short_term",  "customer"),
}


# ──────────────────────────────────────────────────────────────────────────────
# ENGINE
# ──────────────────────────────────────────────────────────────────────────────

class WhatIfEngine:
    """
    Perturb-and-rescore engine.
    Scores each realistic intervention and ranks by risk reduction.
    """

    def __init__(self):
        SCORER.load()

    def analyse(
        self,
        customer: dict,
        original_score: Optional[int] = None,
        original_category: Optional[str] = None,
        top_n: int = 8,
    ) -> WhatIfReport:

        # Get baseline score
        if original_score is None:
            baseline = SCORER.score(customer)
            original_score    = baseline.risk_score
            original_category = baseline.risk_category

        scenarios: list[WhatIfScenario] = []

        for feat, dtype, delta, label, narrative in PERTURBATIONS:
            if feat not in customer:
                continue

            # Apply perturbation
            perturbed = dict(customer)
            orig_val  = float(customer[feat])

            if dtype == "set":
                perturbed[feat] = delta
            elif dtype == "add":
                perturbed[feat] = max(0, orig_val + delta)
            elif dtype == "mul":
                perturbed[feat] = max(0, orig_val * delta)

            # Recalculate derived fields that depend on the changed feature
            perturbed = self._recalc_derived(perturbed)

            try:
                new_result = SCORER.score(perturbed)
                new_score  = new_result.risk_score
            except Exception:
                continue

            reduction = original_score - new_score
            if reduction <= 0:
                continue   # skip if no benefit

            pct = round(reduction / max(1, original_score) * 100, 1)
            feas, owner = _FEASIBILITY.get(feat, ("short_term", "both"))

            scenarios.append(WhatIfScenario(
                rank=0,
                action=label,
                narrative=narrative,
                feature_changed=feat,
                original_score=original_score,
                new_score=new_score,
                score_reduction=reduction,
                pct_improvement=pct,
                feasibility=feas,
                owner=owner,
            ))

        # De-duplicate (same feature may appear twice with different deltas — keep best)
        seen_feats: dict[str, WhatIfScenario] = {}
        for sc in sorted(scenarios, key=lambda x: -x.score_reduction):
            if sc.feature_changed not in seen_feats:
                seen_feats[sc.feature_changed] = sc

        ranked = sorted(seen_feats.values(), key=lambda x: -x.score_reduction)[:top_n]
        for i, sc in enumerate(ranked, 1):
            sc.rank = i

        best = ranked[0] if ranked else None

        # Estimate combined effect of top-3 (non-linear, use rough 70% stacking rule)
        if len(ranked) >= 3:
            combined_est = max(0, original_score - int(
                ranked[0].score_reduction * 1.0
                + ranked[1].score_reduction * 0.7
                + ranked[2].score_reduction * 0.5
            ))
        else:
            combined_est = original_score - sum(s.score_reduction for s in ranked)
        combined_est = max(0, min(100, combined_est))

        # Summary text
        if best:
            summary = (
                f"Current risk score: {original_score}/100 ({original_category}). "
                f"Best single action: '{best.action}' reduces score by "
                f"{best.score_reduction} pts to {best.new_score}/100 "
                f"({best.pct_improvement:.0f}% improvement). "
                f"Combining the top 3 actions could bring the score to ~{combined_est}/100."
            )
        else:
            summary = f"Customer score {original_score}/100. No high-impact improvement found — already at low risk."

        return WhatIfReport(
            customer_id=customer.get("customer_id", "UNKNOWN"),
            original_score=original_score,
            original_category=original_category or "Unknown",
            top_scenarios=ranked,
            best_single_action=best,
            combined_estimate=combined_est,
            recommendation_summary=summary,
        )

    @staticmethod
    def _recalc_derived(c: dict) -> dict:
        """Recalculate EMI ratio and other derived fields after perturbation."""
        c = dict(c)
        inc = max(1, c.get("income_last_month", c.get("monthly_income", 1)))
        emi = c.get("monthly_emi", 0)
        c["emi_to_income_ratio"]  = round(emi / inc, 4)
        c["debt_to_income"]       = round(
            c.get("total_outstanding_debt", 0) / max(1, c.get("monthly_income", 1) * 12), 4
        )
        c["income_drop_ratio"]    = round(
            max(0, c.get("monthly_income", 0) - c.get("income_last_month", c.get("monthly_income", 0)))
            / max(1, c.get("monthly_income", 1)), 4
        )
        return c


# ──────────────────────────────────────────────────────────────────────────────
# QUICK TEST
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    engine = WhatIfEngine()

    customer = {
        "customer_id": "DEMO_HIGH",
        "age": 29, "employment_type": "Self-Employed",
        "monthly_income": 25_000, "income_last_month": 12_000,
        "income_drop_ratio": 0.52,
        "credit_score": 520, "active_loans": 4,
        "total_outstanding_debt": 800_000, "monthly_emi": 22_000,
        "debt_to_income": 2.67, "savings_balance": 5_000,
        "savings_depletion_rate": 0.65, "avg_monthly_spend": 30_000,
        "spending_spike_ratio": 1.55, "late_payment_count": 4,
        "days_past_due": 28, "payment_cycling": 1, "new_loan_inquiries": 3,
        "loan_stacking": 1, "emi_to_income_ratio": 1.83,
        "debt_acceleration_velocity": 0.35, "funding_source_dependency": 1.8,
    }

    report = engine.analyse(customer, top_n=8)
    print(f"\n{report.recommendation_summary}\n")
    print("Top improvement scenarios:")
    print(f"{'Rank':<5} {'Action':<40} {'Score':<8} {'Reduction':<10} {'Feasibility'}")
    print("-" * 80)
    for sc in report.top_scenarios:
        print(f"#{sc.rank:<4} {sc.action:<40} {sc.new_score:<8} -{sc.score_reduction:<10} {sc.feasibility}")

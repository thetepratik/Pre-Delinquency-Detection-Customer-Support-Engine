"""
intervention_engine.py
Recommends customer support actions based on risk score + top SHAP factors.

Decision flow:
    High risk   → Human review required → then Smart Intervention
    Medium risk → Suggested action (auto-approved for low-urgency)
    Low risk    → Monitor only
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from dataclasses import dataclass, field, asdict
from typing import Optional
import datetime

# ──────────────────────────────────────────────────────────────────────────────
# ACTION CATALOGUE
# ──────────────────────────────────────────────────────────────────────────────

ACTION_CATALOGUE = {
    # ── Payment / Reminder ───────────────────────────────────────────────────
    "payment_reminder_sms": {
        "type": "Communication",
        "channel": "SMS",
        "urgency": "low",
        "description": "Send a friendly SMS reminder about upcoming EMI due date.",
        "template": (
            "Hi {name}, your EMI of ₹{emi:,} is due on {due_date}. "
            "Reply HELP for assistance. — Barclays EarlyAssist"
        ),
    },
    "payment_reminder_call": {
        "type": "Communication",
        "channel": "Phone Call",
        "urgency": "medium",
        "description": "Proactive customer support call about payment.",
        "template": "Schedule outbound call re: upcoming EMI. Agent notes: flag income stress.",
    },
    "payment_reminder_email": {
        "type": "Communication",
        "channel": "Email",
        "urgency": "low",
        "description": "Detailed email with payment options and support resources.",
        "template": "Personalised email with EMI schedule, restructuring options, and helpline.",
    },
    # ── Restructuring ────────────────────────────────────────────────────────
    "emi_restructure_offer": {
        "type": "Financial Relief",
        "channel": "App / Email",
        "urgency": "high",
        "description": "Offer EMI restructuring: extend tenure to reduce monthly burden.",
        "template": (
            "Hi {name}, we noticed your EMI-to-income ratio is elevated. "
            "We'd like to offer you an EMI restructuring that reduces your monthly payment "
            "by up to 30%. Click here to explore options."
        ),
    },
    "moratorium_offer": {
        "type": "Financial Relief",
        "channel": "App / Email",
        "urgency": "high",
        "description": "Offer a 1-2 month payment moratorium for severe income drop cases.",
        "template": (
            "Hi {name}, we understand you may be going through a financial challenge. "
            "You may be eligible for a 2-month payment holiday. Contact us to apply."
        ),
    },
    "balance_transfer_advice": {
        "type": "Financial Advisory",
        "channel": "Email / App",
        "urgency": "medium",
        "description": "Advise on consolidating high-interest loans into one lower-rate product.",
        "template": "Personalised debt consolidation offer based on customer's loan stacking pattern.",
    },
    # ── Support ──────────────────────────────────────────────────────────────
    "financial_counseling_referral": {
        "type": "Support",
        "channel": "Phone / App",
        "urgency": "medium",
        "description": "Refer customer to in-house financial wellness counsellor.",
        "template": "Schedule financial wellness session. Flag spending spike and savings depletion.",
    },
    "relationship_manager_escalation": {
        "type": "Escalation",
        "channel": "Relationship Manager",
        "urgency": "critical",
        "description": "Escalate to dedicated RM for personalised intervention plan.",
        "template": "RM case created. Priority: HIGH. Notes: income drop + payment cycling + loan stacking.",
    },
    # ── Monitoring ───────────────────────────────────────────────────────────
    "enhanced_monitoring": {
        "type": "Monitoring",
        "channel": "System",
        "urgency": "low",
        "description": "Flag for weekly risk-score refresh and transaction monitoring.",
        "template": "System: schedule weekly re-scoring for {customer_id}.",
    },
    "standard_monitoring": {
        "type": "Monitoring",
        "channel": "System",
        "urgency": "info",
        "description": "Regular monthly monitoring. No immediate action needed.",
        "template": "System: standard monthly refresh for {customer_id}.",
    },
}

URGENCY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}


# ──────────────────────────────────────────────────────────────────────────────
# RESULT DATACLASS
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Action:
    action_id: str
    type: str
    channel: str
    urgency: str
    description: str
    rationale: str
    message_preview: str
    auto_approved: bool

    def to_dict(self):
        return asdict(self)


@dataclass
class InterventionPlan:
    customer_id: str
    risk_score: int
    risk_category: str
    governance_tier: str          # "auto" | "human_review" | "critical"
    requires_human_approval: bool
    primary_action: Action
    secondary_actions: list[Action] = field(default_factory=list)
    rationale_summary: str = ""
    generated_at: str = field(default_factory=lambda: datetime.datetime.utcnow().isoformat())

    def to_dict(self):
        return {
            "customer_id": self.customer_id,
            "risk_score": self.risk_score,
            "risk_category": self.risk_category,
            "governance_tier": self.governance_tier,
            "requires_human_approval": self.requires_human_approval,
            "rationale_summary": self.rationale_summary,
            "generated_at": self.generated_at,
            "primary_action": self.primary_action.to_dict(),
            "secondary_actions": [a.to_dict() for a in self.secondary_actions],
        }


# ──────────────────────────────────────────────────────────────────────────────
# ENGINE
# ──────────────────────────────────────────────────────────────────────────────

class InterventionEngine:
    """
    Rule-based + signal-driven intervention engine.

    Decision logic:
        1. Determine governance tier based on risk score
        2. Identify primary stress signal from SHAP top factors
        3. Select most appropriate action(s)
        4. Personalise message templates
        5. Set human-approval requirement
    """

    def recommend(
        self,
        customer: dict,
        risk_score: int,
        risk_category: str,
        top_factors: list[dict] | None = None,
    ) -> InterventionPlan:

        cid   = customer.get("customer_id", "UNKNOWN")
        score = risk_score
        top   = top_factors or []

        # ── Governance tier ───────────────────────────────────────────────────
        if score >= 70:
            tier, req_approval = "critical", True
        elif score >= 50:
            tier, req_approval = "human_review", True
        elif score >= 30:
            tier, req_approval = "auto", False
        else:
            tier, req_approval = "auto", False

        # ── Identify primary stress signals ───────────────────────────────────
        increasing_factors = [
            f["feature"] for f in top
            if f.get("direction") == "increases_risk"
        ]

        income_stressed   = any("income" in f for f in increasing_factors)
        emi_stressed      = any("emi" in f for f in increasing_factors)
        cycling           = "payment_cycling" in increasing_factors
        stacking          = "loan_stacking" in increasing_factors
        savings_low       = "savings_depletion" in " ".join(increasing_factors)
        spending_spike    = "spending_spike" in " ".join(increasing_factors)
        late_payments     = any("late_payment" in f for f in increasing_factors)
        behaviourally_complex = cycling and stacking

        # ── Select primary action ─────────────────────────────────────────────
        if score >= 70:
            primary_id = "relationship_manager_escalation"
            rationale  = "Score ≥ 70: Critical — escalate to Relationship Manager for bespoke plan."
        elif behaviourally_complex:
            primary_id = "financial_counseling_referral"
            rationale  = "Payment cycling + loan stacking detected — refer to financial counsellor."
        elif income_stressed and emi_stressed:
            primary_id = "emi_restructure_offer"
            rationale  = "Income drop combined with high EMI burden — offer restructuring."
        elif income_stressed and score >= 50:
            primary_id = "moratorium_offer"
            rationale  = "Significant income drop — moratorium may prevent default."
        elif stacking:
            primary_id = "balance_transfer_advice"
            rationale  = "Loan stacking detected — debt consolidation could reduce total EMI."
        elif late_payments and score >= 30:
            primary_id = "payment_reminder_call"
            rationale  = "Multiple late payments — proactive support call recommended."
        elif score >= 30:
            primary_id = "payment_reminder_sms"
            rationale  = "Moderate risk — friendly reminder to avoid missed payment."
        else:
            primary_id = "standard_monitoring"
            rationale  = "Low risk — standard monitoring only."

        primary_action = self._build_action(primary_id, customer, auto_approved=not req_approval)

        # ── Secondary actions ─────────────────────────────────────────────────
        secondaries = []
        if score >= 50:
            secondaries.append(self._build_action("enhanced_monitoring", customer, auto_approved=True))
        if score >= 30 and primary_id not in ("payment_reminder_sms", "standard_monitoring"):
            secondaries.append(self._build_action("payment_reminder_sms", customer, auto_approved=True))
        if score >= 60 and primary_id != "financial_counseling_referral":
            secondaries.append(self._build_action("financial_counseling_referral", customer, auto_approved=False))

        # Sort by urgency
        secondaries.sort(key=lambda a: URGENCY_ORDER.get(a.urgency, 9))

        # ── Rationale summary ──────────────────────────────────────────────────
        summary = (
            f"Risk score {score}/100 ({risk_category}). "
            f"Governance: {tier}. "
            f"{'Human approval required before any outreach.' if req_approval else 'Auto-approved.'} "
            f"{rationale}"
        )

        return InterventionPlan(
            customer_id=cid,
            risk_score=score,
            risk_category=risk_category,
            governance_tier=tier,
            requires_human_approval=req_approval,
            primary_action=primary_action,
            secondary_actions=secondaries,
            rationale_summary=summary,
        )

    # ── helpers ───────────────────────────────────────────────────────────────
    def _build_action(self, action_id: str, customer: dict, auto_approved: bool) -> Action:
        spec = ACTION_CATALOGUE[action_id]
        tmpl = spec["template"]

        # Fill template safely
        try:
            msg = tmpl.format(
                name=customer.get("customer_id", "Customer"),
                emi=int(customer.get("monthly_emi", 0)),
                due_date=(datetime.date.today() + datetime.timedelta(days=7)).strftime("%d %b %Y"),
                customer_id=customer.get("customer_id", "CUST"),
            )
        except (KeyError, ValueError):
            msg = tmpl

        return Action(
            action_id=action_id,
            type=spec["type"],
            channel=spec["channel"],
            urgency=spec["urgency"],
            description=spec["description"],
            rationale=f"Selected based on risk analysis for {customer.get('customer_id', 'customer')}.",
            message_preview=msg,
            auto_approved=auto_approved,
        )


# ──────────────────────────────────────────────────────────────────────────────
# QUICK TEST
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    engine = InterventionEngine()

    print("=== HIGH RISK CUSTOMER ===")
    plan = engine.recommend(
        customer={"customer_id": "CUST99999", "monthly_emi": 22_000},
        risk_score=83,
        risk_category="High",
        top_factors=[
            {"feature": "income_drop_ratio",  "direction": "increases_risk"},
            {"feature": "emi_to_income_ratio", "direction": "increases_risk"},
            {"feature": "payment_cycling",     "direction": "increases_risk"},
            {"feature": "loan_stacking",       "direction": "increases_risk"},
        ],
    )
    print(f"Governance tier    : {plan.governance_tier}")
    print(f"Requires approval  : {plan.requires_human_approval}")
    print(f"Primary action     : {plan.primary_action.action_id}")
    print(f"  Type             : {plan.primary_action.type}")
    print(f"  Channel          : {plan.primary_action.channel}")
    print(f"  Auto-approved    : {plan.primary_action.auto_approved}")
    print(f"  Message preview  : {plan.primary_action.message_preview}")
    print(f"Secondary actions  : {[a.action_id for a in plan.secondary_actions]}")
    print(f"\nSummary: {plan.rationale_summary}")

    print("\n=== LOW RISK CUSTOMER ===")
    low_plan = engine.recommend(
        customer={"customer_id": "CUST00001", "monthly_emi": 6_000},
        risk_score=12,
        risk_category="Low",
        top_factors=[],
    )
    print(f"Primary action  : {low_plan.primary_action.action_id}")
    print(f"Governance tier : {low_plan.governance_tier}")

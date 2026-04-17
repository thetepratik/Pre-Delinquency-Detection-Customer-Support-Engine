"""
main.py  —  EarlyAssist FastAPI Backend

Endpoints:
    POST /predict-risk      → risk score + category
    POST /explain-risk      → SHAP explanation
    POST /suggest-action    → intervention plan
    POST /full-assessment   → all three combined
    POST /feedback          → log outcome feedback
    GET  /pending-approvals → list cases needing human review
    POST /approve           → human approves/rejects case
    GET  /dashboard-stats   → aggregate stats for monitoring
    GET  /health            → health check

Run:
    uvicorn api.main:app --reload --port 8000
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Literal
import datetime

from models.risk_scorer import RiskScorer
from explainability.explainer import EarlyAssistExplainer
from intervention.intervention_engine import InterventionEngine
from monitoring.monitor import AuditLogger

# ──────────────────────────────────────────────────────────────────────────────
# APP INIT
# ──────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Barclays EarlyAssist API",
    description=(
        "Pre-Delinquency Detection & Customer Support Engine. "
        "Predict → Explain → Segment → Govern → Intervene → Monitor → Learn."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy-loaded singletons
scorer    = RiskScorer()
explainer = EarlyAssistExplainer()
engine    = InterventionEngine()
logger    = AuditLogger()


# ──────────────────────────────────────────────────────────────────────────────
# REQUEST MODELS
# ──────────────────────────────────────────────────────────────────────────────

class CustomerInput(BaseModel):
    customer_id: str = Field(..., example="CUST12345")
    age: int = Field(..., ge=18, le=80)
    employment_type: Literal["Salaried", "Self-Employed", "Contract", "Unemployed"]
    monthly_income: float = Field(..., ge=0)
    income_last_month: Optional[float] = None
    income_drop_ratio: float = Field(0.0, ge=0, le=1)
    credit_score: int = Field(700, ge=300, le=850)
    active_loans: int = Field(1, ge=0, le=10)
    total_outstanding_debt: float = Field(0.0, ge=0)
    monthly_emi: float = Field(0.0, ge=0)
    debt_to_income: float = Field(0.0, ge=0)
    savings_balance: float = Field(0.0, ge=0)
    savings_depletion_rate: float = Field(0.0, ge=0, le=1)
    avg_monthly_spend: float = Field(0.0, ge=0)
    spending_spike_ratio: float = Field(1.0, ge=0)
    late_payment_count: int = Field(0, ge=0, le=12)
    days_past_due: int = Field(0, ge=0, le=44)
    payment_cycling: int = Field(0, ge=0, le=1)
    new_loan_inquiries: int = Field(0, ge=0, le=10)
    loan_stacking: int = Field(0, ge=0, le=1)
    emi_to_income_ratio: float = Field(0.0, ge=0)
    debt_acceleration_velocity: float = Field(0.0, ge=0)
    funding_source_dependency: float = Field(0.0, ge=0)

    def to_dict(self) -> dict:
        d = self.dict()
        if d["income_last_month"] is None:
            d["income_last_month"] = d["monthly_income"]
        return d


class FeedbackInput(BaseModel):
    customer_id: str
    prediction_id: Optional[int] = None
    intervention_sent: str
    customer_response: Literal["accepted", "ignored", "called_back"]
    defaulted_within_30d: Optional[int] = Field(None, ge=0, le=1)


class ApprovalInput(BaseModel):
    prediction_id: int
    customer_id: str
    decision: Literal["approved", "rejected", "modified"]
    modified_action: Optional[str] = None
    reviewer_id: str = "human_reviewer"
    notes: str = ""


# ──────────────────────────────────────────────────────────────────────────────
# ENDPOINTS
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "service": "EarlyAssist API", "timestamp": datetime.datetime.utcnow().isoformat()}


# ── 1. PREDICT RISK ───────────────────────────────────────────────────────────

@app.post("/predict-risk")
def predict_risk(customer: CustomerInput, background_tasks: BackgroundTasks):
    """
    Score a customer's delinquency risk.

    Returns:
        risk_score (0–100), risk_category, probability, model_votes,
        requires_human_review
    """
    try:
        scorer.load()
        result = scorer.score(customer.to_dict())

        background_tasks.add_task(
            logger.log_prediction,
            customer_id=result.customer_id,
            risk_score=result.risk_score,
            risk_probability=result.risk_probability,
            risk_category=result.risk_category,
            model_votes=result.model_votes,
            top_factors=[],
            intervention={},
        )

        return result.to_dict()

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


# ── 2. EXPLAIN RISK ───────────────────────────────────────────────────────────

@app.post("/explain-risk")
def explain_risk(customer: CustomerInput):
    """
    Explain WHY a customer is risky using SHAP values.

    Returns top risk factors with direction, magnitude, and narrative.
    """
    try:
        scorer.load()
        risk_result = scorer.score(customer.to_dict())

        explainer.load()
        explanation = explainer.explain(
            customer=customer.to_dict(),
            risk_score=risk_result.risk_score,
            risk_category=risk_result.risk_category,
            top_n=6,
        )

        return explanation.to_dict()

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Explanation failed: {str(e)}")


# ── 3. SUGGEST ACTION ─────────────────────────────────────────────────────────

@app.post("/suggest-action")
def suggest_action(customer: CustomerInput):
    """
    Recommend the best intervention for a customer.

    Returns: primary_action, secondary_actions, governance_tier,
             requires_human_approval, rationale_summary.
    """
    try:
        scorer.load()
        risk_result = scorer.score(customer.to_dict())

        explainer.load()
        explanation = explainer.explain(
            customer=customer.to_dict(),
            risk_score=risk_result.risk_score,
            risk_category=risk_result.risk_category,
        )

        top_factors = [f.__dict__ for f in explanation.top_factors]

        plan = engine.recommend(
            customer=customer.to_dict(),
            risk_score=risk_result.risk_score,
            risk_category=risk_result.risk_category,
            top_factors=top_factors,
        )

        return plan.to_dict()

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Action suggestion failed: {str(e)}")


# ── 4. FULL ASSESSMENT (combined) ─────────────────────────────────────────────

@app.post("/full-assessment")
def full_assessment(customer: CustomerInput, background_tasks: BackgroundTasks):
    """
    Run the complete pipeline: Predict → Explain → Intervene in one call.

    Returns everything: risk score, explanation, intervention plan.
    """
    try:
        cdata = customer.to_dict()

        scorer.load()
        risk_result = scorer.score(cdata)

        explainer.load()
        explanation = explainer.explain(
            customer=cdata,
            risk_score=risk_result.risk_score,
            risk_category=risk_result.risk_category,
            top_n=6,
        )

        top_factors = [f.__dict__ for f in explanation.top_factors]

        plan = engine.recommend(
            customer=cdata,
            risk_score=risk_result.risk_score,
            risk_category=risk_result.risk_category,
            top_factors=top_factors,
        )

        # Log asynchronously
        background_tasks.add_task(
            logger.log_prediction,
            customer_id=risk_result.customer_id,
            risk_score=risk_result.risk_score,
            risk_probability=risk_result.risk_probability,
            risk_category=risk_result.risk_category,
            model_votes=risk_result.model_votes,
            top_factors=[f.__dict__ for f in explanation.top_factors],
            intervention=plan.to_dict(),
            session_id="full_assessment",
        )

        return {
            "risk": risk_result.to_dict(),
            "explanation": explanation.to_dict(),
            "intervention": plan.to_dict(),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Full assessment failed: {str(e)}")


# ── 5. FEEDBACK / OUTCOME LOGGING ─────────────────────────────────────────────

@app.post("/feedback")
def submit_feedback(feedback: FeedbackInput):
    """
    Submit outcome feedback to close the learning loop.
    (e.g., customer accepted intervention, or eventually defaulted)
    """
    try:
        oid = logger.log_outcome(
            customer_id=feedback.customer_id,
            prediction_date=datetime.date.today().isoformat(),
            intervention_sent=feedback.intervention_sent,
            customer_response=feedback.customer_response,
            defaulted_within_30d=feedback.defaulted_within_30d,
        )
        return {"status": "recorded", "outcome_id": oid}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── 6. HUMAN APPROVAL ─────────────────────────────────────────────────────────

@app.post("/approve")
def approve_case(approval: ApprovalInput):
    """
    Human reviewer approves or rejects a high-risk intervention.
    """
    try:
        did = logger.log_human_decision(
            prediction_id=approval.prediction_id,
            customer_id=approval.customer_id,
            decision=approval.decision,
            modified_action=approval.modified_action,
            reviewer_id=approval.reviewer_id,
            notes=approval.notes,
        )
        return {"status": "decision_recorded", "decision_id": did}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── 7. PENDING APPROVALS ──────────────────────────────────────────────────────

@app.get("/pending-approvals")
def pending_approvals():
    """List high/medium risk cases awaiting human review."""
    return {"pending": logger.pending_approvals()}


# ── 8. DASHBOARD STATS ────────────────────────────────────────────────────────

@app.get("/dashboard-stats")
def dashboard_stats():
    """Aggregate stats for monitoring dashboard."""
    return logger.feedback_summary()

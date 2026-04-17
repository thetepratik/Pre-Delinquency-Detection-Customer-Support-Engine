# 🏦 Barclays EarlyAssist
## Pre-Delinquency Detection & Customer Support Engine

> **Team SarvaConquerors** · VIT Pune, Maharashtra · ZerveHack 2026  
> Finance & Economics Track · $10,000 Prize Competition

---

## 📖 Table of Contents

1. [What is EarlyAssist?](#-what-is-earlyassist)
2. [Architecture Overview](#-architecture-overview)
3. [Project Structure](#-project-structure)
4. [Quick Start](#-quick-start)
5. [Feature Details](#-feature-details)
6. [API Reference](#-api-reference)
7. [Dashboard Guide](#-dashboard-guide)
8. [Data Pipeline](#-data-pipeline)
9. [Model Details](#-model-details)
10. [Unique Powerful Features](#-unique-powerful-features)
11. [Deployment Guide](#-deployment-guide)
12. [Team & References](#-team--references)

---

## 🎯 What is EarlyAssist?

EarlyAssist is an AI-native system that **detects early financial distress signals 2–3 weeks before a customer misses their first EMI payment** — and recommends the right intervention to prevent it.

### The Problem
Traditional banking detects delinquency *after* it happens:
```
EMI Missed → Detected → Recovery Attempted → 15–20% collection cost
```

### Our Solution
EarlyAssist detects it *before* it happens:
```
Risk Signals → Early Prediction → Personalised Intervention → Default Prevented
```

### Core Pipeline
```
Predict → Explain → Segment → Govern → Intervene → Monitor → Learn
```

### Key Results (Estimated)
| Metric | Impact |
|--------|--------|
| Early Detection | **2–3 weeks** before delinquency |
| Manual Case Reduction | **30–40%** fewer manual reviews |
| Collection Cost Saved | **15–20%** of recovered amount |
| Model AUC | **~0.70** (XGBoost on synthetic data) |

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                         EARLYASSIST SYSTEM                          │
│                                                                     │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │ DATA PIPELINE│    │  ML ENGINE   │    │    EXPLAINABILITY    │  │
│  │              │    │              │    │                      │  │
│  │ • Simulate   │───▶│ • XGBoost    │───▶│ • SHAP Values        │  │
│  │ • 27 Features│    │ • LightGBM   │    │ • Factor Narratives  │  │
│  │ • Stress Idx │    │ • Attention  │    │ • Risk Summary       │  │
│  └──────────────┘    │   Ensemble   │    └──────────────────────┘  │
│                      └──────┬───────┘              │               │
│                             │ Risk Score            │               │
│                             ▼                       ▼               │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │  WHAT-IF     │    │  INTERVENTION│    │   HUMAN-IN-LOOP      │  │
│  │  ENGINE      │    │  ENGINE      │    │                      │  │
│  │              │    │              │    │ • High Risk → Review  │  │
│  │ • Perturb &  │    │ • 9 Actions  │    │ • Medium → Suggest   │  │
│  │   Re-score   │    │ • Governance │    │ • Low → Auto Monitor │  │
│  │ • Rank fixes │    │   Tiers      │    └──────────────────────┘  │
│  └──────────────┘    └──────────────┘                              │
│                                                                     │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │ STREAM SIM   │    │ NETWORK RISK │    │   DRIFT DETECTOR     │  │
│  │              │    │              │    │                      │  │
│  │ • 12-month   │    │ • Co-borrower│    │ • PSI per feature    │  │
│  │   timeline   │    │   graph      │    │ • Auto retrain alert │  │
│  │ • 5 scenarios│    │ • Community  │    │ • Distribution shift │  │
│  └──────────────┘    │   amplify    │    └──────────────────────┘  │
│                      └──────────────┘                              │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ OUTPUTS                                                      │  │
│  │ • FastAPI (8 endpoints)  • Streamlit Dashboard (6 pages)    │  │
│  │ • HTML Risk Report       • SQLite Audit Log                 │  │
│  └──────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
earlyassist/
│
├── 📊 data/
│   ├── simulate_data.py          # Generates 5,000 synthetic customer records
│   ├── feature_engineering.py   # 27 engineered features + StandardScaler pipeline
│   └── customers.csv            # Generated training data
│
├── 🤖 models/
│   ├── train_models.py           # XGBoost + LightGBM + Attention Ensemble training
│   ├── risk_scorer.py            # Singleton inference engine → risk_score 0-100
│   ├── xgb_model.pkl             # Trained XGBoost model
│   ├── lgb_model.pkl             # Trained LightGBM model
│   ├── ensemble.pkl              # Attention ensemble weights
│   ├── pipeline.pkl              # Feature pipeline
│   └── model_meta.json           # Training metrics and metadata
│
├── 🔍 explainability/
│   └── explainer.py              # SHAP TreeExplainer → top 6 factors + narratives
│
├── 🎯 intervention/
│   └── intervention_engine.py    # 9 action types + governance tiers + HITL
│
├── 💡 analysis/
│   ├── whatif_engine.py          # Perturbation-based improvement scenarios
│   ├── stream_simulator.py       # 12-month risk timeline (5 life scenarios)
│   └── drift_detector.py         # PSI-based model drift monitoring
│
├── 🕸️ utils/
│   └── graph_network.py          # Co-borrower graph + community risk amplification
│
├── 📄 reports/
│   └── report_generator.py       # Auto-generate self-contained HTML reports
│
├── 🗄️ monitoring/
│   └── monitor.py                # SQLite audit log + feedback loop
│
├── ⚙️ config/
│   └── config.py                 # Centralised settings (env-overrideable)
│
├── 🌐 api/
│   └── main.py                   # FastAPI — 8 production endpoints
│
├── 🖥️ dashboard/
│   └── app.py                    # Streamlit — 6-page interactive UI
│
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Models
```bash
cd earlyassist
python -m models.train_models
```
Expected output:
```
[1/5] Generating synthetic data … 5,000 customers | default rate: 9.1%
[2/5] Engineering features … Feature matrix: (5000, 27)
[3/5] Training base models … XGBoost AUC: 0.70 | LightGBM AUC: 0.67
[4/5] Fitting attention ensemble … Ensemble AUC: 0.70
[5/5] Saving models …
✅  Training complete!
```

### 3. Run the Dashboard
```bash
streamlit run dashboard/app.py
```
Opens at `http://localhost:8501`

### 4. Run the API
```bash
uvicorn api.main:app --reload --port 8000
```
Docs at `http://localhost:8000/docs`

### 5. Run a Quick Test
```bash
python -m models.risk_scorer
python -m explainability.explainer
python -m intervention.intervention_engine
python -m analysis.whatif_engine
python -m analysis.stream_simulator
python -m analysis.drift_detector
```

---

## 🔧 Feature Details

### 27 Engineered Features

#### Raw Input Features (21)
| Feature | Description | Risk Relationship |
|---------|-------------|-------------------|
| `age` | Customer age | Non-linear |
| `employment_type` | Salaried/Self-Employed/Contract/Unemployed | Categorical risk proxy |
| `monthly_income` | Current monthly income (₹) | Inverse risk |
| `income_drop_ratio` | (income_now - income_last_month) / income | **HIGH** — major stress signal |
| `credit_score` | 300–850 credit score | Inverse risk |
| `active_loans` | Number of open loan accounts | Positive risk |
| `total_outstanding_debt` | Total debt across all accounts (₹) | Positive risk |
| `monthly_emi` | Monthly loan repayment obligation (₹) | Context-dependent |
| `debt_to_income` | Debt / Annual Income ratio | Positive risk |
| `savings_balance` | Available savings (₹) | Buffer / inverse risk |
| `savings_depletion_rate` | Rate at which savings are shrinking | **HIGH** — crisis signal |
| `avg_monthly_spend` | Average spending over 3 months (₹) | Context risk |
| `spending_spike_ratio` | Last month spend / avg spend | **MEDIUM** — stress signal |
| `late_payment_count` | Late payments in last 6 months (0–6) | **HIGH** — behavioural signal |
| `days_past_due` | Days overdue on most recent payment | **HIGH** — pre-delinquency |
| `payment_cycling` | Binary: paying only minimum balance | **MEDIUM** — stress signal |
| `new_loan_inquiries` | New credit inquiries in last 90 days | **MEDIUM** — desperation signal |
| `loan_stacking` | Binary: 2+ new loan applications | **MEDIUM** — trap signal |
| `emi_to_income_ratio` | Monthly EMI / Monthly income | **HIGH** — affordability metric |
| `debt_acceleration_velocity` | Debt growth rate last quarter | **MEDIUM** — trajectory signal |
| `funding_source_dependency` | Dependency on credit for daily expenses | **HIGH** — structural risk |

#### Engineered Composite Features (6)
| Feature | Formula | Purpose |
|---------|---------|---------|
| `stress_index` | Weighted sum of top 6 signals | Single 0–1 risk composite |
| `affordability_gap` | Monthly EMI − (Income − Spend) | Cashflow stress in ₹ |
| `credit_utilisation` | Debt / (Income × 24) | Credit usage proxy |
| `behaviour_risk_score` | (cycling×3 + stacking×3 + inquiries) / 10 | Behavioural composite |
| `credit_score_norm` | (850 − credit_score) / 550 | Inverted normalised credit |
| `debt_service_coverage` | Income / (EMI + 1) / 20 | Ability to service debt |

---

## 🌐 API Reference

### Base URL: `http://localhost:8000`

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/health` | Health check |
| `POST` | `/predict-risk` | Get risk score (0–100) + category |
| `POST` | `/explain-risk` | Get SHAP explanation + narratives |
| `POST` | `/suggest-action` | Get intervention plan |
| `POST` | `/full-assessment` | All three combined (recommended) |
| `POST` | `/feedback` | Submit outcome feedback |
| `POST` | `/approve` | Human reviewer approve/reject |
| `GET`  | `/pending-approvals` | List cases awaiting review |
| `GET`  | `/dashboard-stats` | Aggregate monitoring stats |

### Example: Full Assessment
```python
import requests

customer = {
    "customer_id": "CUST12345",
    "age": 34,
    "employment_type": "Self-Employed",
    "monthly_income": 35000,
    "income_last_month": 17000,
    "income_drop_ratio": 0.51,
    "credit_score": 530,
    "active_loans": 3,
    "total_outstanding_debt": 750000,
    "monthly_emi": 20000,
    "debt_to_income": 1.79,
    "savings_balance": 8000,
    "savings_depletion_rate": 0.60,
    "avg_monthly_spend": 28000,
    "spending_spike_ratio": 1.4,
    "late_payment_count": 3,
    "days_past_due": 18,
    "payment_cycling": 1,
    "new_loan_inquiries": 2,
    "loan_stacking": 1,
    "emi_to_income_ratio": 1.18,
    "debt_acceleration_velocity": 0.28,
    "funding_source_dependency": 1.4
}

response = requests.post("http://localhost:8000/full-assessment", json=customer)
result = response.json()

print(f"Risk Score: {result['risk']['risk_score']}/100")
print(f"Category:   {result['risk']['risk_category']}")
print(f"Action:     {result['intervention']['primary_action']['action_id']}")
```

### Example Response
```json
{
  "risk": {
    "risk_score": 78,
    "risk_probability": 0.781,
    "risk_category": "High",
    "model_votes": {"xgboost": 0.79, "lightgbm": 0.77},
    "requires_human_review": true
  },
  "explanation": {
    "summary_text": "CUST12345 has a risk score of 78/100 (High risk) and requires immediate attention.",
    "top_factors": [
      {"label": "Recent income drop", "shap_value": 0.31, "direction": "increases_risk", ...},
      {"label": "EMI-to-income ratio", "shap_value": 0.22, "direction": "increases_risk", ...}
    ]
  },
  "intervention": {
    "governance_tier": "human_review",
    "requires_human_approval": true,
    "primary_action": {
      "action_id": "emi_restructure_offer",
      "type": "Financial Relief",
      "channel": "App / Email",
      "urgency": "high",
      "message_preview": "Hi CUST12345, we'd like to offer you EMI restructuring..."
    }
  }
}
```

---

## 🖥️ Dashboard Guide

### Page 1 — 🎯 Risk Assessment
**Main assessment page.** Enter customer data or load a demo (High/Medium/Low risk).
- **Risk Gauge**: 0–100 dial with colour zones (Green/Yellow/Red)
- **SHAP Chart**: Horizontal bar chart of factor contributions
- **Factor Narratives**: Plain-English explanation per factor
- **Intervention Card**: Primary action + governance decision + human gate

### Page 2 — 💡 What-If Scenarios
**Improvement roadmap.** Shows which actions would reduce the risk score most.
- **Reduction Chart**: Bars sorted by score points saved
- **Scenario Table**: Rank, action, feasibility (immediate/short/medium), owner (customer/bank/both)
- **Combined Estimate**: If top-3 actions are applied together

### Page 3 — 📈 Risk Timeline
**12-month simulation.** Animates how a customer's risk changes over time.
- **5 Scenarios**: gradual_stress, sudden_shock, stacking_trap, success_story, random_walk
- **Live Streaming Mode**: Watch score update month-by-month in real time
- **Event Annotations**: Life events (income shock, loan taken, recovery) marked on chart

### Page 4 — 🕸️ Network Risk
**Co-borrower graph analysis.** Detects community risk invisible to individual models.
- **Graph Visualisation**: Nodes coloured by individual risk score
- **Network Amplification**: How much connected high-risk nodes raise the target score
- **Community Alert**: Triggered when cluster average risk > 55

### Page 5 — 📊 Monitoring & Drift
**Operations view.** Shows system health and model drift.
- **Recent Predictions**: Table + risk distribution pie chart
- **PSI Dashboard**: Per-feature Population Stability Index with colour coding
- **Retrain Alert**: Auto-flags if drift exceeds threshold

### Page 6 — ✅ Approval Queue
**Human-in-the-loop.** Lists all High/Medium cases awaiting reviewer decision.
- Approve / Reject / Modify with notes
- Auto-logged to audit database

---

## 📊 Data Pipeline

### Synthetic Data Generation (`data/simulate_data.py`)
```bash
python -m data.simulate_data
# → Generates data/customers.csv (5,000 records)
```

**Data Statistics:**
- Default rate: ~9% (realistic for retail banking)
- Income range: ₹8,000 – ₹3,00,000 / month
- Features: 22 raw → 27 after engineering
- Label: `will_default_30d` (1 = will miss payment in next 30 days)

### Feature Engineering (`data/feature_engineering.py`)
```python
from data.feature_engineering import FeaturePipeline

pipeline = FeaturePipeline()
X, y = pipeline.fit_transform(df)
pipeline.save("models/pipeline.pkl")
```

---

## 🤖 Model Details

### XGBoost
- 400 estimators, max_depth=5, learning_rate=0.05
- Scale pos weight = ~10× (handles class imbalance)
- AUC: ~0.70

### LightGBM
- 400 estimators, 63 leaves, learning_rate=0.05
- Similar imbalance handling
- AUC: ~0.67

### Attention Ensemble (Custom — No PyTorch Required)
Learns **softmax attention weights** over the two base model predictions using gradient descent on cross-entropy loss. Implemented in pure NumPy.

```
p_blend = softmax(w) · [p_xgb, p_lgb]
```

Training: 200 epochs, lr=0.05. Optimises decision threshold on F1.

**Why ensemble?** Single models are unstable on volatile financial behaviour. Ensemble reduces variance and false positives.

---

## ✨ Unique Powerful Features

### 1. 💡 What-If Scenario Engine
**Not seen in standard ML pipelines.** Perturbs each customer feature by realistic deltas, re-scores 16 scenarios, and ranks by risk reduction. Gives customers a **concrete improvement roadmap** (not just a score).

```python
from analysis.whatif_engine import WhatIfEngine
report = WhatIfEngine().analyse(customer)
# → "Pay off one loan → score drops by 12 pts (14% improvement)"
```

### 2. 📈 Streaming Risk Timeline
Simulates 12 months of risk evolution with 5 pre-built life scenarios (gradual stress, sudden shock, stacking trap, success story, random walk). Includes a **live streaming mode** that animates the score update in real time.

```python
from analysis.stream_simulator import StreamSimulator
timeline = StreamSimulator().simulate(customer, months=12, scenario="gradual_stress")
```

### 3. 🕸️ Graph-Based Network Risk
Builds a co-borrower relationship graph and detects **community-level risk invisible to individual models**. A high-risk neighbour amplifies the target customer's score by up to +15 points.

```python
from utils.graph_network import NetworkRiskEngine, CustomerGraph
engine = NetworkRiskEngine()
result = engine.score_with_network(customer, graph)
# → "Network amplification: +9 pts. Community alert: YES"
```

### 4. 📉 PSI Drift Detector
Monitors **Population Stability Index** across all 27 features automatically. Flags when production data drifts from training baseline and triggers a retrain recommendation.

```python
from analysis.drift_detector import DriftDetector
report = DriftDetector().analyse(current_data)
# → "2 features in drift zone. Retraining recommended."
```

### 5. 📄 Auto HTML Report Generator
Generates a **self-contained, printable HTML audit report** with risk gauge, SHAP table, intervention plan, what-if scenarios, and network analysis — ready for regulators or relationship managers.

```python
from reports.report_generator import generate_report
html = generate_report(risk_result, explanation, plan, whatif_report)
```

### 6. 🔄 Feedback Loop (Continuous Learning)
Every prediction, human decision, and customer outcome is logged to SQLite. The feedback loop tracks:
- Which interventions were accepted vs ignored
- Which High-risk customers actually defaulted
- Model accuracy over time (for scheduled retraining)

### 7. 👥 Human-in-the-Loop Governance
Three-tier governance:
| Score | Tier | Action |
|-------|------|--------|
| ≥ 70 | `critical` | RM escalation + mandatory human approval |
| 50–69 | `human_review` | Human approval before any outreach |
| 30–49 | `auto` | Auto-approved suggestions |
| < 30 | `auto` | Monitor only |

### 8. 🎭 Attention-Based Ensemble (Pure NumPy)
Custom attention mechanism that learns optimal blending weights across base models without requiring PyTorch/TensorFlow. The softmax weights are trained via gradient descent on the training set.

---

## 🚀 Deployment Guide

### Option A: Local Development
```bash
# Terminal 1 — API
uvicorn api.main:app --reload --port 8000

# Terminal 2 — Dashboard
streamlit run dashboard/app.py --server.port 8501
```

### Option B: Streamlit Cloud
1. Push to GitHub
2. Connect repo at share.streamlit.io
3. Set `Main file path`: `dashboard/app.py`
4. Add `requirements.txt` to repo root

### Option C: Docker (Production)
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
RUN python -m models.train_models
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Option D: AWS
- **API**: AWS Lambda + API Gateway (or ECS Fargate)
- **Dashboard**: AWS App Runner (Streamlit)
- **Database**: Amazon DynamoDB (replace SQLite)
- **Streaming**: Amazon Kinesis (replace simulator)
- **Models**: Amazon SageMaker (for retraining pipeline)

### Environment Variables
```bash
LOW_RISK_THRESHOLD=0.30
HIGH_RISK_THRESHOLD=0.60
API_HOST=0.0.0.0
API_PORT=8000
N_TRAINING_CUSTOMERS=5000
```

---

## 👥 Team & References

**Team SarvaConquerors** — VIT Pune, Maharashtra

### Academic References
1. Khandani, Kim & Lo (2010) — *Consumer credit-risk models via machine learning* — Journal of Banking & Finance
2. Lessmann et al. (2015) — *Benchmarking classification algorithms for credit scoring* — EJOR
3. Crook, Edelman & Thomas (2007) — *Recent developments in consumer credit risk assessment* — EJOR
4. Basel Committee (2000) — *Principles for the Management of Credit Risk* — BIS

### Data Sources Used
- FRED (Federal Reserve Economic Data) — macro context
- SEC EDGAR — public company filings
- Kaggle synthetic financial datasets (for validation)

### Tech Stack
| Category | Technology |
|----------|-----------|
| ML | XGBoost, LightGBM, SHAP |
| API | FastAPI, Pydantic, Uvicorn |
| Dashboard | Streamlit, Plotly |
| Database | SQLite → DynamoDB (prod) |
| Streaming | Custom simulator → Kafka/Kinesis (prod) |
| Deployment | Docker, AWS, Streamlit Cloud |

---

## 📜 License
MIT License — See LICENSE file.

---

*Built with ❤️ for ZerveHack 2026 — Predict. Intervene. Protect.*

"""
config.py
Centralized configuration for EarlyAssist.
Override via environment variables in production.
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).parent

# ── Risk Thresholds ───────────────────────────────────────────────────────────
LOW_RISK_THRESHOLD    = float(os.getenv("LOW_RISK_THRESHOLD",  "0.30"))
HIGH_RISK_THRESHOLD   = float(os.getenv("HIGH_RISK_THRESHOLD", "0.60"))

# ── Model Paths ───────────────────────────────────────────────────────────────
MODELS_DIR   = BASE_DIR / "models"
XGB_PATH     = MODELS_DIR / "xgb_model.pkl"
LGB_PATH     = MODELS_DIR / "lgb_model.pkl"
ENSEMBLE_PATH= MODELS_DIR / "ensemble.pkl"
PIPELINE_PATH= MODELS_DIR / "pipeline.pkl"
META_PATH    = MODELS_DIR / "model_meta.json"

# ── Data Paths ────────────────────────────────────────────────────────────────
DATA_DIR     = BASE_DIR / "data"
CUSTOMERS_CSV= DATA_DIR / "customers.csv"

# ── Monitoring ────────────────────────────────────────────────────────────────
DB_PATH      = BASE_DIR / "monitoring" / "earlyassist_audit.db"

# ── API ───────────────────────────────────────────────────────────────────────
API_HOST     = os.getenv("API_HOST", "0.0.0.0")
API_PORT     = int(os.getenv("API_PORT", "8000"))

# ── Drift Detection ───────────────────────────────────────────────────────────
PSI_WARNING  = 0.10
PSI_CRITICAL = 0.20

# ── Network Risk ──────────────────────────────────────────────────────────────
HUB_DEGREE_THRESHOLD = 3

# ── Report ────────────────────────────────────────────────────────────────────
REPORTS_DIR  = BASE_DIR / "reports"

# ── Training ──────────────────────────────────────────────────────────────────
N_TRAINING_CUSTOMERS = int(os.getenv("N_TRAINING_CUSTOMERS", "5000"))
TRAIN_SEED           = 42

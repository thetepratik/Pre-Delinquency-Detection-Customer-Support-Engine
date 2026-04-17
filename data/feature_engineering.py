"""
feature_engineering.py
Transforms raw customer data into model-ready features.

Produces:
    - Numeric feature matrix X
    - Label vector y
    - Feature names list
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from pathlib import Path
import joblib

# ──────────────────────────────────────────────────────────────────────────────
# FEATURE GROUPS
# ──────────────────────────────────────────────────────────────────────────────

NUMERIC_FEATURES = [
    "age",
    "monthly_income",
    "income_drop_ratio",
    "credit_score",
    "active_loans",
    "total_outstanding_debt",
    "monthly_emi",
    "debt_to_income",
    "savings_balance",
    "savings_depletion_rate",
    "avg_monthly_spend",
    "spending_spike_ratio",
    "late_payment_count",
    "days_past_due",
    "new_loan_inquiries",
    "emi_to_income_ratio",
    "debt_acceleration_velocity",
    "funding_source_dependency",
]

BINARY_FEATURES = [
    "payment_cycling",
    "loan_stacking",
]

CATEGORICAL_FEATURES = ["employment_type"]

LABEL = "will_default_30d"

# ──────────────────────────────────────────────────────────────────────────────
# DERIVED / ENGINEERED FEATURES
# ──────────────────────────────────────────────────────────────────────────────

def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add composite risk signals on top of raw columns."""
    df = df.copy()

    # 1. Stress index: weighted sum of top risk signals (0–1)
    df["stress_index"] = (
        0.25 * df["income_drop_ratio"].clip(0, 1)
        + 0.20 * (df["late_payment_count"] / 6).clip(0, 1)
        + 0.20 * df["emi_to_income_ratio"].clip(0, 1)
        + 0.15 * df["savings_depletion_rate"].clip(0, 1)
        + 0.10 * df["spending_spike_ratio"].clip(0, 3) / 3
        + 0.10 * df["debt_acceleration_velocity"].clip(0, 0.5) / 0.5
    ).clip(0, 1)

    # 2. Affordability gap: EMI vs disposable income
    df["affordability_gap"] = (
        df["monthly_emi"] - (df["monthly_income"] - df["avg_monthly_spend"])
    ).clip(-100_000, 100_000)

    # 3. Credit utilisation proxy (debt vs reasonable credit line)
    df["credit_utilisation"] = (df["total_outstanding_debt"] / (df["monthly_income"] * 24 + 1)).clip(0, 5)

    # 4. Behaviour composite: cycling + stacking + inquiries
    df["behaviour_risk_score"] = (
        df["payment_cycling"] * 3
        + df["loan_stacking"] * 3
        + df["new_loan_inquiries"]
    ).clip(0, 10) / 10  # normalise to 0-1

    # 5. Normalised credit score (inverted — higher score = lower risk)
    df["credit_score_norm"] = ((850 - df["credit_score"]) / 550).clip(0, 1)

    # 6. Income-to-debt service coverage
    df["debt_service_coverage"] = (
        df["monthly_income"] / (df["monthly_emi"] + 1)
    ).clip(0, 20) / 20

    return df


ENGINEERED_FEATURES = [
    "stress_index",
    "affordability_gap",
    "credit_utilisation",
    "behaviour_risk_score",
    "credit_score_norm",
    "debt_service_coverage",
]

ALL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + ["employment_type_encoded"] + ENGINEERED_FEATURES


# ──────────────────────────────────────────────────────────────────────────────
# PIPELINE CLASS
# ──────────────────────────────────────────────────────────────────────────────

class FeaturePipeline:
    """Fit-transform pipeline for EarlyAssist features."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names: list[str] = []
        self._fitted = False

    # ── fit ──────────────────────────────────────────────────────────────────
    def fit(self, df: pd.DataFrame) -> "FeaturePipeline":
        df = add_engineered_features(df)
        self.label_encoder.fit(df["employment_type"])
        df["employment_type_encoded"] = self.label_encoder.transform(df["employment_type"])

        feature_cols = NUMERIC_FEATURES + BINARY_FEATURES + ["employment_type_encoded"] + ENGINEERED_FEATURES
        self.feature_names = feature_cols
        self.scaler.fit(df[feature_cols])
        self._fitted = True
        return self

    # ── transform ────────────────────────────────────────────────────────────
    def transform(self, df: pd.DataFrame, scale: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Returns (X, y) where X is the feature matrix and y is the label."""
        df = add_engineered_features(df)
        df["employment_type_encoded"] = self.label_encoder.transform(df["employment_type"])

        X_raw = df[self.feature_names].values.astype(np.float32)
        y = df[LABEL].values if LABEL in df.columns else np.zeros(len(df), dtype=int)

        X = self.scaler.transform(X_raw) if scale else X_raw
        return X, y

    # ── fit_transform ─────────────────────────────────────────────────────────
    def fit_transform(self, df: pd.DataFrame, scale: bool = True):
        return self.fit(df).transform(df, scale=scale)

    # ── single-row inference dict ─────────────────────────────────────────────
    def transform_dict(self, customer: dict, scale: bool = True) -> np.ndarray:
        """Transform a single customer dict into a feature vector."""
        row = pd.DataFrame([customer])
        # Fill defaults for any missing columns
        for col in NUMERIC_FEATURES + BINARY_FEATURES:
            if col not in row:
                row[col] = 0
        if "employment_type" not in row:
            row["employment_type"] = "Salaried"
        X, _ = self.transform(row, scale=scale)
        return X

    # ── persistence ───────────────────────────────────────────────────────────
    def save(self, path: str | Path = "models/pipeline.pkl"):
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path = "models/pipeline.pkl") -> "FeaturePipeline":
        return joblib.load(path)


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from data.simulate_data import simulate_customers

    df = simulate_customers(5_000)
    pipeline = FeaturePipeline()
    X, y = pipeline.fit_transform(df)

    print(f"✅  Feature matrix shape : {X.shape}")
    print(f"    Label vector shape   : {y.shape}")
    print(f"    Feature names ({len(pipeline.feature_names)}):")
    for i, name in enumerate(pipeline.feature_names, 1):
        print(f"      {i:2d}. {name}")
    print(f"\n    Positive label rate  : {y.mean():.1%}")

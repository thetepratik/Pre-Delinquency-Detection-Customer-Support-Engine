# ```python
"""
train_models.py
Trains XGBoost + LightGBM + Attention ensemble.
Saves models + SHAP-compatible booster.

Run:
    python -m models.train_models
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import joblib
import json
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, classification_report,
    average_precision_score, brier_score_loss
)

import xgboost as xgb
import lightgbm as lgb

from data.simulate_data import simulate_customers
from data.feature_engineering import FeaturePipeline
from models.attention_ensemble import AttentionEnsemble

MODELS_DIR = Path(__file__).parent
SEED = 42


# ──────────────────────────────────────────────────────────────────────────────
# MODEL BUILDERS
# ──────────────────────────────────────────────────────────────────────────────

def build_xgboost(scale_pos_weight: float = 3.0) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=-1,
        verbosity=0,
    )


def build_lightgbm(scale_pos_weight: float = 3.0) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=SEED,
        n_jobs=-1,
        verbosity=-1,
    )


# ──────────────────────────────────────────────────────────────────────────────
# TRAINING PIPELINE
# ──────────────────────────────────────────────────────────────────────────────

def train(n_customers: int = 5000, save: bool = True) -> dict:

    print("=" * 60)
    print("  EarlyAssist — Model Training")
    print("=" * 60)

    # ── 1. Data ───────────────────────────────────────────────────────────────
    print("\n[1/5] Generating synthetic data …")
    df = simulate_customers(n_customers)

    print(f"      {len(df):,} customers")
    print(f"      Default rate: {df['will_default_30d'].mean():.2%}")

    # ── 2. Features ───────────────────────────────────────────────────────────
    print("\n[2/5] Engineering features …")
    pipeline = FeaturePipeline()

    X, y = pipeline.fit_transform(df, scale=False)

    print(f"      Feature matrix shape: {X.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=SEED
    )

    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    print(f"      Train size: {len(X_train)}")
    print(f"      Test size : {len(X_test)}")
    print(f"      Pos weight: {pos_weight:.2f}")

    # ── 3. Base models ────────────────────────────────────────────────────────
    print("\n[3/5] Training base models …")

    # XGBoost
    xgb_model = build_xgboost(scale_pos_weight=pos_weight)

    xgb_model.fit(
        X_train,
        y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
    xgb_auc = roc_auc_score(y_test, xgb_proba)

    print(f"      XGBoost AUC: {xgb_auc:.4f}")

    # LightGBM
    lgb_model = build_lightgbm(scale_pos_weight=pos_weight)

    lgb_model.fit(X_train, y_train)

    lgb_proba = lgb_model.predict_proba(X_test)[:, 1]
    lgb_auc = roc_auc_score(y_test, lgb_proba)

    print(f"      LightGBM AUC: {lgb_auc:.4f}")

    # ── 4. Attention Ensemble ────────────────────────────────────────────────
    print("\n[4/5] Training attention ensemble …")

    proba_train_xgb = xgb_model.predict_proba(X_train)[:, 1]
    proba_train_lgb = lgb_model.predict_proba(X_train)[:, 1]

    proba_train_mat = np.stack([proba_train_xgb, proba_train_lgb], axis=1)

    proba_test_mat = np.stack([xgb_proba, lgb_proba], axis=1)

    ensemble = AttentionEnsemble(n_models=2)
    ensemble.fit(proba_train_mat, y_train)

    ens_proba = ensemble.predict_proba(proba_test_mat)

    ens_auc = roc_auc_score(y_test, ens_proba)
    ens_ap = average_precision_score(y_test, ens_proba)
    ens_brier = brier_score_loss(y_test, ens_proba)

    print(f"      Ensemble AUC  : {ens_auc:.4f}")
    print(f"      Avg Precision : {ens_ap:.4f}")
    print(f"      Brier Score   : {ens_brier:.4f}")
    print(f"      Weights       : {ensemble.weights}")
    print(f"      Threshold     : {ensemble.threshold:.3f}")

    preds = ensemble.predict(proba_test_mat)

    print("\n      Classification Report:")
    print(classification_report(
        y_test,
        preds,
        target_names=["No Default", "Default"],
        digits=3
    ))

    # ── 5. Save ───────────────────────────────────────────────────────────────
    if save:
        print("\n[5/5] Saving models …")

        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        # Save models
        joblib.dump(xgb_model, MODELS_DIR / "xgb_model.pkl")
        joblib.dump(lgb_model, MODELS_DIR / "lgb_model.pkl")
        joblib.dump(ensemble, MODELS_DIR / "ensemble.pkl")

        # ✅ CRITICAL FIX: Save XGBoost Booster for SHAP
        booster = xgb_model.get_booster()
        booster.save_model(str(MODELS_DIR / "xgb_booster.json"))

        # Save pipeline
        pipeline.save(MODELS_DIR / "pipeline.pkl")

        # Metadata
        meta = {
            "xgb_auc": round(xgb_auc, 4),
            "lgb_auc": round(lgb_auc, 4),
            "ensemble_auc": round(ens_auc, 4),
            "avg_precision": round(ens_ap, 4),
            "brier_score": round(ens_brier, 4),
            "ensemble_weights": ensemble.weights.tolist(),
            "decision_threshold": float(ensemble.threshold),
            "feature_names": pipeline.feature_names,
            "n_features": len(pipeline.feature_names),
            "training_samples": len(X_train),
            "positive_rate": float(y.mean()),
        }

        with open(MODELS_DIR / "model_meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        print(f"      Saved to {MODELS_DIR}/")
        print("✅ Training complete!")

    return {
        "xgb": xgb_model,
        "lgb": lgb_model,
        "ensemble": ensemble,
        "pipeline": pipeline,
    }


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    train(n_customers=5000, save=True)
# ```

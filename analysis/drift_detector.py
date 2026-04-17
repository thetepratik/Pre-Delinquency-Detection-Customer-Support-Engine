"""
drift_detector.py
Model Drift Detection Engine

Monitors:
  1. Population Stability Index (PSI) for input features
  2. Risk score distribution shift over time
  3. Label drift (if ground truth is available)
  4. Automated alert if drift exceeds threshold

PSI interpretation:
  < 0.10  → No significant change (green)
  0.10–0.20 → Moderate change, monitor closely (yellow)
  > 0.20  → Significant drift — retrain recommended (red)
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
from dataclasses import dataclass, asdict
from pathlib import Path
import json

# ──────────────────────────────────────────────────────────────────────────────
# DATA CLASSES
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class FeatureDriftResult:
    feature: str
    psi_score: float
    status: str        # "stable" | "warning" | "drift"
    status_emoji: str
    baseline_mean: float
    current_mean: float
    mean_shift_pct: float

    def to_dict(self):
        return asdict(self)


@dataclass
class DriftReport:
    total_features_checked: int
    stable_count: int
    warning_count: int
    drift_count: int
    overall_psi: float
    overall_status: str
    retrain_recommended: bool
    feature_results: list[FeatureDriftResult]
    score_distribution_shift: float
    generated_at: str

    def to_dict(self):
        return {
            "total_features_checked": self.total_features_checked,
            "stable_count": self.stable_count,
            "warning_count": self.warning_count,
            "drift_count": self.drift_count,
            "overall_psi": round(self.overall_psi, 4),
            "overall_status": self.overall_status,
            "retrain_recommended": self.retrain_recommended,
            "score_distribution_shift": round(self.score_distribution_shift, 4),
            "generated_at": self.generated_at,
            "feature_results": [f.to_dict() for f in self.feature_results],
        }


# ──────────────────────────────────────────────────────────────────────────────
# CORE PSI FUNCTION
# ──────────────────────────────────────────────────────────────────────────────

def compute_psi(baseline: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """
    Compute Population Stability Index between baseline and current distributions.
    Uses equal-frequency binning on baseline.
    """
    baseline = np.array(baseline, dtype=float)
    current  = np.array(current,  dtype=float)

    # Create bins from baseline quantiles
    quantiles = np.linspace(0, 100, bins + 1)
    bin_edges = np.unique(np.percentile(baseline, quantiles))
    if len(bin_edges) < 2:
        return 0.0

    def bucket(arr, edges):
        counts, _ = np.histogram(arr, bins=edges)
        proportions = counts / max(1, len(arr))
        proportions = np.where(proportions == 0, 1e-4, proportions)  # avoid log(0)
        return proportions

    base_props = bucket(baseline, bin_edges)
    curr_props = bucket(current,  bin_edges)

    # Align lengths
    min_len = min(len(base_props), len(curr_props))
    base_props = base_props[:min_len]
    curr_props = curr_props[:min_len]

    psi = np.sum((curr_props - base_props) * np.log(curr_props / base_props))
    return float(np.clip(psi, 0, 10))


def psi_to_status(psi: float) -> tuple[str, str]:
    if psi < 0.10:
        return "stable",  "🟢"
    elif psi < 0.20:
        return "warning", "🟡"
    else:
        return "drift",   "🔴"


# ──────────────────────────────────────────────────────────────────────────────
# DRIFT DETECTOR CLASS
# ──────────────────────────────────────────────────────────────────────────────

class DriftDetector:
    """
    Compares two datasets (baseline vs current) for statistical drift.
    Baseline is typically the training distribution.
    Current is a window of recent production data.
    """

    def __init__(self, baseline_df: pd.DataFrame | None = None):
        self.baseline_df = baseline_df

    def set_baseline(self, df: pd.DataFrame) -> "DriftDetector":
        self.baseline_df = df
        return self

    def load_baseline_from_csv(self, path: str = "data/customers.csv") -> "DriftDetector":
        self.baseline_df = pd.read_csv(path)
        return self

    # ── Main analysis ─────────────────────────────────────────────────────────
    def analyse(
        self,
        current_df: pd.DataFrame,
        features_to_check: list[str] | None = None,
    ) -> DriftReport:
        import datetime

        if self.baseline_df is None:
            raise ValueError("Baseline data not set. Call set_baseline() or load_baseline_from_csv().")

        numeric_cols = self.baseline_df.select_dtypes(include=[np.number]).columns.tolist()

        if features_to_check:
            numeric_cols = [c for c in features_to_check if c in numeric_cols]

        results: list[FeatureDriftResult] = []

        for feat in numeric_cols:
            if feat not in current_df.columns:
                continue

            base_vals = self.baseline_df[feat].dropna().values
            curr_vals = current_df[feat].dropna().values

            if len(base_vals) < 5 or len(curr_vals) < 5:
                continue

            psi = compute_psi(base_vals, curr_vals)
            status, emoji = psi_to_status(psi)

            base_mean = float(np.mean(base_vals))
            curr_mean = float(np.mean(curr_vals))
            shift_pct = round((curr_mean - base_mean) / max(abs(base_mean), 1e-6) * 100, 2)

            results.append(FeatureDriftResult(
                feature=feat,
                psi_score=round(psi, 4),
                status=status,
                status_emoji=emoji,
                baseline_mean=round(base_mean, 4),
                current_mean=round(curr_mean, 4),
                mean_shift_pct=shift_pct,
            ))

        # Sort by PSI descending (worst first)
        results.sort(key=lambda x: -x.psi_score)

        # Aggregate stats
        stable  = sum(1 for r in results if r.status == "stable")
        warning = sum(1 for r in results if r.status == "warning")
        drift   = sum(1 for r in results if r.status == "drift")

        overall_psi = np.mean([r.psi_score for r in results]) if results else 0.0
        overall_status, _ = psi_to_status(overall_psi)
        retrain = drift >= 2 or overall_psi > 0.20

        # Score distribution shift (if risk_score available)
        score_shift = 0.0
        if "risk_score" in self.baseline_df.columns and "risk_score" in current_df.columns:
            score_shift = compute_psi(
                self.baseline_df["risk_score"].dropna().values,
                current_df["risk_score"].dropna().values,
            )

        return DriftReport(
            total_features_checked=len(results),
            stable_count=stable,
            warning_count=warning,
            drift_count=drift,
            overall_psi=float(overall_psi),
            overall_status=overall_status,
            retrain_recommended=retrain,
            feature_results=results,
            score_distribution_shift=score_shift,
            generated_at=datetime.datetime.utcnow().isoformat(),
        )

    # ── Simulate drift for demo purposes ─────────────────────────────────────
    @staticmethod
    def simulate_drift(baseline_df: pd.DataFrame, severity: float = 0.3) -> pd.DataFrame:
        """
        Create a synthetic 'current' dataset with drift injected.
        Useful for testing without real production data.
        severity: 0.0 = no drift, 1.0 = extreme drift
        """
        current = baseline_df.copy()
        np.random.seed(99)

        # Inject distribution shifts in key features
        n = len(current)
        current["income_drop_ratio"] += np.random.uniform(0, severity * 0.5, n)
        current["late_payment_count"] = (current["late_payment_count"] * (1 + severity)).clip(0, 6).astype(int)
        current["spending_spike_ratio"] *= (1 + severity * 0.4)
        current["emi_to_income_ratio"] *= (1 + severity * 0.5)
        current["savings_depletion_rate"] += np.random.uniform(0, severity * 0.3, n)

        # Clip to valid ranges
        current["income_drop_ratio"] = current["income_drop_ratio"].clip(0, 1)
        current["savings_depletion_rate"] = current["savings_depletion_rate"].clip(0, 1)
        current["spending_spike_ratio"] = current["spending_spike_ratio"].clip(0.5, 3.0)

        return current


# ──────────────────────────────────────────────────────────────────────────────
# QUICK TEST
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading baseline data …")
    detector = DriftDetector()
    detector.load_baseline_from_csv("data/customers.csv")
    baseline = detector.baseline_df

    print("Simulating production drift (severity=0.4) …")
    current_data = DriftDetector.simulate_drift(baseline, severity=0.4)

    key_features = [
        "income_drop_ratio", "late_payment_count", "emi_to_income_ratio",
        "spending_spike_ratio", "savings_depletion_rate", "payment_cycling",
        "loan_stacking", "debt_to_income", "credit_score",
    ]

    report = detector.analyse(current_data, features_to_check=key_features)

    print(f"\n{'='*60}")
    print(f"  DRIFT REPORT — {report.generated_at[:10]}")
    print(f"{'='*60}")
    print(f"  Overall PSI     : {report.overall_psi:.4f}  {report.overall_status.upper()}")
    print(f"  Retrain needed  : {'⚠️ YES' if report.retrain_recommended else '✅ NO'}")
    print(f"  Stable features : {report.stable_count}")
    print(f"  Warning         : {report.warning_count}")
    print(f"  Drift detected  : {report.drift_count}")
    print(f"\n  Feature-level PSI:")
    print(f"  {'Feature':<35} {'PSI':>8}  Status")
    print(f"  {'-'*55}")
    for r in report.feature_results:
        print(f"  {r.feature:<35} {r.psi_score:>8.4f}  {r.status_emoji} {r.status}")

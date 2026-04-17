"""
simulate_data.py
Generates synthetic customer financial + behavioral data for the
Pre-Delinquency Detection Engine.

Run:
    python -m data.simulate_data            # saves data/customers.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path
import random

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def _clamp(arr, lo, hi):
    return np.clip(arr, lo, hi)

def _bernoulli(p, n):
    return (np.random.rand(n) < p).astype(int)


# ──────────────────────────────────────────────────────────────────────────────
# CORE GENERATOR
# ──────────────────────────────────────────────────────────────────────────────

def simulate_customers(n: int = 5_000) -> pd.DataFrame:
    """
    Simulate n customer records with financial + behavioural features.

    Returns a DataFrame with:
        - Demographics
        - Income / employment
        - Loan & debt info
        - Transaction behaviour (last 3 months)
        - Behavioral stress signals
        - Ground-truth label (will_default_30d)
    """
    # ── Demographics ────────────────────────────────────────────────────────
    ages = np.random.randint(22, 65, n)
    employment_types = np.random.choice(
        ["Salaried", "Self-Employed", "Contract", "Unemployed"],
        n, p=[0.55, 0.25, 0.15, 0.05]
    )
    employment_risk = {
        "Salaried": 0.0, "Self-Employed": 0.15,
        "Contract": 0.25, "Unemployed": 0.55
    }
    emp_risk = np.array([employment_risk[e] for e in employment_types])

    # ── Income ──────────────────────────────────────────────────────────────
    base_income = np.random.lognormal(mean=10.8, sigma=0.6, size=n)   # ₹ ~monthly
    base_income = _clamp(base_income, 8_000, 300_000)

    # Simulate income drop (some customers lost income last month)
    income_drop_flag = _bernoulli(0.18, n)
    income_last_month = base_income * (1 - income_drop_flag * np.random.uniform(0.2, 0.7, n))

    income_drop_ratio = _clamp(
        (base_income - income_last_month) / (base_income + 1), 0, 1
    )

    # ── Loans ────────────────────────────────────────────────────────────────
    active_loans = np.random.poisson(lam=1.4, size=n)
    active_loans = _clamp(active_loans, 0, 6)

    total_outstanding_debt = (
        active_loans * np.random.lognormal(mean=10.5, sigma=0.8, size=n)
    )
    total_outstanding_debt = _clamp(total_outstanding_debt, 0, 5_000_000)

    monthly_emi = total_outstanding_debt / np.random.randint(12, 60, n)
    monthly_emi = _clamp(monthly_emi, 0, 80_000)

    debt_to_income = _clamp(total_outstanding_debt / (base_income * 12 + 1), 0, 20)

    # ── Credit score ────────────────────────────────────────────────────────
    credit_score = (
        850
        - (active_loans * 20)
        - (debt_to_income * 30)
        - (income_drop_flag * 40)
        + np.random.normal(0, 30, n)
        - emp_risk * 80
    )
    credit_score = _clamp(credit_score, 300, 850).astype(int)

    # ── Savings ─────────────────────────────────────────────────────────────
    savings_balance = base_income * np.random.uniform(0, 6, n)
    savings_change_3m = savings_balance * np.random.uniform(-0.5, 0.3, n)
    savings_depletion_rate = _clamp(
        -savings_change_3m / (savings_balance + 1), 0, 1
    )

    # ── Transaction behaviour (3 months) ────────────────────────────────────
    avg_monthly_spend = base_income * np.random.uniform(0.3, 1.2, n)
    spending_last_month = avg_monthly_spend * np.random.uniform(0.7, 1.5, n)
    spending_spike_ratio = _clamp(
        spending_last_month / (avg_monthly_spend + 1), 0, 3
    )

    # ── Payment behaviour ────────────────────────────────────────────────────
    # Number of late payments in last 6 months (0-6)
    late_payment_count = np.random.poisson(lam=0.4 + emp_risk * 2 + income_drop_flag * 1.5, size=n)
    late_payment_count = _clamp(late_payment_count, 0, 6).astype(int)

    # Days past due on most recent payment (0 if on time)
    days_past_due = (late_payment_count > 0) * np.random.randint(1, 45, n)
    days_past_due = _clamp(days_past_due, 0, 44).astype(int)   # cap at <45 (pre-delinquency)

    # Payment cycling: paying minimum balance only (rolling credit)
    payment_cycling = _bernoulli(0.15 + emp_risk * 0.2 + (late_payment_count > 2) * 0.3, n)

    # ── Loan stacking signal ──────────────────────────────────────────────────
    # New loan inquiries in last 90 days
    new_loan_inquiries = np.random.poisson(lam=0.3 + active_loans * 0.3, size=n)
    new_loan_inquiries = _clamp(new_loan_inquiries, 0, 5).astype(int)

    loan_stacking = (new_loan_inquiries >= 2).astype(int)

    # ── Debt acceleration velocity ────────────────────────────────────────────
    debt_growth_3m = (active_loans > 0) * np.random.uniform(-0.05, 0.3, n)
    debt_acceleration_velocity = _clamp(debt_growth_3m, 0, 0.5)

    # ── EMI to income ratio ───────────────────────────────────────────────────
    emi_to_income_ratio = _clamp(monthly_emi / (income_last_month + 1), 0, 2)

    # ── Funding source dependency ─────────────────────────────────────────────
    # High if customer depends on short-term credit for daily expenses
    funding_source_dependency = _clamp(
        (avg_monthly_spend / (income_last_month + 1)) * payment_cycling, 0, 3
    )

    # ── LABEL GENERATION ─────────────────────────────────────────────────────
    # Probability of becoming delinquent in next 30 days
    risk_logit = (
        -4.5
        + 2.5 * (late_payment_count / 6)
        + 1.8 * income_drop_ratio
        + 1.4 * (emi_to_income_ratio > 0.5).astype(float)
        + 1.2 * payment_cycling
        + 1.0 * loan_stacking
        + 0.8 * (debt_to_income > 5).astype(float)
        + 0.7 * (spending_spike_ratio > 1.3).astype(float)
        + 0.6 * savings_depletion_rate
        + 0.5 * emp_risk
        + 0.4 * debt_acceleration_velocity * 5
        + 0.3 * (credit_score < 600).astype(float)
        + 0.2 * (days_past_due > 15).astype(float)
        + np.random.normal(0, 0.5, n)   # noise
    )
    p_default = 1 / (1 + np.exp(-risk_logit))
    will_default = (np.random.rand(n) < p_default).astype(int)

    # ── Assemble DataFrame ────────────────────────────────────────────────────
    df = pd.DataFrame({
        "customer_id":              [f"CUST{i:05d}" for i in range(n)],
        # demographics
        "age":                      ages,
        "employment_type":          employment_types,
        # income
        "monthly_income":           np.round(base_income, 2),
        "income_last_month":        np.round(income_last_month, 2),
        "income_drop_ratio":        np.round(income_drop_ratio, 4),
        # credit
        "credit_score":             credit_score,
        "active_loans":             active_loans,
        "total_outstanding_debt":   np.round(total_outstanding_debt, 2),
        "monthly_emi":              np.round(monthly_emi, 2),
        "debt_to_income":           np.round(debt_to_income, 4),
        # savings
        "savings_balance":          np.round(savings_balance, 2),
        "savings_depletion_rate":   np.round(savings_depletion_rate, 4),
        # transactions
        "avg_monthly_spend":        np.round(avg_monthly_spend, 2),
        "spending_spike_ratio":     np.round(spending_spike_ratio, 4),
        # payment behaviour
        "late_payment_count":       late_payment_count,
        "days_past_due":            days_past_due,
        "payment_cycling":          payment_cycling,
        # loan signals
        "new_loan_inquiries":       new_loan_inquiries,
        "loan_stacking":            loan_stacking,
        # stress signals
        "emi_to_income_ratio":      np.round(emi_to_income_ratio, 4),
        "debt_acceleration_velocity": np.round(debt_acceleration_velocity, 4),
        "funding_source_dependency":  np.round(funding_source_dependency, 4),
        # label
        "will_default_30d":         will_default,
    })

    return df


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    out_path = Path(__file__).parent / "customers.csv"
    df = simulate_customers(n=5_000)

    # Quick sanity check
    default_rate = df["will_default_30d"].mean()
    print(f"✅  Generated {len(df):,} customer records")
    print(f"    Default rate   : {default_rate:.1%}")
    print(f"    Feature columns: {len(df.columns) - 2}")  # exclude id + label
    print(f"    Saving to      : {out_path}")

    df.to_csv(out_path, index=False)
    print("Done.")

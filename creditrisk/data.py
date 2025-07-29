"""Synthetic consumer loan applications with a default outcome.

No public dataset is downloaded: applicants, loans and outcomes are generated
with a fixed seed. Default risk comes from a latent score with realistic
drivers (debt burden, utilization, delinquencies, credit history length,
recent inquiries) including some non-linear effects and interactions, so a
linear model should not be able to capture everything.

Applications are spread over 2022-2024 (`issue_date`) so models can be tested
out of time: trained on older loans, scored on newer ones. Later vintages are
slightly riskier, as if underwriting loosened.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GRADES = list("ABCDEFG")
PURPOSES = ["debt_consolidation", "credit_card", "home_improvement", "car", "medical", "small_business", "other"]
HOME = ["rent", "mortgage", "own"]


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def generate(n: int = 20000, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 70, n)
    income = np.round(np.exp(rng.normal(10.9, 0.5, n)), -2)  # annual, median ~54k
    emp_years = np.clip(rng.gamma(2.0, 3.0, n), 0, 40).round(1)
    emp_years = np.minimum(emp_years, age - 18)
    home = rng.choice(HOME, n, p=[0.45, 0.40, 0.15])
    purpose = rng.choice(PURPOSES, n, p=[0.40, 0.20, 0.10, 0.10, 0.05, 0.05, 0.10])
    history = np.clip(age - 18 - rng.gamma(2, 2, n), 0.5, None).round(1)
    open_acc = rng.poisson(8, n) + 1
    utilization = np.clip(rng.beta(2, 3, n) * 1.15, 0, 1.2).round(3)
    delinq = rng.poisson(0.25, n)
    inquiries = rng.poisson(0.8, n)
    other_debt = income * np.clip(rng.normal(0.18, 0.09, n), 0, None) / 12  # monthly

    term = rng.choice([36, 60], n, p=[0.7, 0.3])
    amount = np.round(np.clip(income * rng.uniform(0.05, 0.45, n), 1000, 40000), -2)
    issue = pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 3 * 365, n), unit="D")
    vintage = (issue - pd.Timestamp("2022-01-01")).days.to_numpy() / 365

    # the lender's own grade: a noisy view of risk from bureau data
    bureau = (1.8 * utilization + 0.45 * delinq + 0.22 * inquiries - 0.04 * history
              + rng.normal(0, 0.6, n))
    grade_idx = np.clip(np.digitize(bureau, np.quantile(bureau, [0.15, 0.35, 0.55, 0.72, 0.85, 0.94])), 0, 6)
    rate = np.round(0.06 + 0.035 * grade_idx + rng.normal(0, 0.006, n) + 0.01 * (term == 60), 4)
    r = rate / 12
    installment = amount * r / (1 - (1 + r) ** -term)
    dti = np.round(100 * (other_debt + installment) / (income / 12), 2)

    # true default process
    z = (-2.45
         + 0.045 * np.maximum(dti - 20, 0)                    # burden bites above ~20%
         + 1.4 * np.maximum(utilization - 0.6, 0) * 2.5        # high utilization
         + 0.55 * np.minimum(delinq, 3)
         + 0.25 * inquiries
         - 0.35 * np.log1p(history)
         - 0.25 * np.log(income / 50000)
         + 0.35 * (term == 60)
         + 0.4 * (purpose == "small_business") + 0.2 * (purpose == "medical")
         - 0.25 * (home == "own")
         - 0.04 * np.minimum(emp_years, 10)
         + 0.6 * (delinq > 0) * (utilization > 0.8)            # interaction
         + 0.15 * vintage                                      # later vintages riskier
         + rng.normal(0, 0.35, n))
    default = rng.random(n) < _sigmoid(z)

    df = pd.DataFrame({
        "loan_id": [f"L{i:06d}" for i in range(n)],
        "issue_date": issue.normalize(),
        "age": age, "annual_income": income, "employment_years": emp_years,
        "home_ownership": home, "purpose": purpose,
        "loan_amount": amount, "term_months": term, "interest_rate": rate,
        "grade": np.array(GRADES)[grade_idx], "dti": dti,
        "credit_history_years": history, "open_accounts": open_acc,
        "revolving_utilization": utilization, "delinquencies_2y": delinq,
        "inquiries_6m": inquiries, "default": default.astype(int),
    })
    # missing values as they arrive from the application form / bureau
    df.loc[rng.random(n) < 0.05, "employment_years"] = np.nan
    df.loc[rng.random(n) < 0.03, "revolving_utilization"] = np.nan
    return df.sort_values("issue_date").reset_index(drop=True)


def out_of_time_split(df: pd.DataFrame, test_from: str = "2024-07-01", val_from: str = "2024-01-01"):
    """Train on loans issued before val_from, validate up to test_from, test after."""
    d = df["issue_date"]
    return df[d < val_from], df[(d >= val_from) & (d < test_from)], df[d >= test_from]

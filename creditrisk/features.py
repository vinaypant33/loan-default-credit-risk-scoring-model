"""Engineered risk features and the preprocessing pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Age is deliberately not a model input: it would surface as an adverse-action
# reason, and most of its signal is credit history length, which is kept.
NUMERIC = ["log_income", "employment_years", "emp_missing", "loan_amount", "term_60",
           "interest_rate", "grade_num", "dti", "credit_history_years", "open_accounts",
           "revolving_utilization", "util_missing", "delinquencies_2y", "inquiries_6m",
           "loan_to_income", "installment_to_income", "high_utilization", "any_delinquency"]
CATEGORICAL = ["home_ownership", "purpose"]
TARGET = "default"


def installment(amount, annual_rate, months):
    r = np.asarray(annual_rate) / 12
    return np.asarray(amount) * r / (1 - (1 + r) ** -np.asarray(months))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ratios and flags an underwriter would look at. Missingness is kept as a flag
    (a missing employment history is itself informative) before imputation."""
    out = df.copy()
    out["log_income"] = np.log(out["annual_income"])
    out["term_60"] = (out["term_months"] == 60).astype(float)
    out["grade_num"] = out["grade"].map({g: i for i, g in enumerate("ABCDEFG")}).astype(float)
    out["emp_missing"] = out["employment_years"].isna().astype(float)
    out["util_missing"] = out["revolving_utilization"].isna().astype(float)
    out["loan_to_income"] = out["loan_amount"] / out["annual_income"]
    monthly = installment(out["loan_amount"], out["interest_rate"], out["term_months"])
    out["installment_to_income"] = monthly / (out["annual_income"] / 12)
    out["high_utilization"] = (out["revolving_utilization"] > 0.8).astype(float)
    out["any_delinquency"] = (out["delinquencies_2y"] > 0).astype(float)
    return out


def preprocessor(scale: bool = True) -> ColumnTransformer:
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])


def xy(df: pd.DataFrame):
    feats = add_features(df)
    return feats[NUMERIC + CATEGORICAL], feats[TARGET].to_numpy()

"""Points-based credit score and per-applicant reason codes.

Score scaling (the usual "points to double the odds" convention):

    score = offset + factor * ln(odds of repaying)
    factor = pdo / ln(2),  offset = base_score - factor * ln(base_odds)

With the defaults a score of 600 means 10:1 odds of repaying, and every 20
points doubles the odds. Higher is safer.

Reason codes come from the logistic model: for each applicant, each input's
contribution is coefficient x (standardized value - population mean), and
the inputs pushing risk up the most are reported, as adverse-action notices
require. They are exact for the logistic model only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import CATEGORICAL, NUMERIC

REASON_TEXT = {
    "dti": "debt-to-income ratio is high",
    "revolving_utilization": "revolving credit utilization is high",
    "high_utilization": "revolving utilization above 80%",
    "delinquencies_2y": "recent delinquencies",
    "any_delinquency": "delinquency in the last two years",
    "inquiries_6m": "several recent credit inquiries",
    "credit_history_years": "short credit history",
    "term_60": "60-month term",
    "installment_to_income": "loan payment is large relative to income",
    "loan_to_income": "loan amount is large relative to income",
    "log_income": "income is low",
    "employment_years": "short employment history",
    "emp_missing": "employment history not provided",
    "grade_num": "lender grade",
    "interest_rate": "high interest rate tier",
    "loan_amount": "large loan amount",
    "open_accounts": "number of open accounts",
    "util_missing": "utilization not reported",
}


def pd_to_score(p, base_score: float = 600, base_odds: float = 10, pdo: float = 20) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    return offset + factor * np.log((1 - p) / p)


def score_bands(scores, y, edges=(0, 560, 590, 620, 650, 1000)) -> pd.DataFrame:
    d = pd.DataFrame({"score": np.asarray(scores), "y": np.asarray(y)})
    d["band"] = pd.cut(d["score"], edges, right=False)
    t = d.groupby("band", observed=True).agg(loans=("y", "size"), default_rate=("y", "mean"),
                                              mean_score=("score", "mean"))
    t["share"] = t["loans"] / t["loans"].sum()
    return t


def reason_codes(logistic_pipeline, X: pd.DataFrame, top: int = 3) -> list[list[str]]:
    """Top inputs raising each applicant's risk, from a fitted logistic pipeline."""
    prep = logistic_pipeline.named_steps["prep"]
    coef = logistic_pipeline.named_steps["clf"].coef_[0]
    Z = prep.transform(X)
    names = prep.get_feature_names_out()
    # standardized numeric columns already have mean 0 on the training data;
    # for one-hot columns, compare with the training share via the scaler-free mean
    contrib = (Z - Z.mean(axis=0)) * coef
    out = []
    for row in contrib:
        order = np.argsort(row)[::-1]
        reasons = []
        for j in order:
            if row[j] <= 0 or len(reasons) == top:
                break
            raw = names[j].split("__", 1)[1]
            base = raw if raw in NUMERIC else next((c for c in CATEGORICAL if raw.startswith(c)), raw)
            if base in REASON_TEXT:
                text = REASON_TEXT[base]
            elif base in CATEGORICAL:
                text = f"{base.replace('_', ' ')}: {raw[len(base) + 1:].replace('_', ' ')}"
            else:
                text = base.replace("_", " ")
            if text not in reasons:
                reasons.append(text)
        out.append(reasons)
    return out

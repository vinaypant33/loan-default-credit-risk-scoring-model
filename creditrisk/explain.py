"""Model explanations without SHAP.

SHAP is not installed in this environment, so global explanations use
permutation importance (drop in ROC-AUC when one input column is shuffled),
computed on held-out data. Permutation importance works the same way for every
model, but it describes the model, not causation, and correlated inputs share
credit unpredictably (shuffling one leaves its twin intact).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def permutation_importance(model, X: pd.DataFrame, y, n_repeats: int = 5, seed: int = 0) -> pd.DataFrame:
    """Mean and sd of the ROC-AUC drop per input column (raw columns, before encoding)."""
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, model.predict_proba(X)[:, 1])
    rows = []
    for col in X.columns:
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[col] = rng.permutation(Xp[col].to_numpy())
            drops.append(base - roc_auc_score(y, model.predict_proba(Xp)[:, 1]))
        rows.append({"feature": col, "auc_drop": float(np.mean(drops)), "sd": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("auc_drop", ascending=False).reset_index(drop=True)

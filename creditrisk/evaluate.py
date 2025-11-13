"""Discrimination and calibration metrics used in credit risk."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def ks_statistic(y, p) -> float:
    """Kolmogorov-Smirnov: largest gap between the score distributions of
    defaulters and non-defaulters (max TPR - FPR)."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def decile_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Applicants sorted by predicted risk into equal-size bins: predicted vs observed default rate."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), n_bins, labels=False) + 1
    t = d.groupby("bin").agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
    t["defaults"] = d.groupby("bin")["y"].sum()
    t["capture"] = t["defaults"][::-1].cumsum()[::-1] / t["defaults"].sum()  # share of defaults at or above bin
    return t


def evaluate(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    dec = decile_table(y, p)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "gini": float(2 * roc_auc_score(y, p) - 1),
        "pr_auc": float(average_precision_score(y, p)),
        "ks": ks_statistic(y, p),
        "brier": float(brier_score_loss(y, p)),
        "default_rate": float(y.mean()),
        "mean_predicted": float(p.mean()),
        "top_decile_capture": float(dec["defaults"].iloc[-1] / dec["defaults"].sum()),
        "max_decile_calibration_gap": float((dec["predicted"] - dec["observed"]).abs().max()),
    }


def approval_tradeoff(y, p, approve_rates=(0.6, 0.7, 0.8, 0.9)) -> pd.DataFrame:
    """Default rate among approved applicants if the lowest-risk share is approved."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    rows = []
    for rate in approve_rates:
        k = int(round(rate * len(p)))
        approved = order[:k]
        rows.append({"approve_rate": rate, "cutoff_pd": float(p[order[k - 1]]),
                     "bad_rate_approved": float(y[approved].mean()),
                     "defaults_avoided": float(1 - y[approved].sum() / y.sum())})
    return pd.DataFrame(rows)

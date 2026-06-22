"""Drift monitoring: population stability and predicted vs observed default by quarter.

PSI (population stability index) compares the distribution of a variable in a
recent window with a reference window, over the reference's deciles:
sum((recent% - ref%) * ln(recent% / ref%)). Common rule of thumb: < 0.1 stable,
0.1-0.25 worth a look, > 0.25 significant shift.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def psi(reference, recent, n_bins: int = 10) -> float:
    ref = np.asarray(reference, float)
    new = np.asarray(recent, float)
    ref, new = ref[~np.isnan(ref)], new[~np.isnan(new)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:  # (almost) constant variable: compare value shares instead
        values = np.union1d(np.unique(ref), np.unique(new))
        r = np.array([(ref == v).mean() for v in values])
        n = np.array([(new == v).mean() for v in values])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(ref, edges)[0] / len(ref)
        n = np.histogram(new, edges)[0] / len(new)
    r, n = np.clip(r, 1e-4, None), np.clip(n, 1e-4, None)
    return float(np.sum((n - r) * np.log(n / r)))


def feature_psi(reference: pd.DataFrame, recent: pd.DataFrame, columns) -> pd.DataFrame:
    rows = [{"feature": c, "psi": psi(reference[c], recent[c])} for c in columns]
    out = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    out["status"] = pd.cut(out["psi"], [-np.inf, 0.1, 0.25, np.inf], labels=["stable", "watch", "shifted"])
    return out


def by_quarter(df: pd.DataFrame, p) -> pd.DataFrame:
    """Loans, mean predicted PD and observed default rate per issue quarter."""
    d = pd.DataFrame({"quarter": df["issue_date"].dt.to_period("Q").astype(str).to_numpy(),
                      "predicted": np.asarray(p), "observed": df["default"].to_numpy()})
    t = d.groupby("quarter").agg(loans=("observed", "size"), predicted=("predicted", "mean"),
                                 observed=("observed", "mean"))
    t["gap"] = t["observed"] - t["predicted"]
    return t

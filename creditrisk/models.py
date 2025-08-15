"""Candidate models, all as scikit-learn pipelines on the raw application frame."""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .features import preprocessor


def logistic(C: float = 0.5) -> Pipeline:
    """Scorecard-style baseline: standardized features, L2 logistic regression."""
    return Pipeline([("prep", preprocessor(scale=True)),
                     ("clf", LogisticRegression(C=C, max_iter=2000))])


MODELS = {"logistic": logistic}

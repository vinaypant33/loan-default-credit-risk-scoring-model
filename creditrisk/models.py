"""Candidate models, all as scikit-learn pipelines on the raw application frame."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .features import preprocessor


def logistic(C: float = 0.5) -> Pipeline:
    """Scorecard-style baseline: standardized features, L2 logistic regression."""
    return Pipeline([("prep", preprocessor(scale=True)),
                     ("clf", LogisticRegression(C=C, max_iter=2000))])


def random_forest(seed: int = 0) -> Pipeline:
    return Pipeline([("prep", preprocessor(scale=False)),
                     ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                                    max_features=0.4, n_jobs=-1, random_state=seed))])


def xgboost(seed: int = 0) -> Pipeline:
    return Pipeline([("prep", preprocessor(scale=False)),
                     ("clf", XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=3,
                                           subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                                           reg_lambda=2.0, eval_metric="logloss", random_state=seed,
                                           n_jobs=4))])


MODELS = {"logistic": logistic, "random_forest": random_forest, "xgboost": xgboost}

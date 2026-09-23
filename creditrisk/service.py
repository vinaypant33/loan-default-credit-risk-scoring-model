"""Score single applications: probability of default, points score, decision, reasons.

    POST /score   one application (JSON object) or {"applications": [...]}
    GET  /health  model name and cut-off
"""
from __future__ import annotations

import pandas as pd
from flask import Flask, jsonify, request

from .features import CATEGORICAL, NUMERIC, add_features
from .scorecard import pd_to_score, reason_codes

REQUIRED = ["annual_income", "employment_years", "home_ownership", "purpose", "loan_amount",
            "term_months", "interest_rate", "grade", "dti", "credit_history_years", "open_accounts",
            "revolving_utilization", "delinquencies_2y", "inquiries_6m"]
OPTIONAL = {"employment_years", "revolving_utilization"}  # may be null, as on the real form


class Scorer:
    def __init__(self, bundle: dict, cutoff_pd: float = 0.15):
        self.model = bundle["model"]
        self.name = bundle["name"]
        self.reasons_model = bundle["reasons_model"]
        self.reasons_reference = bundle["reasons_reference"]
        self.cutoff_pd = cutoff_pd

    @staticmethod
    def validate(app: dict) -> list[str]:
        errors = [f"missing field: {f}" for f in REQUIRED if f not in app]
        errors += [f"null field: {f}" for f in REQUIRED
                   if f in app and app[f] is None and f not in OPTIONAL]
        if app.get("annual_income") is not None and float(app["annual_income"]) <= 0:
            errors.append("annual_income must be positive")
        if app.get("term_months") not in (None, 36, 60):
            errors.append("term_months must be 36 or 60")
        if app.get("grade") is not None and app["grade"] not in list("ABCDEFG"):
            errors.append("grade must be one of A-G")
        return errors

    def score(self, apps: list[dict]) -> list[dict]:
        df = pd.DataFrame(apps)[REQUIRED].astype({"employment_years": float, "revolving_utilization": float})
        X = add_features(df.assign(default=0))[NUMERIC + CATEGORICAL]
        p = self.model.predict_proba(X)[:, 1]
        scores = pd_to_score(p)
        reasons = reason_codes(self.reasons_model, X, self.reasons_reference)
        return [{"probability_of_default": round(float(pi), 4), "score": int(round(si)),
                 "decision": "approve" if pi < self.cutoff_pd else "refer",
                 "reasons": ri if pi >= self.cutoff_pd else []}
                for pi, si, ri in zip(p, scores, reasons)]


def create_app(scorer: Scorer) -> Flask:
    app = Flask(__name__)

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "model": scorer.name, "cutoff_pd": scorer.cutoff_pd})

    @app.post("/score")
    def score():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "send a JSON object"}), 400
        apps = body.get("applications", [body])
        if not isinstance(apps, list) or not apps or len(apps) > 500:
            return jsonify({"error": "send one application or a list of 1-500"}), 400
        errors = {i: e for i, a in enumerate(apps)
                  if (e := (Scorer.validate(a) if isinstance(a, dict) else ["not an object"]))}
        if errors:
            return jsonify({"error": "invalid application", "details": errors}), 422
        return jsonify({"results": scorer.score(apps)})

    return app


def example_application() -> dict:
    return {"annual_income": 48000, "employment_years": 3.5, "home_ownership": "rent",
            "purpose": "credit_card", "loan_amount": 12000, "term_months": 36, "interest_rate": 0.13,
            "grade": "C", "dti": 31.0, "credit_history_years": 6.0, "open_accounts": 7,
            "revolving_utilization": 0.86, "delinquencies_2y": 1, "inquiries_6m": 2}


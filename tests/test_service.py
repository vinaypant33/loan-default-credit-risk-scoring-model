import pandas as pd
import pytest

from creditrisk.data import generate, out_of_time_split
from creditrisk.features import xy
from creditrisk.models import logistic
from creditrisk.service import Scorer, create_app, example_application


@pytest.fixture(scope="module")
def scorer():
    tr, va, _ = out_of_time_split(generate(n=3000, seed=2))
    from creditrisk.scorecard import reference_point

    X, y = xy(pd.concat([tr, va]))
    model = logistic().fit(X, y)
    return Scorer({"name": "logistic", "model": model, "reasons_model": model,
                   "reasons_reference": reference_point(model, X)}, cutoff_pd=0.15)


@pytest.fixture(scope="module")
def client(scorer):
    app = create_app(scorer)
    app.config["TESTING"] = True
    return app.test_client()


def test_health(client):
    assert client.get("/health").get_json()["model"] == "logistic"


def test_score_one_and_many(client):
    one = client.post("/score", json=example_application()).get_json()["results"]
    assert len(one) == 1 and 0 < one[0]["probability_of_default"] < 1
    assert one[0]["decision"] == "refer" and one[0]["reasons"]
    safe = dict(example_application(), dti=8.0, revolving_utilization=0.1, delinquencies_2y=0,
                inquiries_6m=0, grade="A", interest_rate=0.07, credit_history_years=20.0)
    many = client.post("/score", json={"applications": [example_application(), safe]}).get_json()["results"]
    assert many[1]["probability_of_default"] < many[0]["probability_of_default"]
    assert many[1]["score"] > many[0]["score"]


def test_missing_optional_fields_are_allowed(client):
    app = dict(example_application(), employment_years=None)
    assert client.post("/score", json=app).status_code == 200


@pytest.mark.parametrize("change", [{"grade": "Z"}, {"term_months": 48}, {"annual_income": -5}, {"dti": None}])
def test_invalid_applications_are_rejected(client, change):
    r = client.post("/score", json=dict(example_application(), **change))
    assert r.status_code == 422


def test_bad_body(client):
    assert client.post("/score", data="nope", content_type="text/plain").status_code == 400

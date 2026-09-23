import numpy as np
import pandas as pd
import pytest

from creditrisk.data import generate, out_of_time_split
from creditrisk.evaluate import approval_tradeoff, decile_table, evaluate, ks_statistic
from creditrisk.features import CATEGORICAL, NUMERIC, add_features, installment, preprocessor, xy
from creditrisk.models import MODELS


@pytest.fixture(scope="module")
def data():
    return generate(n=4000, seed=5)


@pytest.fixture(scope="module")
def splits(data):
    return out_of_time_split(data)


def test_generate_is_deterministic_and_plausible(data):
    assert data.equals(generate(n=4000, seed=5))
    assert 0.05 < data["default"].mean() < 0.2
    assert data["issue_date"].is_monotonic_increasing
    assert data["employment_years"].isna().any() and data["revolving_utilization"].isna().any()
    # worse grades default more often
    by_grade = data.groupby("grade")["default"].mean()
    assert by_grade["G"] > by_grade["A"]


def test_out_of_time_split_is_ordered(splits):
    tr, va, te = splits
    assert tr["issue_date"].max() < va["issue_date"].min()
    assert va["issue_date"].max() < te["issue_date"].min()


def test_installment_matches_annuity_formula():
    # 10,000 at 12% over 12 months -> 888.49 a month
    assert installment(10000, 0.12, 12) == pytest.approx(888.49, abs=0.01)


def test_features_flag_missing_values(data):
    f = add_features(data)
    assert (f["emp_missing"] == data["employment_years"].isna()).all()
    X, y = xy(data)
    assert list(X.columns) == NUMERIC + CATEGORICAL and len(y) == len(data)
    Z = preprocessor().fit_transform(X)
    assert not np.isnan(Z).any()


def test_ks_and_metrics_on_perfect_and_random_scores():
    y = np.array([0, 0, 0, 1, 1])
    assert ks_statistic(y, np.array([0.1, 0.2, 0.3, 0.8, 0.9])) == 1.0
    m = evaluate(y, np.array([0.1, 0.2, 0.3, 0.8, 0.9]))
    assert m["roc_auc"] == 1.0 and m["gini"] == 1.0


def test_decile_and_approval_tables():
    rng = np.random.default_rng(0)
    p = rng.random(1000)
    y = (rng.random(1000) < p).astype(int)
    t = decile_table(y, p)
    assert len(t) == 10 and t["n"].sum() == 1000
    assert t["observed"].iloc[-1] > t["observed"].iloc[0]
    a = approval_tradeoff(y, p, approve_rates=(0.5, 0.9))
    assert a["bad_rate_approved"].iloc[0] < a["bad_rate_approved"].iloc[1] < y.mean()


@pytest.mark.parametrize("name", list(MODELS))
def test_models_rank_better_than_chance(splits, name):
    tr, _, te = splits
    model = MODELS[name]().fit(*xy(tr))
    X, y = xy(te)
    p = model.predict_proba(X)[:, 1]
    assert evaluate(y, p)["roc_auc"] > 0.62


def test_psi_detects_a_shift():
    from creditrisk.monitor import by_quarter, psi

    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, 5000)
    assert psi(ref, rng.normal(0, 1, 5000)) < 0.02
    assert psi(ref, rng.normal(0.8, 1, 5000)) > 0.25
    assert psi(np.zeros(100), np.r_[np.zeros(50), np.ones(50)]) > 0.25

    df = pd.DataFrame({"issue_date": pd.to_datetime(["2024-01-05", "2024-02-01", "2024-04-02"]),
                       "default": [0, 1, 1]})
    t = by_quarter(df, [0.2, 0.4, 0.5])
    assert t.loc["2024Q1", "observed"] == 0.5 and t.loc["2024Q2", "gap"] == pytest.approx(0.5)


def test_score_scaling():
    from creditrisk.scorecard import pd_to_score

    # 10:1 odds of repaying -> 600; doubling the odds adds 20 points
    assert pd_to_score(1 / 11) == pytest.approx(600)
    assert pd_to_score(1 / 21) == pytest.approx(620)
    assert pd_to_score(0.5) < pd_to_score(0.1)


def test_reason_codes_name_the_risk_drivers(splits):
    from creditrisk.models import logistic
    from creditrisk.scorecard import reason_codes, reference_point

    tr, _, te = splits
    Xtr, ytr = xy(tr)
    model = logistic().fit(Xtr, ytr)
    ref = reference_point(model, Xtr)
    X, _ = xy(te)
    risky = X.copy().head(1)
    risky["dti"] = 60.0
    risky["delinquencies_2y"] = 4
    reasons = reason_codes(model, pd.concat([X.head(200), risky]), ref, top=3)
    assert len(reasons) == 201 and all(len(r) <= 3 for r in reasons)
    assert "debt-to-income ratio is high" in reasons[-1]
    # a batch of one gets the same reasons as inside a larger batch
    assert reason_codes(model, risky, ref) == [reasons[-1]]

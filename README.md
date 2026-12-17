# Loan Default / Credit Risk Scoring Model

Predicts the probability that a consumer loan defaults, compares logistic
regression, random forest and XGBoost on an out-of-time test set, turns the
probability into a points score with an approval cut-off and reason codes,
monitors drift, and serves the model over a small Flask API.

**My role:** ML Engineer / Data Scientist

## What it does

1. **Generates** 20,000 synthetic loan applications (2022-2024) with bureau
   fields, loan terms, missing values and a default outcome. No public dataset
   is downloaded.
2. **Engineers** risk features: loan-to-income, installment-to-income,
   utilization and delinquency flags, missing-value flags.
3. **Trains and compares** logistic regression, random forest and XGBoost on an
   out-of-time split (train 2022-23, validate 2024 H1, test 2024 H2), picks a
   model on validation and refits it on train + validation.
4. **Evaluates** with ROC-AUC, Gini, KS, PR-AUC, Brier score, risk deciles and
   an approval-rate trade-off table.
5. **Explains** with permutation importance. SHAP is not installed here, so it
   stands in for SHAP's global view; per-applicant reason codes come from the
   logistic model's contributions.
6. **Scores**: probability -> points (600 = 10:1 odds, 20 points to double),
   approve/refer decision at a PD cut-off, top three reasons for referrals.
7. **Monitors** input drift (PSI) and predicted vs observed default by quarter.

## Run it

Python 3.9+ with numpy, pandas, scikit-learn and xgboost; Flask for the API.

```bash
python -m creditrisk generate        # out/loans.csv
python -m creditrisk train           # compare models, save the selected one to out/model.pkl
python -m creditrisk explain         # permutation importance on the test set
python -m creditrisk monitor         # PSI and predicted vs observed by quarter
python -m creditrisk score           # score the built-in example (or a JSON file)
python -m creditrisk serve           # POST /score on http://127.0.0.1:5000
python -m creditrisk report --write  # everything -> docs/results.md (about a minute)
python -m pytest -q
```

## Layout

```
creditrisk/data.py       synthetic applications and the out-of-time split
creditrisk/features.py   engineered features and preprocessing
creditrisk/models.py     logistic regression, random forest, XGBoost pipelines
creditrisk/evaluate.py   AUC, KS, Brier, deciles, approval trade-off
creditrisk/explain.py    permutation importance
creditrisk/scorecard.py  points scaling, score bands, reason codes
creditrisk/monitor.py    PSI and vintage calibration
creditrisk/service.py    application validation, scoring, Flask API
creditrisk/report.py     markdown results report
tests/                   pytest suite (20 tests)
docs/                    model card and results
```

## Results on the synthetic data

Out-of-time test set: 3,424 loans issued in 2024 H2, 12.3% defaulted
([`docs/results.md`](docs/results.md)).

| Model | Test ROC-AUC | KS | PR-AUC | Brier |
|---|---|---|---|---|
| Logistic regression | 0.711 | 0.321 | 0.278 | 0.1005 |
| Random forest | 0.687 | 0.290 | 0.261 | 0.1016 |
| XGBoost | 0.706 | 0.313 | 0.279 | 0.1007 |

- XGBoost had the best validation AUC (0.695 vs 0.693 for logistic) and was
  selected; refitted on train + validation it scores 0.710 AUC on test. The
  three models are close: the engineered features give the linear model most
  of the non-linear signal.
- Approving the 70% lowest-risk applicants gives a 7.4% default rate among
  approvals (vs 12.3% overall) and turns away 58% of the defaults.
- Top drivers by permutation importance: DTI, revolving utilization, credit
  history length, recent delinquencies, recent inquiries.
- **Drift**: predicted PD stays near 10% while observed defaults rise to 12.7%
  in 2024 Q4. Input PSI stays below 0.01, so only outcome monitoring by
  vintage shows it; the model would need recalibration before use.

## Next steps

- Recalibrate on the most recent vintages, or add a time-varying intercept
- Monotonic constraints in XGBoost (risk never falls as DTI rises)
- Reject inference and a fairness review on real data with consented attributes
- SHAP explanations where the package can be installed

# Results (synthetic loans, seed 11)

20,000 loans issued 2022-2024, default rate 10.2%. Train: 13,268 loans to 2023-12; validation: 3,308 (2024 H1); test: 3,424 (2024 H2, default rate 12.3%). Regenerate with `python -m creditrisk report --write`.

## Models (trained on 2022-2023, scored on 2024 H2)

| Model | Val AUC | Test AUC | Gini | KS | PR-AUC | Brier |
|---|---|---|---|---|---|---|
| logistic | 0.693 | 0.711 | 0.422 | 0.321 | 0.278 | 0.1005 |
| random_forest | 0.682 | 0.687 | 0.375 | 0.290 | 0.261 | 0.1016 |
| xgboost | 0.695 | 0.706 | 0.411 | 0.313 | 0.279 | 0.1007 |

Selected on validation AUC: **xgboost**, refitted on train + validation: test AUC 0.710, KS 0.325, mean predicted PD 0.097 vs observed 0.123.

## Risk deciles (selected model, test set)

| Decile | Loans | Predicted PD | Observed default rate |
|---|---|---|---|
| 1 | 343 | 0.027 | 0.044 |
| 2 | 342 | 0.037 | 0.041 |
| 3 | 342 | 0.046 | 0.073 |
| 4 | 343 | 0.055 | 0.076 |
| 5 | 342 | 0.066 | 0.082 |
| 6 | 342 | 0.079 | 0.088 |
| 7 | 343 | 0.095 | 0.114 |
| 8 | 342 | 0.119 | 0.161 |
| 9 | 342 | 0.160 | 0.202 |
| 10 | 343 | 0.283 | 0.347 |

## Score bands (600 = 10:1 odds, 20 points to double)

| Band | Loans | Share | Default rate |
|---|---|---|---|
| [0, 560) | 114 | 3.3% | 0.421 |
| [560, 590) | 684 | 20.0% | 0.235 |
| [590, 620) | 1701 | 49.7% | 0.096 |
| [620, 650) | 917 | 26.8% | 0.050 |
| [650, 1000) | 8 | 0.2% | 0.125 |

## Approval trade-off

| Approve lowest-risk | PD cut-off | Default rate of approved | Defaults avoided |
|---|---|---|---|
| 60% | 0.087 | 0.067 | 67% |
| 70% | 0.105 | 0.074 | 58% |
| 80% | 0.138 | 0.085 | 45% |
| 90% | 0.188 | 0.098 | 28% |

## Permutation importance (selected model, test set; SHAP not installed)

| Input | AUC drop | sd |
|---|---|---|
| dti | 0.0555 | 0.0120 |
| revolving_utilization | 0.0335 | 0.0046 |
| credit_history_years | 0.0179 | 0.0035 |
| delinquencies_2y | 0.0156 | 0.0030 |
| inquiries_6m | 0.0118 | 0.0031 |
| term_60 | 0.0084 | 0.0017 |
| purpose | 0.0062 | 0.0017 |
| employment_years | 0.0046 | 0.0012 |
| interest_rate | 0.0042 | 0.0020 |
| loan_to_income | 0.0035 | 0.0004 |

## Predicted vs observed default rate by issue quarter

| Quarter | Loans | Predicted | Observed | Gap |
|---|---|---|---|---|
| 2022Q1 | 1626 | 0.099 | 0.093 | -0.006 |
| 2022Q2 | 1653 | 0.098 | 0.074 | -0.024 |
| 2022Q3 | 1616 | 0.092 | 0.088 | -0.005 |
| 2022Q4 | 1613 | 0.093 | 0.086 | -0.007 |
| 2023Q1 | 1619 | 0.103 | 0.109 | +0.006 |
| 2023Q2 | 1715 | 0.098 | 0.095 | -0.003 |
| 2023Q3 | 1705 | 0.100 | 0.101 | +0.002 |
| 2023Q4 | 1721 | 0.100 | 0.120 | +0.020 |
| 2024Q1 | 1658 | 0.097 | 0.098 | +0.002 |
| 2024Q2 | 1650 | 0.099 | 0.112 | +0.013 |
| 2024Q3 | 1715 | 0.096 | 0.118 | +0.023 |
| 2024Q4 | 1709 | 0.098 | 0.127 | +0.029 |

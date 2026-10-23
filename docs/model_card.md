# Model card: loan default probability

## Use

Estimates the probability that a consumer loan defaults, at application time,
for ranking applicants, setting an approval cut-off and explaining referrals.
Trained and tested on synthetic data only; not fit for real lending decisions.

## Data

`creditrisk/data.py` generates 20,000 applications issued 2022-2024 with
bureau-style fields (utilization, delinquencies, inquiries, history length),
income, employment, loan terms, the lender's grade and rate, and a default
flag. Default comes from a latent score with thresholds (DTI above ~20%,
utilization above 60%), an interaction (recent delinquency with utilization
above 80%) and noise, so roughly 10% of loans default. Later vintages are
riskier in a way no input explains, standing in for a change in the economy
or in who applies. 5% of employment years and 3% of utilization values are
missing.

## Evaluation design

Out of time: train on 2022-2023, choose the model on 2024 H1, report on
2024 H2. The chosen model is then refitted on train + validation, since the
most recent loans matter most. No metric used for a decision is computed on the
test set.

## Inputs

18 numeric inputs (raw fields, missing-value flags, loan-to-income,
installment-to-income, a high-utilization flag, an any-delinquency flag) and
two categorical ones (home ownership, purpose). Age is excluded on purpose:
it would surface as an adverse-action reason and most of its signal is
credit-history length, which is kept. Medians fill missing values; logistic
regression also standardizes.

## Models

Logistic regression (L2), random forest (300 trees, min leaf 20) and
XGBoost (400 rounds, depth 3, learning rate 0.03). On this data all three land
within 0.025 AUC of each other ([results](results.md)); the engineered
threshold and flag features give the linear model most of what the trees can
find.

## Explanations

SHAP is not installed, so global explanations are permutation importances
(drop in test ROC-AUC when one raw input is shuffled, 5 repeats). They
describe the model, not cause and effect, and correlated inputs share credit.

Individual reasons (for referred applications) come from the logistic model:
coefficient x (applicant's encoded value - training-population mean),
top three positive contributions, worded for an adverse-action notice. An
early version measured from the mean of the scored batch, which gave a single
application no reasons at all; the training reference point fixed that.

## Known limits

- **Drift**: predicted PD stays near 10% while observed defaults climb to 12.7%
  by 2024 Q4. Input PSI stays below 0.01, so input monitoring alone would not
  catch it; outcome monitoring by vintage (`python -m creditrisk monitor`) does.
  A recalibration or refit on recent outcomes is needed before use.
- Probability calibration is checked by decile but not adjusted.
- Fairness across protected groups is not assessed: the synthetic data has no
  such attributes.
- The score scale (600 = 10:1 odds, 20 points to double) is a convention chosen
  here, not a bureau score.

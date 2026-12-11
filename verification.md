# Verification – That A Boy Goaltending
**Alex Zborowski | MGIS 355 – Project 2**

## 1. Independent Verification

I independently reproduced several calculations in Step 5D of
model.ipynb and compared them against the results displayed in
my Streamlit application.

### Historical Save Percentage

Using the 2019 and 2020 datasets:

- Total shots: 2,645
- Total saves: 1,408
- Calculation: 1,408 / 2,645 × 100
- Notebook result: 53.23%
- Application result: 53.23%
- Verification: Passed

### Model Prediction Cost

Using the 2021 testing dataset and the selected threshold of 0.65:

- False positives: 30
- False negatives: 889
- Total testing shots: 1,878
- Total cost: (3 × 30) + (1 × 889) = 979
- Cost per 100 shots: (979 / 1,878) × 100 = 52.13
- Notebook result: 52.13
- Application result: 52.13
- Verification: Passed

### Highest Training Priority

I independently verified the training priority score for the
Outside Middle shooting zone.

- Historical shots from zone: 749
- Total historical shots: 2,645
- Shot frequency: 0.283176
- Average predicted goal probability: 0.387562
- Priority score: 0.283176 × 0.387562 = 0.109748
- Notebook result: 0.109748
- Application result: 10.97 expected goals per 100 historical shots
- Verification: Passed after converting to the same units

## 2. Data Leakage Investigation

I identified Result and Assisted as potential sources of data
leakage in the original dataset.

Result directly determines the target variable, while Assisted
may depend on how a shot outcome was recorded. Both variables
were excluded from my predictive features.

I also performed a reduced-model diagnostic by removing signed
shooting angle and training a separate logistic regression model.

| Validation Metric | Distance and Angle | Distance Only |
|---|---:|---:|
| ROC AUC | 0.6062 | 0.6060 |
| Brier Score | 0.2425 | 0.2425 |

Removing signed angle had very little effect on model performance.
This suggests that distance provides most of the predictive value
in my current model.

Both selected features describe the location of the shot and do
not directly depend on its outcome.

This diagnostic does not guarantee the absence of all possible
data leakage. However, my time-based split and exclusion of
outcome-related variables reduce this risk.

## 3. Application Testing

I manually tested the Streamlit application to confirm that its
interactive features updated correctly.

| Test | Expected Result | Status |
|---|---|---|
| Threshold changed to 0.95 | Total cost of 970 | Passed |
| Threshold confusion matrix | All 1,878 shots accounted for | Passed |
| Shot distance changed to approximately 20 yards | Outside Middle, Rank 1 | Passed |
| Save and goal probabilities | Sum to 100% | Passed |
| Shooting map metric changed | Values and colors update | Passed |
| Saved model reloaded | Predictions match original model | Passed |

## 4. Verification Conclusion

The independent calculations matched the results displayed
in my application, and the tested interactive features
functioned as expected.

Although the selected model improved probability prediction
performance compared to the baseline, it did not reduce
testing cost. I have retained the original model and threshold
and recommend using the application as a supplemental
coaching tool.
# Model Card – That A Boy Goaltending
**Alex Zborowski | MGIS 355 – Project 2**

## Business Question and Decision

Which shooting locations should receive greater training attention based on shot difficulty and historical frequency?

As a goaltending coach, I want to use historical PLL shot data to make more informed decisions about how I structure my training sessions and allocate practice repetitions.

## Dataset and Target Variable

The dataset contains 4,523 shots from the 2019–2021 PLL seasons, sourced from Gunnar Fellows' SCORE lacrosse shot-location dataset.

Each observation represents an individual shot resulting in either a goal or a save.

The target variable is `saved`, where 1 represents a save and 0 represents a goal.

## Model and Predictive Features

I compared three models:

- Baseline classifier using the historical training save rate
- Logistic regression
- Decision tree with a maximum depth of 4

The selected logistic regression model uses shot distance and signed shooting angle. Other candidate features included lateral position, depth, distance zone, and side zone.

I excluded outcome-related variables to reduce the risk of data leakage and removed player and goalie identities.

## Data Split

I used a time-based split to evaluate the model on a future season.

- Training: 2019 — 1,817 shots
- Validation: 2020 — 828 shots
- Testing: 2021 — 1,878 shots

## Model Performance

| Metric | Baseline | Logistic Regression | Decision Tree |
|---|---:|---:|---:|
| Test Accuracy (0.50 threshold) | 51.65% | 55.48% | 56.23% |
| ROC AUC | 0.5000 | 0.5944 | 0.5822 |
| Brier Score | 0.2502 | 0.2436 | 0.2513 |
| Selected Threshold | 0.55 | 0.65 | 0.95 |
| Test Cost per 100 Shots | 51.65 | 52.13 | 51.65 |

## Threshold and Business Cost

I assigned a cost of 3 to false positives and 1 to false negatives because I consider overlooking a difficult shot more costly than spending additional time practicing an easier shot.

Logistic regression was selected using the validation dataset because it produced the lowest total cost of 422 at a threshold of 0.65, compared to 429 for the baseline.

However, on the testing dataset, logistic regression produced a total cost of 979 compared to 970 for the baseline. This represents a 0.93% increase in assumed prediction cost.

## Limitations and Responsible Use

The weakest shooting zone was Outside Left, with a test accuracy of 41.04% across 212 shots.

Supported input ranges:

- Distance: approximately 4.08–29.49 yards
- Angle: approximately -88.85° to 89.67°

The model does not account for shot speed, screens, shooter movement, or individual goalie ability. Signed shooting angle also contributed very little additional predictive value.

The model should not be used to evaluate or rank individual goalies or make predictions outside its supported input ranges.

## Final Recommendation

Outside Middle received the highest training priority because it accounted for 28.32% of historical shots and had an average predicted goal probability of 38.76%.

Although my model showed better probability prediction performance than the baseline, it did not reduce testing cost. Therefore, I recommend using it as a supplemental coaching tool alongside historical shot frequency, individual goalie assessments, and my own coaching experience.

I would reconsider this recommendation if newer data and additional predictive features demonstrated a consistent reduction in prediction cost on unseen data.
# Data note — 2019–2021 PLL shots

Source: Gunnar Fellows, SCORE Module Repository, Expected Goals in Lacrosse – Support Vector Machines (May 11, 2026).
https://iramler.github.io/SCORExiv/lacrosse/expected_goals-svm/index.html
Original CSV: https://iramler.github.io/SCORExiv/lacrosse/expected_goals-svm/shot_location_data.csv

The module explicitly provides its data for student educational analysis. No separate redistribution license was verified; do not publish the raw or cleaned CSV until permission/terms are confirmed. Reproduce locally with prepare_data.py.

Original: 7,745 shots, eight columns. Eligible on-target saves/goals: 4,607. Excluded 2,394 off-target, 466 blocked, 276 pipe and two missing outcomes. Further excluded 63 behind goal line and 21 front-of-goal shots beyond 30 yards. Final: 4,523 shots, 2,378 saves, 2,145 goals. The 30-yard cutoff defines scope, not a claim these shots were necessarily erroneous.

The source lesson treats coordinates as inches and estimates goal center at X=1000, Y=892. Distance is Euclidean distance divided by 36; signed angle uses atan2(lateral displacement, forward depth). Zone bins: under 7 yards, 7 to under 12, 12 to 30; left/right defined by signed angle below -30/above 30 degrees; middle otherwise. Left/right are chart-relative and orientation should be verified before assigning goalie-side labels.

Removed shooter and goalie names, team (not needed for generalized coaching), and raw result after constructing binary saved target. Assisted status excluded pending confirmation that it is independent of outcome. Year retained only for temporal splitting. Coordinate-derived candidate features are redundant descriptions of the same location, not independent measurements. No game ID, shot speed, screen, or shooter motion available.

The checkpoint proposed synthetic data; this final direction uses actual observations instead. Earlier synthetic counts are not used in the final analysis.

## Final Dataset Summary

The cleaned dataset contains 4,523 observations and eight columns.
Each observation represents an individual shot on goal resulting
in either a save or a goal.

| Season | Shot Count | Purpose |
|---|---:|---|
| 2019 | 1,817 | Training |
| 2020 | 828 | Validation |
| 2021 | 1,878 | Testing |
| Total | 4,523 | Full dataset |

## Data Dictionary

| Column | Description |
|---|---|
| Year | PLL season |
| lateral_yards | Horizontal displacement from the goal center |
| depth_yards | Forward distance from the goal line |
| distance_yards | Total distance from the goal center |
| angle_degrees | Signed shooting angle relative to the goal |
| range_zone | Inside, Mid-range, or Outside |
| side_zone | Left, Middle, or Right |
| saved | Binary target: 1 = Save, 0 = Goal |

The six location-based variables were considered candidate
predictive features. The final model uses distance_yards and
angle_degrees.

## Data Quality Verification

- No missing values remain in the cleaned dataset.
- Seven identical cleaned rows were identified and retained
  because separate shots may share the same recorded location,
  season, and outcome.
- The target variable contains only 0 and 1.
- All retained shots occurred in front of the goal line and
  within 30 yards of the goal center.
- The training, validation, and testing datasets contain
  no overlapping row indices.

The final dataset contains 2,378 saves and 2,145 goals,
producing an overall observed save percentage of 52.58%.

## Reproducibility and Redistribution

The prepare_data.py script documents the process used to obtain
and clean the original dataset.

The Streamlit application uses the saved model and aggregate
statistics rather than individual shot records. Public
redistribution permission for the original and cleaned
shot-level datasets has not been confirmed.
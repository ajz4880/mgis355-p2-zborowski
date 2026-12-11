"""Download and clean SCORE's 2019–2021 PLL shot data for educational analysis."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys

URL = "https://iramler.github.io/SCORExiv/lacrosse/expected_goals-svm/shot_location_data.csv"
# Use an explicitly supplied local file or the original source.
raw = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else URL)
# Keep only actual saves and goals. Remove names from the modeling output.
shots = raw.loc[raw.Result.isin(["CLEAN SAVE", "MESSY SAVE", "GOAL"])].copy()
shots["saved"] = shots.Result.ne("GOAL").astype(int)
# Coordinate convention follows the accompanying SCORE lesson: inches, goal at (1000,892).
shots["lateral_yards"] = (shots.X - 1000) / 36
shots["depth_yards"] = (shots.Y - 892) / 36
shots["distance_yards"] = np.hypot(shots.lateral_yards, shots.depth_yards)
shots["angle_degrees"] = np.degrees(np.arctan2(shots.lateral_yards, shots.depth_yards))
# Limit to front-of-goal practice shots, no more than 30 yards.
shots = shots.loc[(shots.depth_yards >= 0) & (shots.distance_yards <= 30)].copy()
# Zone labels are descriptive features, not independent measurements.
shots["range_zone"] = pd.cut(shots.distance_yards, [0,7,12,np.inf], right=False, labels=["Inside","Mid-range","Outside"])
shots["side_zone"] = np.select([shots.angle_degrees < -30, shots.angle_degrees > 30], ["Left","Right"], default="Middle")
cols = ["Year","lateral_yards","depth_yards","distance_yards","angle_degrees","range_zone","side_zone","saved"]
clean = shots[cols]
assert not clean.isna().any().any()
out = Path(__file__).resolve().parent / "data" / "pll_shots_clean.csv"
out.parent.mkdir(exist_ok=True)
clean.to_csv(out,index=False)
print(f"Raw: {len(raw)}; cleaned: {len(clean)}; saves: {clean.saved.sum()}; save rate: {clean.saved.mean():.4%}")
print(clean.groupby(["range_zone","side_zone"],observed=True).saved.agg(["size","sum","mean"]))

# Prints every number used in the report's results sections, in one go.
#
# run from the project folder, after:
#   cp shared/seasons.csv shared/content_features.csv data/processed/
#   python3 -m src.examples --series-split splits/series_split.csv
#   python3 -m src.m2
#
#   python3 scripts/report_numbers.py
#
# Results can differ slightly (third or fourth decimal) between scikit-learn versions,
# so the versions are printed first and should be stated in the report.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy
import pandas
import sklearn

from src.ablation import build_data, make_gb, make_ridge
from src.error_analysis import by_genre, by_seasons, largest_misses, test_predictions
from src.evaluation import compare_files, load_split, run_ablation
from src.paths import PROCESSED_DIR, ROOT

print(f"python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, "
      f"pandas {pandas.__version__}, numpy {numpy.__version__}\n")

# ---- paired bootstrap between the models (test split)
m0 = (PROCESSED_DIR / "m0_predictions.csv", "m0_prediction")
m1 = (ROOT / "shared" / "m1_predictions.csv", "m1_prediction")
m2 = (PROCESSED_DIR / "m2_predictions.csv", "m2_prediction")
m2_no_text = (PROCESSED_DIR / "m2_predictions.csv", "m2_no_text_prediction")

print("== paired bootstrap, test split ==")
for name, a, b in [("M0 -> M1", m0, m1), ("M1 -> M2", m1, m2), ("M0 -> M2", m0, m2),
                   ("M2 no text -> M2", m2_no_text, m2)]:
    r = compare_files(a[0], a[1], b[0], b[1])
    print(f"{name:18s} MAE {r['mae_a']:.4f} -> {r['mae_b']:.4f}  diff {r['diff']:+.4f}  "
          f"95% CI [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]  ({r['examples']} examples, "
          f"{r['series']} series)")

# ---- ablation (both models, both splits)
data, base_cols, groups, split = build_data()
for model_name, make_model in [("ridge", make_ridge), ("gradient boosting", make_gb)]:
    for eval_split in ["validation", "test"]:
        table = run_ablation(data, base_cols, groups, split, eval_split=eval_split,
                             make_model=make_model)
        print(f"\n== ablation: {model_name}, {eval_split} ==")
        print(table[["version", "mae", "diff_vs_base", "ci_low", "ci_high"]]
              .round(4).to_string(index=False))

# ---- error analysis (test split)
test, genre_cols = test_predictions()
print("\n== error analysis, test split ==")
print(f"M2 (all groups, gradient boosting) MAE {test['m2_error'].abs().mean():.4f}")
print("\nby genre:\n" + by_genre(test, genre_cols).to_string())
print("\nby seasons aired:\n" + by_seasons(test).to_string())

abs_err = test["m2_error"].abs().sort_values(ascending=False)
share = abs_err.head(len(abs_err) // 20).sum() / abs_err.sum()
print(f"\nworst 5% of examples = {share:.0%} of total absolute error")

# the five shows discussed by hand in the report
examples = {"tt0239195": 41, "tt0437741": 21, "tt2343157": 12, "tt7767422": 4, "tt11833388": 4}
ranked = test.assign(abs_error=test["m2_error"].abs()).sort_values("abs_error", ascending=False)
ranked = ranked.reset_index(drop=True)
print("\nhand-checked examples (rank among all test examples):")
for series_id, season in examples.items():
    row = ranked[(ranked["series_id"] == series_id) & (ranked["target_season"] == season)]
    if row.empty:
        print(f"  {series_id} season {season}: not in the test set")
        continue
    r = row.iloc[0]
    print(f"  {series_id} season {season}: actual {r['target_rating']:.2f}, M0 {r['m0']:.2f}, "
          f"M2 {r['m2']:.2f}, error {r['m2_error']:+.2f}, rank {row.index[0] + 1}")
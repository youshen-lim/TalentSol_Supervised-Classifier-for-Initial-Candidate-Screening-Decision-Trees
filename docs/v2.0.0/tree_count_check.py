"""Score the saved v2.0.0 model with only its first trees. Nothing is trained or changed.

This is a description made after the run. Do not use it to choose the number of trees,
because that would tune the model on its own test rows.

Usage: python tree_count_check.py job_applicant_dataset.csv <unzipped run folder>
Get the run folder from the v2.0.0 GitHub release. Only load joblib files you trust.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

data = pd.read_csv(sys.argv[1])
run = Path(sys.argv[2])
split = pd.read_csv(run / "data" / "split_rows.csv")
saved = pd.read_csv(run / "predictions" / "arms_test.csv")
model = joblib.load(run / "model" / "dt_talentsol_xgb_no_protected_attributes.joblib")
trees = model[-1]

train = data.iloc[split.loc[split["split"] == "train", "row_index"]]
test = data.iloc[saved["row_index"]]
x_train, x_test = model[:-1].transform(train), model[:-1].transform(test)
y_train, y_test = train["Best Match"].to_numpy(), test["Best Match"].to_numpy()


def score(x, count):
    return trees.predict_proba(x, iteration_range=(0, count))[:, 1].astype(float)


if not np.allclose(score(x_test, 300), saved["proba_reweighted"], atol=1e-6):
    sys.exit("The model does not reproduce the saved predictions. Check the files and package versions.")

rows = []
for count in (25, 50, 100, 200, 300):
    p = score(x_test, count)
    rows.append({"trees": count,
                 "train_roc_auc": roc_auc_score(y_train, score(x_train, count)),
                 "test_roc_auc": roc_auc_score(y_test, p),
                 "test_brier": brier_score_loss(y_test, p),
                 "share_below_0.3_or_above_0.7": np.mean((p < 0.3) | (p > 0.7))})
print(pd.DataFrame(rows).round(4).to_string(index=False))

# 300 trees minus 100 trees. Rows with identical inputs are resampled together.
p100, p300 = score(x_test, 100), score(x_test, 300)
gain = (p300 - y_test) ** 2 - (p100 - y_test) ** 2
groups, code = np.unique(saved["group_id"], return_inverse=True)
rng = np.random.default_rng(42)
brier, auc = [], []
for _ in range(2000):
    w = np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups))[code]
    brier.append(np.average(gain, weights=w))
    auc.append(roc_auc_score(y_test, p300, sample_weight=w) - roc_auc_score(y_test, p100, sample_weight=w))
for name, value, draws in (("Brier score", gain.mean(), brier),
                           ("ROC AUC", roc_auc_score(y_test, p300) - roc_auc_score(y_test, p100), auc)):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    print(f"{name}, 300 trees minus 100 trees: {value:+.4f} [{lo:+.4f}, {hi:+.4f}]")

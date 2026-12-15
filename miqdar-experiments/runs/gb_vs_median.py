"""Section 2.7.4: why default Gradient Boosting lost to the training median.

Same China file and split as E1 and E2: 399 training and 100 holdout projects, seed 42,
UFP as the only input. Run from the miqdar-experiments folder:
    python runs/gb_vs_median.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import skew, wilcoxon
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import RepeatedKFold, train_test_split

from data import load_china

SEED = 42
df = load_china()
size = df[["Input", "Output", "Enquiry", "File", "Interface"]].sum(axis=1).to_numpy(float)
effort = df["Effort"].to_numpy(float)
X = size.reshape(-1, 1)
tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=SEED)


def gb(idx, **kw):
    return GradientBoostingRegressor(random_state=SEED, **kw).fit(X[idx], effort[idx])


median = np.median(effort[tr])
model = gb(tr)
p_gb, p_med = model.predict(X[te]), np.full(len(te), median)
y = effort[te]
e_gb, e_med = np.abs(y - p_gb), np.abs(y - p_med)
gap = e_gb - e_med
b, loga = np.polyfit(np.log(size[tr]), np.log(effort[tr]), 1)
p_log = np.exp(loga) * size[te] ** b

top = np.argsort(-gap)[:5]
rest = np.setdiff1d(np.arange(len(te)), top)
lad = gb(tr, loss="absolute_error")
rng = np.random.default_rng(SEED)
boot = [gap[rng.integers(0, len(gap), len(gap))].mean() for _ in range(10000)]

wins = 0
for a, c in RepeatedKFold(n_splits=5, n_repeats=10, random_state=SEED).split(X):
    wins += np.median(np.abs(effort[c] - gb(a).predict(X[c]))) < np.median(np.abs(effort[c] - np.median(effort[a])))

out = {
    "holdout_mae": {"gradient_boosting": e_gb.mean(), "training_median": e_med.mean()},
    "gb_closer_on": int((e_gb < e_med).sum()),
    "five_projects": [
        {"ufp": size[te][i], "actual": y[i], "gb": p_gb[i], "median": median, "log_linear": p_log[i], "gap": gap[i]}
        for i in top
    ],
    "five_share_of_total_gap": gap[top].sum() / gap.sum(),
    "mae_without_them": {"gradient_boosting": e_gb[rest].mean(), "training_median": e_med[rest].mean()},
    "training_effort": {"skew": float(skew(effort[tr])), "mean": effort[tr].mean(), "median": median,
                        "projects_over_1300_ufp": int((size[tr] > 1300).sum())},
    "over_predicted_percent": {"gradient_boosting": float((p_gb > y).mean() * 100), "training_median": float((p_med > y).mean() * 100)},
    "absolute_error_loss": {"mae": np.abs(y - lad.predict(X[te])).mean(), "hours_at_74": lad.predict([[74.0]])[0], "hours_at_90": lad.predict([[90.0]])[0]},
    "wilcoxon_p": float(wilcoxon(e_gb, e_med).pvalue),
    "bootstrap_95": [float(v) for v in np.percentile(boot, [2.5, 97.5])],
    "repeated_splits_gb_lower_median_error": f"{wins} of 50",
}
out = json.loads(json.dumps(out, default=float))
folder = Path(__file__).parent / "out" / "GB_vs_median"
folder.mkdir(parents=True, exist_ok=True)
(folder / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))

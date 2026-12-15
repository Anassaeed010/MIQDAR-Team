"""MIQDAR: why size-only accuracy is limited on the China data, and how recent projects differ.

Usage: python3 -I data_limits.py <china.arff> <outdir>
Writes data_limits.json. Uses the same 399-project training split (seed 42) as the trials.
"""
import sys, json, hashlib
from pathlib import Path
import numpy as np
from scipy.stats import norm
from sklearn.model_selection import train_test_split

raw = Path(sys.argv[1]).read_bytes()
assert hashlib.md5(raw).hexdigest() == 'e3782d76345c9fd863efa3eafedf7f3e'
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
a = np.loadtxt(raw.split(b'@data')[1].splitlines(), delimiter=',')
u = a[:, 2:7].sum(1).astype(float); y = a[:, -1]; x, z = np.log(u), np.log(y)
train, test = train_test_split(np.arange(499), test_size=.2, random_state=42)
b, c = np.polyfit(x[train], z[train], 1)
res = z[train] - (c + b * x[train]); sd = float(res.std())

# 1. variance explained by size alone (log scale)
r2 = float(1 - res.var() / z[train].var())
# 2. theoretical PRED(25) of a perfectly calibrated size-only model with normal log residuals of this spread:
#    |pred-actual| <= 25% of actual  <=>  log(actual/pred) in [ln(1/1.25), ln(1/0.75)]
ceiling = float(norm.cdf(np.log(1 / .75) / sd) - norm.cdf(np.log(1 / 1.25) / sd))
# empirical share of training residuals inside the same window
inside = float(np.mean((res >= np.log(1 / 1.25)) & (res <= np.log(1 / .75))))
# 3. productivity spread for projects of similar size
m = (u[train] >= 60) & (u[train] <= 200)
pdr = y[train][m] / u[train][m]
# 4. recent projects and SANAD: ratio of actual hours to the current model
cases = {'Nakhla (2024, 127 UFP)': (127, 1850), 'Rawasi (2023, 90 EFP proxy)': (90, 760),
         'Masar (2025, 134 UFP)': (134, 4300), 'SANAD low (190, 144 h)': (190, 144), 'SANAD high (190, 216 h)': (190, 216)}
ratios = {k: {'model_h': float(np.exp(c) * s ** b), 'actual_h': h, 'actual_over_model': float(h / (np.exp(c) * s ** b)),
              'hours_per_point': float(h / s)} for k, (s, h) in cases.items()}

result = {
    'model': {'a': float(np.exp(c)), 'b': float(b)},
    'log_residual_sd': sd, 'variance_explained_by_size_R2_log': r2,
    'theoretical_PRED25_ceiling_size_only_pct': 100 * ceiling,
    'empirical_training_residuals_within_25pct_pct': 100 * inside,
    'actual_over_model_ratio_p10_p25_p75_p90': [float(v) for v in np.exp(np.percentile(res, [10, 25, 75, 90]))],
    'projects_60_to_200_ufp': {'n': int(m.sum()), 'hours_per_ufp_p10_p50_p90': [float(v) for v in np.percentile(pdr, [10, 50, 90])]},
    'recent_and_sanad_vs_model': ratios,
    'notes': ['Recent-project hours are provider-reported; Rawasi size is an enhancement proxy.',
              'SANAD actual effort is reconstructed from calendar time (8-12 h/day, 6 days, 3 weeks); implemented scope is team-reported.'],
}
(out / 'data_limits.json').write_text(json.dumps(result, indent=1))
print(json.dumps(result, indent=1))

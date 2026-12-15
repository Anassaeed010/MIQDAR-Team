"""MIQDAR additional accuracy trials (V12 candidate).

Same protocol as Experiments/Model_Trials/trial.py:
  China 499 projects, UFP = Input+Output+Enquiry+File+Interface, effort = last column.
  train/test = train_test_split(test_size=.2, random_state=42)
  trainCV = RepeatedKFold(5 folds x 10 repeats, random_state=42) on the 399 training rows.
  fullCV  = the same repeated CV on all 499 projects (as reported in Chapter 2, Table 2.3).
  Metrics: PRED25 (% within 25%), MAE, MdAE (hours); "small" = UFP <= 300.
  Increasing check: predictions strictly increase over 50..300 UFP.

Decision rule fixed BEFORE running (a candidate replaces the current model only if ALL hold):
  R1 trainCV PRED25 >= baseline + 3 points
  R2 trainCV MAE not worse than baseline
  R3 test PRED25 gain with paired-bootstrap 95% CI above 0
  R4 strictly increasing over 50..300 UFP
Selection uses trainCV only; the 100 test projects were inspected before, so test is confirmatory-only.

Usage: python3 -I trials_v12.py <china.arff> <outdir>
"""
import sys, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, RepeatedKFold
from sklearn.linear_model import LinearRegression, QuantileRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from scipy.stats import wilcoxon, binomtest

raw = Path(sys.argv[1]).read_bytes()
assert hashlib.md5(raw).hexdigest() == 'e3782d76345c9fd863efa3eafedf7f3e'
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
a = np.loadtxt(raw.split(b'@data')[1].splitlines(), delimiter=',')
u = a[:, 2:7].sum(1).astype(float)
x = np.log(u); z = np.log(a[:, -1]); y_all = a[:, -1]
res = a[:, 14].astype(int)
grid = np.arange(50, 301).astype(float)
recent = {'Nakhla': (127, 1850.0), 'Rawasi (proxy)': (90, 760.0), 'Masar': (134, 4300.0)}


def ols(xi, zi, w=None):
    return LinearRegression().fit(xi[:, None], zi, sample_weight=w)


# ---------- candidate methods: fit(i) -> predict(log_size_array, resource_array) in hours ----------
def m_baseline(i):
    m = ols(x[i], z[i]); return lambda xs, r=None: np.exp(m.predict(xs[:, None]))


def m_smearing(i):
    m = ols(x[i], z[i]); s = np.mean(np.exp(z[i] - m.predict(x[i][:, None])))
    return lambda xs, r=None: s * np.exp(m.predict(xs[:, None]))


def m_lad(i):
    m = QuantileRegressor(quantile=.5, alpha=0, solver='highs').fit(x[i][:, None], z[i])
    return lambda xs, r=None: np.exp(m.predict(xs[:, None]))


def m_pred25_shift(i):
    # OLS slope, intercept shifted to maximise PRED25 on the training rows only
    m = ols(x[i], z[i]); base = m.predict(x[i][:, None]); y = y_all[i]
    shifts = np.linspace(-1, 1, 401)
    score = [np.mean(abs(np.exp(base + c) - y) <= .25 * y) for c in shifts]
    c = shifts[int(np.argmax(score))]
    return lambda xs, r=None: np.exp(m.predict(xs[:, None]) + c)


def m_small_only(i):
    j = i[u[i] <= 1000]; m = ols(x[j], z[j])
    return lambda xs, r=None: np.exp(m.predict(xs[:, None]))


def m_local(i, h=0.75):
    xi, zi = x[i], z[i]
    def f(xs, r=None):
        p = []
        for v in xs:
            w = np.exp(-.5 * ((xi - v) / h) ** 2)
            p.append(ols(xi, zi, w).predict([[v]])[0])
        return np.exp(np.array(p))
    return f


def m_isotonic(i):
    m = IsotonicRegression(increasing=True, out_of_bounds='clip').fit(x[i], z[i])
    return lambda xs, r=None: np.exp(m.predict(xs))


def m_analogy(i, k=10):
    xi, pdr = x[i], y_all[i] / u[i]
    def f(xs, r=None):
        return np.array([np.exp(v) * np.median(pdr[np.argsort(abs(xi - v))[:k]]) for v in xs])
    return f


def m_gbm_mono(i):
    m = HistGradientBoostingRegressor(monotonic_cst=[1], max_iter=150, learning_rate=.05,
                                      min_samples_leaf=20, random_state=42).fit(x[i][:, None], z[i])
    return lambda xs, r=None: np.exp(m.predict(xs[:, None]))


def m_resource(i):
    # log size + team-type (Resource) dummies; needs a new pre-project input in MIQDAR
    def X(xs, r): return np.c_[xs, *[(r == k).astype(float) for k in (2, 3, 4)]]
    m = LinearRegression().fit(X(x[i], res[i]), z[i])
    return lambda xs, r=None: np.exp(m.predict(X(xs, np.ones(len(xs), int) if r is None else r)))


methods = {'baseline_loglinear': m_baseline, 'smearing': m_smearing, 'lad_median': m_lad,
           'pred25_shift': m_pred25_shift, 'train_upto_1000ufp': m_small_only, 'local_loglinear': m_local,
           'isotonic': m_isotonic, 'analogy_k10': m_analogy, 'gbm_monotonic': m_gbm_mono,
           'size_plus_resource': m_resource}


def measure(p, y):
    e = abs(p - y); return [100 * np.mean(e <= .25 * y), e.mean(), np.median(e)]


train, test = train_test_split(np.arange(499), test_size=.2, random_state=42)
folds = [(train[l], train[r]) for l, r in RepeatedKFold(n_splits=5, n_repeats=10, random_state=42).split(train)]
allidx = np.arange(499)
full_folds = [(allidx[l], allidx[r]) for l, r in RepeatedKFold(n_splits=5, n_repeats=10, random_state=42).split(allidx)]
rows, test_preds, extra = [], {}, {}
for name, fit in methods.items():
    for phase, fl in [('trainCV', folds), ('fullCV', full_folds), ('test', [(train, test)])]:
        for k, (i, j) in enumerate(fl):
            f = fit(i); p = f(x[j], res[j]); y = y_all[j]; s = u[j] <= 300
            rows.append([name, phase, k, *measure(p, y), *measure(p[s], y[s])])
            if phase == 'test':
                test_preds[name] = p
                g = f(np.log(grid))
                extra[name] = {'increasing_50_300': bool(np.all(np.diff(g) > 0)),
                               'pred_74': float(f(np.log([74.]))[0]), 'pred_190': float(f(np.log([190.]))[0]),
                               **{c: float(f(np.log([float(s_)]))[0]) for c, (s_, _) in recent.items()}}
df = pd.DataFrame(rows, columns='method phase fold PRED25 MAE MdAE smallPRED25 smallMAE smallMdAE'.split())
df.to_csv(out / 'folds_v12.csv', index=False)
summ = df.groupby(['method', 'phase']).mean(numeric_only=True).drop(columns='fold').unstack()
summ.columns = [f'{m}_{p}' for m, p in summ.columns]
summ = summ.loc[list(methods)]

# paired bootstrap on the 100 test projects vs baseline
rng = np.random.default_rng(42); yt = y_all[test]; b = test_preds['baseline_loglinear']
idx = rng.integers(0, len(test), (5000, len(test)))
boot = {}
for name, p in test_preds.items():
    hit_d = (abs(p - yt) <= .25 * yt).astype(float) - (abs(b - yt) <= .25 * yt)
    mae_d = abs(p - yt) - abs(b - yt)
    dp = 100 * hit_d[idx].mean(1); dm = mae_d[idx].mean(1)
    boot[name] = {'dPRED25_ci': [float(np.percentile(dp, 2.5)), float(np.percentile(dp, 97.5))],
                  'dMAE_ci': [float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))]}

# paired tests on the 100 test projects (vs baseline) and fold-wise win rates in trainCV
paired = {}
fb = df[(df.method == 'baseline_loglinear') & (df.phase == 'trainCV')].set_index('fold')
for name, p in test_preds.items():
    if name == 'baseline_loglinear':
        paired[name] = None; continue
    ea, eb = abs(p - yt), abs(b - yt)
    ha, hb = ea <= .25 * yt, eb <= .25 * yt
    gain, loss = int(np.sum(ha & ~hb)), int(np.sum(~ha & hb))
    fm = df[(df.method == name) & (df.phase == 'trainCV')].set_index('fold')
    paired[name] = {'wilcoxon_abs_error_p': float(wilcoxon(ea, eb).pvalue),
                    'mcnemar_exact_p': float(binomtest(gain, gain + loss, .5).pvalue) if gain + loss else 1.0,
                    'test_hits_gained': gain, 'test_hits_lost': loss,
                    'trainCV_folds_PRED25_better_pct': float(100 * np.mean(fm.PRED25 > fb.PRED25)),
                    'trainCV_folds_MAE_better_pct': float(100 * np.mean(fm.MAE < fb.MAE))}

base = summ.loc['baseline_loglinear']; decision = {}
for name in methods:
    r = summ.loc[name]
    rules = {'R1_trainCV_PRED25_+3': bool(r['PRED25_trainCV'] >= base['PRED25_trainCV'] + 3),
             'R2_trainCV_MAE_not_worse': bool(r['MAE_trainCV'] <= base['MAE_trainCV']),
             'R3_test_PRED25_CI_above_0': bool(boot[name]['dPRED25_ci'][0] > 0),
             'R4_increasing': extra[name]['increasing_50_300']}
    decision[name] = {**rules, 'adopt': all(rules.values()) and name != 'baseline_loglinear'}


# recent projects: errors, plus leave-one-out local recalibration of the baseline (illustrative, n=3)
def ape(p, act): return 100 * abs(p - act) / act
f0 = m_baseline(train)
pr = {c: float(f0(np.log([float(s)]))[0]) for c, (s, _) in recent.items()}
loo = {}
for c, (s, act) in recent.items():
    others = [(pr[o], recent[o][1]) for o in recent if o != c]
    factor = float(np.exp(np.mean([np.log(ac / p) for p, ac in others])))
    loo[c] = {'baseline_h': pr[c], 'baseline_err%': ape(pr[c], act), 'loo_factor': factor,
              'recalibrated_h': pr[c] * factor, 'recalibrated_err%': ape(pr[c] * factor, act)}
recent_err = {name: {c: ape(extra[name][c], act) for c, (s, act) in recent.items()} for name in methods}

summ.round(2).to_csv(out / 'scores_v12.csv')
json.dump({'n_train': int(len(train)), 'n_test': int(len(test)), 'extra': extra, 'bootstrap_vs_baseline': boot,
           'decision': decision, 'paired_tests_vs_baseline': paired, 'recent_errors_pct': recent_err, 'recent_loo_recalibration': loo,
           'baseline_coef': [float(np.exp(ols(x[train], z[train]).intercept_)), float(ols(x[train], z[train]).coef_[0])]},
          open(out / 'results_v12.json', 'w'), indent=1, ensure_ascii=False)
pd.set_option('display.width', 250)
print(summ[['PRED25_trainCV', 'PRED25_test', 'MAE_trainCV', 'MAE_test', 'smallPRED25_trainCV', 'smallPRED25_test', 'MdAE_test']].round(2))
print(json.dumps({k: [extra[k]['increasing_50_300'], boot[k], decision[k]['adopt']] for k in methods}, indent=0))
print(json.dumps(recent_err, indent=0)); print(json.dumps(loo, indent=0))

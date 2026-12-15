"""Build the comparison table from trials_v12.py outputs.
Usage: python3 -I comparison_table.py <outdir>   (reads scores_v12.csv and results_v12.json, writes comparison_table.csv/.md)
"""
import sys, json
from pathlib import Path
import pandas as pd

out = Path(sys.argv[1])
s = pd.read_csv(out / 'scores_v12.csv', index_col=0)
r = json.load(open(out / 'results_v12.json'))
desc = {
    'baseline_loglinear': 'Current model: OLS on log effort vs log UFP',
    'smearing': 'Current model + Duan smearing bias correction',
    'lad_median': 'Median (LAD) regression in log space',
    'pred25_shift': 'OLS slope, intercept tuned for PRED(25) on training rows',
    'train_upto_1000ufp': 'OLS trained only on projects up to 1,000 UFP',
    'local_loglinear': 'Locally weighted log-linear (Gaussian, bandwidth 0.75)',
    'isotonic': 'Isotonic (monotone step) regression on log size',
    'analogy_k10': 'Analogy: median hours/UFP of 10 nearest projects by size',
    'gbm_monotonic': 'Gradient boosting with increasing constraint on size',
    'size_plus_resource': 'Log size + China team type (new MIQDAR input needed)',
}
rows = []
for m in s.index:
    b = r['bootstrap_vs_baseline'][m]; pt = r['paired_tests_vs_baseline'][m] or {}
    rec = r['recent_errors_pct'][m]
    rows.append({
        'method': m, 'description': desc[m],
        'PRED25_trainCV': s.loc[m, 'PRED25_trainCV'], 'PRED25_fullCV': s.loc[m, 'PRED25_fullCV'], 'PRED25_test': s.loc[m, 'PRED25_test'],
        'MAE_trainCV_h': s.loc[m, 'MAE_trainCV'], 'MAE_fullCV_h': s.loc[m, 'MAE_fullCV'], 'MAE_test_h': s.loc[m, 'MAE_test'],
        'MdAE_test_h': s.loc[m, 'MdAE_test'], 'small_PRED25_test': s.loc[m, 'smallPRED25_test'],
        'test_dPRED25_95CI': '' if m == 'baseline_loglinear' else f"[{b['dPRED25_ci'][0]:+.0f}, {b['dPRED25_ci'][1]:+.0f}]",
        'test_dMAE_95CI_h': '' if m == 'baseline_loglinear' else f"[{b['dMAE_ci'][0]:+.0f}, {b['dMAE_ci'][1]:+.0f}]",
        'wilcoxon_p': pt.get('wilcoxon_abs_error_p', ''), 'mcnemar_p': pt.get('mcnemar_exact_p', ''),
        'trainCV_folds_better_PRED25_pct': pt.get('trainCV_folds_PRED25_better_pct', ''),
        'increasing_50_300': r['extra'][m]['increasing_50_300'],
        'err_Nakhla_pct': rec['Nakhla'], 'err_Rawasi_pct': rec['Rawasi (proxy)'], 'err_Masar_pct': rec['Masar'],
        'meets_decision_rule': r['decision'][m]['adopt'],
    })
t = pd.DataFrame(rows)
t.round(4).to_csv(out / 'comparison_table.csv', index=False)

def f(v, d=1):
    return f'{v:.{d}f}' if isinstance(v, float) else str(v)
cols = ['method', 'PRED25_trainCV', 'PRED25_fullCV', 'PRED25_test', 'MAE_trainCV_h', 'MAE_test_h', 'test_dPRED25_95CI',
        'wilcoxon_p', 'mcnemar_p', 'increasing_50_300', 'meets_decision_rule']
md = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
for _, row in t.iterrows():
    md.append('| ' + ' | '.join(f(row[c], 3 if c.endswith('_p') else 1) for c in cols) + ' |')
(out / 'comparison_table.md').write_text('\n'.join(md) + '\n')
print('\n'.join(md))

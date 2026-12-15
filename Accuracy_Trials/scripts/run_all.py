"""Regenerate every result in this package.
Usage: python3 -I scripts/run_all.py   (run from the package root; writes into results/)
Requires Python 3.10+, numpy, pandas, scipy, scikit-learn.
"""
import os, subprocess, sys
from pathlib import Path
root = Path(__file__).resolve().parent.parent
env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
data, res, sc = root / 'data' / 'china.arff', root / 'results', root / 'scripts'
with open(res / 'run_log.txt', 'w') as log:
    for script in ['trials_v12.py', 'data_limits.py']:
        subprocess.run([sys.executable, '-I', str(sc / script), str(data), str(res)], check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    subprocess.run([sys.executable, '-I', str(sc / 'comparison_table.py'), str(res)], check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
print('done: results/ regenerated')

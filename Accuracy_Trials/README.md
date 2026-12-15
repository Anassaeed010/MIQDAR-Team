# MIQDAR V14 - Additional accuracy trials and calibration evidence

## Scope and provenance
The team lead supplied this experiment package for review. The team reports that members performed the work; the supplied documentation describes tool-assisted preparation. This revision verifies numerical outputs, not individual authorship. Each member remains responsible for checking and explaining their contribution. The source archive hash and execution environment are recorded in `results/reproduction_audit.json`; unchanged incoming numerical results are preserved in `supplied_results/`.

## Reproduce
From this directory run `python scripts/run_all.py` and `python scripts/calibration_check.py`. Python 3.10+, NumPy, pandas, SciPy and scikit-learn are required. All ten methods (nine candidates plus baseline) were rerun; 1,010 fold/test records were generated. All rounded summary scores matched except monotone gradient boosting (minor numerical differences across environments). The adoption decision did not change. `results/comparison_table.csv` contains the updated comparison; `results/reproduction_audit.json` records differences and versions.

## Results and interpretation
The baseline China holdout PRED(25) is 20%, MAE 2,030.47 h. Median regression reaches 24%, MAE 2,036.90 h (rounded), but has lower training-CV PRED(25); paired bootstrap gain interval [-1,+9] percentage points and exact McNemar p=0.219. No candidate passes all four supplied adoption criteria: at least +3 points in training CV, no worse training-CV MAE, positive lower bootstrap bound on holdout gain, and strict increase over 50-300 UFP. These are the supplied decision criteria, not evidence of independent preregistration. The previously inspected holdout is not a fresh test. The production estimator remains unchanged.

The 399 training projects yield log-scale R2=0.46256 and log residual SD=0.92684. Under the normal-residual assumption, the centered log-linear prediction has an expected PRED(25) of about 21.7%; this is not a universal performance ceiling. Other predictors and representative organisation data may improve accuracy.

## Experimental calibration (implemented and tested)
The exact earlier team calibration proposal could not be independently recovered from the available files. The supplied package proposed a company factor with shrinkage. We retain this as an explicitly labeled experimental comparator and also implement a simple unshrunk geometric factor. Neither is asserted to be the original team proposal or deployed to the prototype.

For prior completed projects with matched reviewed size s and logged effort h, let E0(s)=25.8347006787376*s^0.7856285157693862. The geometric factor is exp(mean(log(h/E0(s)))); a shrinkage variant uses exp(sum(log(h/E0(s)))/(n+3)). No history gives factor 1. The fixed factor keeps monotonicity. Input validation rejects nonpositive or nonfinite size and hours. Tests simulate 270 organisations, 20 projects each (5,400 synthetic rows), scoring only projects 6-20 using earlier projects from that same organisation. Synthetic data demonstrate behavior, not measured practical accuracy. A mixed-project leave-one-out diagnostic is explicitly not company calibration; the three records differ in scope and provenance and include a proxy. See `results/calibration_check.json` and raw CSV.

GP2: collect consented, scope-matched, logged data from each organisation, freeze baseline, compare temporal out-of-sample predictions using PRED(25), MAE and uncertainty coverage. Verify with a fresh test; do not adopt calibration until the benefit is established. No target of 75% has been demonstrated.

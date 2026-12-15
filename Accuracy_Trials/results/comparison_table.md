| method | PRED25_trainCV | PRED25_fullCV | PRED25_test | MAE_trainCV_h | MAE_test_h | test_dPRED25_95CI | wilcoxon_p | mcnemar_p | increasing_50_300 | meets_decision_rule |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline_loglinear | 21.7 | 20.9 | 20.0 | 2454.6 | 2030.5 |  |  |  | True | False |
| smearing | 17.7 | 18.0 | 17.0 | 2721.1 | 2402.0 | [-14, +8] | 0.012 | 0.720 | True | False |
| lad_median | 21.4 | 21.4 | 24.0 | 2457.2 | 2036.9 | [-1, +9] | 0.443 | 0.219 | True | False |
| pred25_shift | 18.1 | 20.1 | 19.0 | 2588.7 | 2027.1 | [-3, +0] | 0.787 | 1.000 | True | False |
| train_upto_1000ufp | 21.8 | 20.9 | 21.0 | 2448.3 | 2028.7 | [+0, +3] | 0.547 | 1.000 | True | False |
| local_loglinear | 20.7 | 20.3 | 20.0 | 2498.1 | 2041.3 | [-4, +4] | 0.773 | 1.000 | True | False |
| isotonic | 20.5 | 19.6 | 19.0 | 2641.8 | 2052.9 | [-6, +4] | 0.114 | 1.000 | False | False |
| analogy_k10 | 18.5 | 18.3 | 17.0 | 2725.5 | 2121.4 | [-12, +6] | 0.080 | 0.648 | False | False |
| gbm_monotonic | 19.9 | 19.7 | 20.0 | 2701.4 | 2193.2 | [-5, +5] | 0.041 | 1.000 | False | False |
| size_plus_resource | 21.3 | 20.6 | 21.0 | 2473.2 | 2046.3 | [-2, +5] | 0.311 | 1.000 | True | False |

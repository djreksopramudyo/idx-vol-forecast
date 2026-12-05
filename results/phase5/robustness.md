# Phase 5 robustness

Each setting reruns the walk-forward comparison on its own folds (6-month test blocks from 2023-01-01, gap of horizon + 1 sessions, tuning on the last 20% of each training window). Cells are QLIKE against HAR (per stock) (negative is better), with the Diebold-Mariano p-value after Holm across the four models in brackets. Newey-West lags are at least the horizon. The features are the same in every setting. The main row repeats phase 3 on its own row set; its p-values are smaller than there because Holm corrects over four tests here and ten in phase 3.

| Setting | Rows | Names | HAR QLIKE | HAR + bad news (pooled) | HAR + bad news (gamma fit) | Gamma GLM | GBM (gamma) |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| Main | 152,804 | 252 | 0.443 | -3.2% (0.359) | -7.7% (0.179) | -13.4% (0.064) | -15.8% (0.036) |
| Target: Yang-Zhang | 152,804 | 252 | 0.451 | -2.7% (0.499) | -7.2% (0.308) | -13.1% (0.127) | -15.6% (0.072) |
| Target: squared returns | 152,804 | 252 | 0.919 | -7.4% (0.062) | -11.6% (0.021) | -14.2% (0.015) | -16.7% (0.009) |
| Strict filters | 50,535 | 104 | 0.437 | -8.6% (0.553) | -13.1% (0.553) | -23.1% (0.530) | -25.3% (0.530) |
| Horizon: 1 day | 153,771 | 253 | 0.633 | -2.7% (0.014) | -4.9% (0.001) | -9.8% (<0.001) | -10.1% (<0.001) |
| Horizon: 22 days | 149,368 | 252 | 0.329 | +1.1% (0.829) | -3.0% (0.829) | -9.7% (0.157) | -11.1% (0.157) |

## Folds ahead of HAR

| Setting | HAR + bad news (pooled) | HAR + bad news (gamma fit) | Gamma GLM | GBM (gamma) |
| --- | ---: | ---: | ---: | ---: |
| Main | 4 / 8 | 6 / 8 | 8 / 8 | 8 / 8 |
| Target: Yang-Zhang | 4 / 8 | 7 / 8 | 8 / 8 | 8 / 8 |
| Target: squared returns | 6 / 8 | 8 / 8 | 8 / 8 | 8 / 8 |
| Strict filters | 3 / 8 | 5 / 8 | 6 / 8 | 5 / 8 |
| Horizon: 1 day | 7 / 8 | 8 / 8 | 8 / 8 | 8 / 8 |
| Horizon: 22 days | 3 / 8 | 5 / 8 | 6 / 8 | 6 / 8 |

## Windows without a limit-locked day

QLIKE against HAR on the rows whose target window has no limit-locked day.

| Setting | HAR + bad news (pooled) | HAR + bad news (gamma fit) | Gamma GLM | GBM (gamma) |
| --- | ---: | ---: | ---: | ---: |
| Main | -1.8% | -4.1% | -7.0% | -7.8% |
| Target: Yang-Zhang | -0.8% | -3.1% | -6.0% | -6.9% |
| Target: squared returns | -6.3% | -8.4% | -9.2% | -9.9% |
| Strict filters | -1.6% | +0.6% | -4.6% | -1.7% |
| Horizon: 1 day | -2.9% | -4.7% | -9.1% | -9.1% |
| Horizon: 22 days | -1.6% | -5.1% | -8.2% | -10.4% |

## Permutation importance, main setting

Increase in total test QLIKE when one feature is shuffled across the test rows of each fold, with the fitted model held fixed. Day-of-week dummies are shuffled together. Larger means the model leans on the feature more.

| Feature | HAR + bad news (gamma fit) | Gamma GLM | GBM (gamma) |
| --- | ---: | ---: | ---: |
| log_rv_m | +57.7% | +41.4% | +65.1% |
| log_rv_w | +6.7% | +10.7% | +9.8% |
| log_tick_rel |  | +1.7% | +1.9% |
| dlog_turn |  | +4.3% | +1.8% |
| log_mkt_d |  | +1.1% | +1.7% |
| neg_w | -0.1% | +0.1% | +1.3% |
| neg_m | +0.1% | +0.1% | +1.2% |
| log_mkt_w |  | +0.1% | +1.1% |
| log_rv_d | +4.2% | +2.6% | +1.0% |
| cal_days |  | +0.6% | +0.9% |
| neg_d | +0.5% | +10.4% | +0.9% |
| ret_d |  | +7.8% | +0.8% |
| sign_d |  | +0.1% | +0.0% |
| dow |  | +0.0% | -0.1% |

![Permutation importance](permutation_importance.png)

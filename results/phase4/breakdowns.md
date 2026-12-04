# Phase 4 breakdowns

Same 152,544 test rows as phases 2 and 3. Each cell is QLIKE against HAR (per stock) within the group (negative = better). DM tests compare GBM (gamma) with HAR (per stock) and with HAR + bad news (pooled) on the daily mean loss difference within the group, Newey-West errors. "Share of the gain" is the group's part of the total QLIKE reduction of GBM (gamma) over HAR (per stock); shares can exceed 100% when another group loses.

## By market regime

Market variance at the origin (5-day mean across stocks), cut at the terciles of the fold's training-window days. Known at the forecast origin.

| Group | Rows | Days | HAR QLIKE | EWMA | HAR + bad news (pooled) | HAR + bad news (gamma fit) | Gamma GLM | GBM (log) | GBM (gamma) | DM GBM (gamma) vs HAR (p) | DM vs HAR + bad news (pooled) (p) | Share of the gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| calm | 27,287 | 172 | 0.298 | +1.3% | -1.2% | -1.4% | -4.1% | -1.1% | -5.4% | -2.37 (0.018) | -1.85 (0.064) | 4% |
| normal | 46,338 | 288 | 0.426 | -3.4% | -1.4% | -7.5% | -12.9% | -4.5% | -17.0% | -2.24 (0.025) | -2.93 (0.003) | 31% |
| turbulent | 78,919 | 468 | 0.504 | -1.4% | -4.5% | -9.1% | -15.6% | -10.6% | -17.4% | -2.32 (0.020) | -2.31 (0.021) | 65% |

## By liquidity

Each name's median daily turnover in the fold's training window, cut at the terciles across that fold's names. Known at the forecast origin.

| Group | Rows | Days | HAR QLIKE | EWMA | HAR + bad news (pooled) | HAR + bad news (gamma fit) | Gamma GLM | GBM (log) | GBM (gamma) | DM GBM (gamma) vs HAR (p) | DM vs HAR + bad news (pooled) (p) | Share of the gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| low | 49,928 | 928 | 0.528 | +1.5% | -2.5% | -7.3% | -11.2% | -9.5% | -13.7% | -2.66 (0.008) | -2.73 (0.006) | 34% |
| mid | 49,995 | 928 | 0.379 | +6.4% | -2.3% | -1.2% | -4.4% | -3.3% | -3.8% | -1.97 (0.049) | -1.26 (0.207) | 7% |
| high | 52,621 | 928 | 0.425 | -12.2% | -4.9% | -13.8% | -23.8% | -9.2% | -28.6% | -1.66 (0.097) | -2.10 (0.035) | 60% |

## By price

Close at the origin. Known at the forecast origin.

| Group | Rows | Days | HAR QLIKE | EWMA | HAR + bad news (pooled) | HAR + bad news (gamma fit) | Gamma GLM | GBM (log) | GBM (gamma) | DM GBM (gamma) vs HAR (p) | DM vs HAR + bad news (pooled) (p) | Share of the gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| under Rp500 | 62,843 | 928 | 0.481 | -2.4% | +1.1% | -3.1% | -8.2% | -5.2% | -12.7% | -2.06 (0.040) | -1.98 (0.048) | 36% |
| Rp500-2,000 | 55,400 | 928 | 0.452 | -4.4% | -10.1% | -16.2% | -23.6% | -14.1% | -25.4% | -1.72 (0.085) | -2.24 (0.025) | 59% |
| over Rp2,000 | 34,301 | 928 | 0.362 | +5.7% | +0.3% | -2.0% | -5.6% | -0.7% | -4.3% | -1.45 (0.147) | -1.74 (0.081) | 5% |

## By limit-locked days in the target window

Describes the outcome, so no forecaster can select on it: it shows where the gain is earned, not a rule to use. A window with both an up and a down lock counts as limit-down.

| Group | Rows | Days | HAR QLIKE | EWMA | HAR + bad news (pooled) | HAR + bad news (gamma fit) | Gamma GLM | GBM (log) | GBM (gamma) | DM GBM (gamma) vs HAR (p) | DM vs HAR + bad news (pooled) (p) | Share of the gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| no locked day | 148,155 | 928 | 0.361 | +3.9% | -1.8% | -4.1% | -7.0% | -3.3% | -7.8% | -4.04 (<0.001) | -2.86 (0.004) | 39% |
| limit-up day only | 872 | 481 | 4.156 | -15.7% | -9.1% | -8.7% | -18.5% | -25.2% | -22.6% | -0.72 (0.470) | -1.43 (0.153) | 8% |
| limit-down day | 3,517 | 535 | 3.003 | -25.1% | -8.4% | -25.7% | -44.5% | -23.7% | -54.4% | -1.46 (0.145) | -2.04 (0.041) | 54% |

## Windows without a limit-locked day: significance

148,155 rows. Daily-mean QLIKE against HAR (per stock), DM with Newey-West errors, Holm across these five tests.

| Model | Daily-mean QLIKE vs HAR | DM stat | DM p (Holm) |
| --- | ---: | ---: | ---: |
| HAR + bad news (pooled) | -2.2% | -1.66 | 0.194 |
| HAR + bad news (gamma fit) | -4.6% | -2.87 | 0.012 |
| Gamma GLM | -7.6% | -3.82 | <0.001 |
| GBM (log) | -4.5% | -1.61 | 0.194 |
| GBM (gamma) | -7.7% | -4.04 | <0.001 |

## Forecast level by limit window

Mean forecast over mean target. Below 1 means the model forecast too little variance.

| Group | HAR (per stock) | EWMA | HAR + bad news (pooled) | HAR + bad news (gamma fit) | Gamma GLM | GBM (log) | GBM (gamma) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| no locked day | 1.10 | 1.08 | 1.09 | 0.97 | 1.05 | 1.16 | 1.00 |
| limit-up day only | 0.35 | 0.33 | 0.35 | 0.27 | 0.36 | 0.34 | 0.29 |
| limit-down day | 0.54 | 0.50 | 0.57 | 0.46 | 0.56 | 0.67 | 0.51 |


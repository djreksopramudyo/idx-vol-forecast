# Phase 3 ML models

152,544 test rows (stock-days), 252 names, 928 test days, 8 folds. Every model is scored on the same rows; 0 rows were dropped because a model had no forecast (none).

Reference: HAR (per stock). Diebold-Mariano runs on the daily cross-sectional mean of the QLIKE difference, with Newey-West errors and 6 lags; negative statistics favour the model. Holm corrects each family of 10 tests. The second comparison is against HAR + bad news (pooled). The Model Confidence Set (10%, block bootstrap of length 10, 2,000 draws) uses the same daily QLIKE. Level is the mean forecast over the mean target.

| Model | QLIKE | vs HAR | MSE ×1e8 | vs HAR | log MSE | Level | DM stat | DM p (Holm) | DM stat vs 2nd | DM p vs 2nd (Holm) | MCS p | In MCS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| EWMA | 0.4362 | -1.7% | 357.784 | -5.6% | 0.761 | 0.99 | -0.40 | 1.000 | 0.34 | 1.000 | <0.001 | no |
| HAR (per stock) | 0.4436 | +0.0% | 379.163 | +0.0% | 0.765 | 1.01 | — | — | 0.92 | 1.000 | 0.051 | no |
| HAR (pooled) | 0.4343 | -2.1% | 333.837 | -12.0% | 0.735 | 0.99 | -0.60 | 1.000 | 3.73 | 0.002 | 0.009 | no |
| HAR + bad news (pooled) | 0.4294 | -3.2% | 337.145 | -11.1% | 0.728 | 1.00 | -0.92 | 1.000 | — | — | 0.017 | no |
| GARCH(1,1) | 0.6281 | +41.6% | 724.871 | +91.2% | 0.981 | 1.23 | 3.03 | 0.024 | 3.28 | 0.009 | 0.013 | no |
| HAR + bad news (gamma fit) | 0.4093 | -7.7% | 336.958 | -11.1% | 0.739 | 0.89 | -1.71 | 0.526 | -2.52 | 0.071 | 0.006 | no |
| Ridge | 0.4451 | +0.3% | 348.026 | -8.2% | 0.781 | 1.04 | 0.14 | 1.000 | 0.74 | 1.000 | 0.077 | no |
| Lasso | 0.4549 | +2.6% | 339.627 | -10.4% | 0.815 | 1.09 | 0.57 | 1.000 | 1.29 | 0.783 | 0.077 | no |
| Gamma GLM | 0.3839 | -13.5% | 338.865 | -10.6% | 0.750 | 0.97 | -2.31 | 0.169 | -3.20 | 0.011 | 0.115 | yes |
| GBM (log) | 0.4095 | -7.7% | 342.964 | -9.5% | 0.776 | 1.08 | -2.00 | 0.322 | -2.20 | 0.139 | 0.077 | no |
| GBM (gamma) | 0.3733 | -15.8% | 324.367 | -14.5% | 0.730 | 0.92 | -2.61 | 0.081 | -3.07 | 0.015 | 1.000 | yes |

## QLIKE against the reference, by fold

| Fold | Test period | Names | Rows | EWMA | HAR (pooled) | HAR + bad news (pooled) | GARCH(1,1) | HAR + bad news (gamma fit) | Ridge | Lasso | Gamma GLM | GBM (log) | GBM (gamma) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2023-01-02 to 2023-06-27 | 171 | 17,619 | +0.6% | -1.2% | -3.1% | +33.9% | -3.9% | -2.7% | -2.8% | -5.2% | -4.1% | -6.0% |
| 2 | 2023-07-03 to 2023-12-29 | 174 | 18,794 | -5.1% | +8.1% | +5.2% | +33.1% | -4.2% | +45.6% | +39.2% | -12.6% | -3.2% | -24.0% |
| 3 | 2024-01-02 to 2024-06-28 | 185 | 17,237 | -19.3% | -19.4% | -20.8% | +134.7% | -30.8% | -25.2% | -9.7% | -40.5% | -20.5% | -41.0% |
| 4 | 2024-07-01 to 2024-12-30 | 188 | 20,617 | -6.6% | +4.6% | +4.1% | +39.7% | -3.8% | -2.0% | +7.4% | -8.8% | -2.0% | -17.2% |
| 5 | 2025-01-02 to 2025-06-30 | 189 | 18,064 | +4.5% | -5.7% | -6.3% | +33.8% | -2.7% | -4.9% | -6.5% | -10.6% | -9.8% | -8.6% |
| 6 | 2025-07-01 to 2025-12-30 | 187 | 22,115 | +6.5% | +6.3% | +7.0% | +16.9% | +5.1% | +5.2% | +3.7% | -1.3% | +1.2% | -2.0% |
| 7 | 2026-01-02 to 2026-06-30 | 193 | 19,827 | +11.1% | +2.2% | +0.7% | +20.6% | +0.3% | +1.5% | +0.8% | -2.9% | -5.8% | -2.4% |
| 8 | 2026-07-01 to 2026-11-25 | 196 | 18,271 | +1.4% | -7.8% | -8.8% | +1.3% | -13.1% | -10.9% | -12.0% | -15.2% | -12.9% | -14.0% |

Folds where the model beats the reference: EWMA 3 of 8, HAR (pooled) 4 of 8, HAR + bad news (pooled) 4 of 8, GARCH(1,1) 0 of 8, HAR + bad news (gamma fit) 6 of 8, Ridge 5 of 8, Lasso 4 of 8, Gamma GLM 8 of 8, GBM (log) 7 of 8, GBM (gamma) 8 of 8.

## Without windows that contain a limit-locked day

148,155 rows. QLIKE against the reference: EWMA +3.9%, HAR (pooled) -1.2%, HAR + bad news (pooled) -1.8%, GARCH(1,1) +57.8%, HAR + bad news (gamma fit) -4.1%, Ridge -1.9%, Lasso -0.4%, Gamma GLM -7.0%, GBM (log) -3.3%, GBM (gamma) -7.8%.

## Diagnostic: is a difference about level or timing?

Each model's forecasts multiplied by the constant (0.50 to 1.50) that minimizes its QLIKE on the test rows. This uses test data, so it is a diagnostic, not a model. A gap that survives the best constant is about timing, not level.

| Model | Best constant | QLIKE vs HAR after it |
| --- | ---: | ---: |
| EWMA | 1.20 | -5.9% |
| HAR (per stock) | 1.15 | -2.1% |
| HAR (pooled) | 1.10 | -3.4% |
| HAR + bad news (pooled) | 1.10 | -4.5% |
| GARCH(1,1) | 1.30 | +32.4% |
| HAR + bad news (gamma fit) | 1.10 | -8.9% |
| Ridge | 1.05 | -0.0% |
| Lasso | 1.05 | +2.5% |
| Gamma GLM | 1.05 | -13.8% |
| GBM (log) | 1.00 | -7.7% |
| GBM (gamma) | 1.10 | -16.9% |

## Chosen settings by fold

Chosen on the validation block (last 20% of each training window, after a 5-session gap). Smear is the smearing factor of the log models.

| Fold | HAR + bad news (gamma fit) | Ridge | Lasso | Gamma GLM | GBM (log) | GBM (gamma) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | alpha=0.0001 | alpha=0.1; smear 1.2636 | alpha=0.0001; smear 1.2638 | alpha=0.0001 | learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=1000, max_iter=150; smear 1.3418 | learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=1000, max_iter=150 |
| 2 | alpha=0.0001 | alpha=1000.0; smear 1.2772 | alpha=0.01; smear 1.2888 | alpha=0.0001 | learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, max_iter=400; smear 1.2551 | learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, max_iter=400 |
| 3 | alpha=0.1 | alpha=100000.0; smear 1.4442 | alpha=0.03; smear 1.6469 | alpha=0.1 | learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=1000, max_iter=150; smear 1.4598 | learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=1000, max_iter=150 |
| 4 | alpha=0.1 | alpha=100000.0; smear 1.6033 | alpha=0.03; smear 1.8674 | alpha=0.1 | learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=1000, max_iter=150; smear 1.6472 | learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=1000, max_iter=150 |
| 5 | alpha=0.1 | alpha=100000.0; smear 1.5448 | alpha=0.03; smear 1.6152 | alpha=0.1 | learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, max_iter=400; smear 1.5437 | learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, max_iter=150 |
| 6 | alpha=0.0001 | alpha=1000.0; smear 1.4951 | alpha=0.03; smear 1.5028 | alpha=0.001 | learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200, max_iter=400; smear 1.4892 | learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, max_iter=150 |
| 7 | alpha=0.0001 | alpha=1000.0; smear 1.5387 | alpha=0.01; smear 1.5208 | alpha=0.001 | learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=1000, max_iter=150; smear 1.5548 | learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=1000, max_iter=150 |
| 8 | alpha=0.0001 | alpha=0.1; smear 1.634 | alpha=0.03; smear 1.6256 | alpha=0.01 | learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, max_iter=400; smear 1.723 | learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=1000, max_iter=150 |

# Phase 2 baselines

152,544 test rows (stock-days), 252 names, 928 test days, 8 folds. Every model is scored on the same rows; 260 rows were dropped because a model had no forecast (GARCH(1,1): 260, GJR-GARCH: 32).

Reference: HAR (per stock). Diebold-Mariano runs on the daily cross-sectional mean of the QLIKE difference, with Newey-West errors and 6 lags; negative statistics favour the model. Holm corrects each family of 6 tests. The second comparison is against HAR + bad news (pooled). The Model Confidence Set (10%, block bootstrap of length 10, 2,000 draws) uses the same daily QLIKE. Level is the mean forecast over the mean target.

| Model | QLIKE | vs HAR | MSE ×1e8 | vs HAR | log MSE | Level | DM stat | DM p (Holm) | DM stat vs 2nd | DM p vs 2nd (Holm) | MCS p | In MCS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Naive (last week) | 1.6201 | +265.2% | 491.707 | +29.7% | 0.836 | 1.00 | 3.64 | 0.002 | 3.65 | 0.001 | 0.012 | no |
| EWMA | 0.4362 | -1.7% | 357.784 | -5.6% | 0.761 | 0.99 | -0.40 | 1.000 | 0.34 | 0.731 | 0.728 | yes |
| HAR (per stock) | 0.4436 | +0.0% | 379.163 | +0.0% | 0.765 | 1.01 | — | — | 0.92 | 0.715 | 0.645 | yes |
| HAR (pooled) | 0.4343 | -2.1% | 333.837 | -12.0% | 0.735 | 0.99 | -0.60 | 1.000 | 3.73 | 0.001 | 0.009 | no |
| HAR + bad news (pooled) | 0.4294 | -3.2% | 337.145 | -11.1% | 0.728 | 1.00 | -0.92 | 1.000 | — | — | 1.000 | yes |
| GARCH(1,1) | 0.6281 | +41.6% | 724.871 | +91.2% | 0.981 | 1.23 | 3.03 | 0.010 | 3.28 | 0.003 | 0.022 | no |
| GJR-GARCH | 0.6493 | +46.4% | 738.061 | +94.7% | 0.966 | 1.22 | 3.25 | 0.006 | 3.52 | 0.002 | 0.019 | no |

## QLIKE against the reference, by fold

| Fold | Test period | Names | Rows | Naive (last week) | EWMA | HAR (pooled) | HAR + bad news (pooled) | GARCH(1,1) | GJR-GARCH |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2023-01-02 to 2023-06-27 | 171 | 17,619 | +62.9% | +0.6% | -1.2% | -3.1% | +33.9% | +31.9% |
| 2 | 2023-07-03 to 2023-12-29 | 174 | 18,794 | +167.3% | -5.1% | +8.1% | +5.2% | +33.1% | +38.6% |
| 3 | 2024-01-02 to 2024-06-28 | 185 | 17,237 | +124.9% | -19.3% | -19.4% | -20.8% | +134.7% | +139.0% |
| 4 | 2024-07-01 to 2024-12-30 | 188 | 20,617 | +148.5% | -6.6% | +4.6% | +4.1% | +39.7% | +49.8% |
| 5 | 2025-01-02 to 2025-06-30 | 189 | 18,064 | +91.2% | +4.5% | -5.7% | -6.3% | +33.8% | +38.3% |
| 6 | 2025-07-01 to 2025-12-30 | 187 | 22,115 | +462.9% | +6.5% | +6.3% | +7.0% | +16.9% | +29.9% |
| 7 | 2026-01-02 to 2026-06-30 | 193 | 19,827 | +763.1% | +11.1% | +2.2% | +0.7% | +20.6% | +22.3% |
| 8 | 2026-07-01 to 2026-11-25 | 196 | 18,271 | +239.7% | +1.4% | -7.8% | -8.8% | +1.3% | -0.2% |

Folds where the model beats the reference: Naive (last week) 0 of 8, EWMA 3 of 8, HAR (pooled) 4 of 8, HAR + bad news (pooled) 4 of 8, GARCH(1,1) 0 of 8, GJR-GARCH 1 of 8.

## Without windows that contain a limit-locked day

148,155 rows. QLIKE against the reference: Naive (last week) +171.2%, EWMA +3.9%, HAR (pooled) -1.2%, HAR + bad news (pooled) -1.8%, GARCH(1,1) +57.8%, GJR-GARCH +62.6%.

## Diagnostic: is a difference about level or timing?

Each model's forecasts multiplied by the constant (0.50 to 1.50) that minimizes its QLIKE on the test rows. This uses test data, so it is a diagnostic, not a model. A gap that survives the best constant is about timing, not level.

| Model | Best constant | QLIKE vs HAR after it |
| --- | ---: | ---: |
| Naive (last week) | 1.50 | +159.8% |
| EWMA | 1.20 | -5.9% |
| HAR (per stock) | 1.15 | -2.1% |
| HAR (pooled) | 1.10 | -3.4% |
| HAR + bad news (pooled) | 1.10 | -4.5% |
| GARCH(1,1) | 1.30 | +32.4% |
| GJR-GARCH | 1.35 | +35.3% |

## Fold settings

| Fold | Train end | EWMA decay | HAR stocks on pooled fallback | GARCH fits (t / normal / failed) |
| --- | --- | ---: | ---: | --- |
| 1 | 2022-12-23 | 0.94 | 2 | 337 / 5 / 0 |
| 2 | 2023-06-20 | 0.94 | 0 | 347 / 1 / 0 |
| 3 | 2023-12-20 | 0.94 | 0 | 356 / 10 / 0 |
| 4 | 2024-06-21 | 0.94 | 1 | 364 / 8 / 0 |
| 5 | 2024-12-19 | 0.94 | 2 | 368 / 8 / 2 |
| 6 | 2025-06-20 | 0.94 | 2 | 365 / 8 / 1 |
| 7 | 2025-12-19 | 0.94 | 2 | 373 / 12 / 1 |
| 8 | 2026-06-23 | 0.94 | 0 | 382 / 10 / 0 |

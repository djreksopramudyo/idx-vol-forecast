# IDX Volatility Forecasting Project Plan

Dec 3, 2026 · revised after a check of Kala's data

The project asks one question: does a machine learning model forecast next-week variance of IDX stocks better than HAR and GARCH baselines, out of sample? It runs at two speeds: a two-week fast track that already produces a complete result, and a ten-week full version that adds depth.

## Question and success

Using only information available on day t, can a model forecast the variance of an IDX stock's returns over trading days t+1 to t+5 better than the HAR baseline? With no intraday data, variance is measured with a daily range-based proxy. Call the target "5-day forward variance", not "realized volatility": in the literature that term means summed intraday squared returns.

Any of three outcomes is a finished result, as long as the test is clean:

- ML beats the baselines, and the gain survives a significance test.
- ML beats the baselines only in some regimes (for example, high-volatility weeks), and you can say which.
- ML does not beat the baselines, and you show the evidence.

The third outcome is the same kind of honest null result as Kala, and it still demonstrates the skills a research team looks for. With a noisy daily proxy, the second and third outcomes are the likeliest, so the plan is built to make either one worth showing.

## Data

**What Kala has.** Checked on Dec 3, 2026, together with a separate audit of the same data whose files are in `Kala/results/seam_check/`. `Kala/results/warehouse.db` holds 690,767 daily OHLCV bars for 615 IDX sharia stocks, from 2021-08-13 to 2026-10-26, fetched from Yahoo through yfinance. Four problems matter here:

- **Holiday rows.** 2,725 rows fall on days the exchange was closed: all 612 names on 2026-05-14, 05-15, 05-27 and 05-28, plus a few other dates. On those days yfinance returned a flat, zero-volume copy of the last quote, and the warehouse kept it. These are not sessions.
- **Errors in Yahoo's own data.** A fresh download brings these back, so only the cleaning checks remove them. In 36 names, 16,459 opens and closes do not match the split history. ENRG and VKTR show overnight drops of 20–26% in August and September 2026 that the audit found larger than the limit-down band allows.
- **Stale bars.** Leaving out the holiday rows, 11.2% of bars have high equal to low, and 82% of those also repeat the previous close. They concentrate in illiquid names: 26% of bars priced at Rp 100 or less are flat, and 9 of the 66 names that trade above Rp 5,000 are flat on more than half of those days. 62% of the flat bars have nonzero volume, so a zero-volume filter alone misses them.
- **Very large gaps.** 72 overnight moves exceed 0.35 in log terms (a 42% rise or a 30% fall). Some may be real limit moves in cheap stocks; the rest are corporate actions or bad prints. The price-limit check below separates them.

Seams from the warehouse's incremental fetching are small: since 2021-10-26, only UNTR differs from a fresh download, by 1.7% on one bar.

**Start from one dated snapshot.** The audit already built one: the `raw_bars` table in `Kala/results/seam_check/clean_2026-12-03.db` holds prices fetched with `auto_adjust=False`, plus the dividend and split history. Use it, or refetch the same way in a single run and save it with the fetch date. A snapshot removes the holiday rows and the seams, not Yahoo's own errors. Two things to know about these prices:

- Yahoo adjusts even these prices for splits, so returns across a split are already continuous. The tick-size filter and the price-limit check need the prices that actually traded, so for those checks multiply the bars before each split by the split ratio.
- They are not adjusted for dividends, so correct the overnight return on each ex-date: ln((open + dividend) / previous close). Within a day, the range estimators use only price ratios (high/low, close/open), so they need no correction.

**Rule tables.** Build two small tables from IDX announcements: tick size by price band, and auto-rejection limits by date. The limits changed more than once during the sample, so check each change against IDX's own announcement. Done in phase 1 (`src/rules.py`): the lower limit was 7% until 2023-06-05, 15% until 2023-09-04, symmetric with the upper limit until 2025-04-08, 15% until 2026-10-19, and 7% since. The press gave some of these dates and the data confirm all five.

**Cleaning.** Decide every filter with training-window data only.

- **Calendar:** a date counts as a session only if most names traded on it. Drop rows on any other date.
- **Bar checks:** Kala's rule in `kala/bars.py` (every price finite and positive), plus high ≥ max(open, close) and low ≤ min(open, close). 27 bars in the warehouse fail the second check.
- **Price-limit check:** a high, low or open outside the day's auto-rejection band around the previous close is a bad print or an unrecorded corporate action, such as a rights issue. Drop the day.
- **Limit-locked days:** flag days that close at the limit. The limit caps the observed range, so the proxy is biased down. Report results with and without them.
- **Stale names:** for each fold, keep a stock only if its share of stale bars (high = low and close = previous close) and its median turnover in the training window pass thresholds. Report results at a second, stricter threshold.
- **Tick size:** drop stock-days where one tick is more than 1% of the price, and rerun with a stricter cutoff. A one-tick range measures price discreteness, not volatility.
- **Special monitoring board:** names on this board trade by full call auction, so their highs and lows mean something different. There is no membership history in the data, but board names could trade below the regular Rp50 floor before 28 Sep 2026, so phase 1 drops every traded price under Rp50 before that date (`under_rp50`, 4.6% of rows, up to about 75 names a quarter in 2024). Board names priced above Rp50 are caught only by the stale-bar and tick filters; state that as a limit.
- **Suspensions:** define t+1 to t+5 on the exchange calendar. If a stock is suspended inside the window, drop that target instead of stretching the window.

**Universe limits.** Today's 615 names exclude delisted stocks, and OJK's sharia list (DES) is revised twice a year, so the universe also selects on current sharia status. State both in the README.

## Target and features

**Daily proxy:** Garman-Klass plus the squared overnight return.

```text
var_t = ln(O_t / C_{t-1})^2  +  0.5 * ln(H_t / L_t)^2  -  (2 ln 2 - 1) * ln(C_t / O_t)^2
```

The overnight term matters. GARCH is fit on close-to-close returns, so it forecasts a variance that includes the overnight move. A proxy without that term would make GARCH look wrong for a reason unrelated to forecasting. As cross-checks, compute Yang-Zhang over the 5-day window and squared close-to-close returns. In phase 1, plot the ratio of the proxy to squared close-to-close returns by price bucket. For liquid names it should be close to 1; a large gap means the estimator or the data is off.

**Target:** the mean daily proxy over t+1 to t+5, in levels. Floor it at the variance of a one-tick move, so logs and QLIKE are defined, and count how often the floor binds.

**Features, all known at day t:**

- HAR set: the mean proxy over the last 1, 5 and 22 days.
- Bad-news terms: lagged negative returns over 1, 5 and 22 days (the leverage effect).
- Lagged returns and their sign.
- Change in log turnover.
- Market variance: the equal-weighted mean of the proxy across the universe on day t, and its 5-day mean. Yahoo's IHSG rows do not always carry high and low, so build it from the stocks.
- Tick size relative to price, so models can learn the discreteness bias.
- Day of week, and the number of calendar days the next five sessions span. Lebaran and other long closures stretch the window and open with a gap. IDX publishes its holiday calendar in advance, so this is known at day t.

Use logs of the variance features in the pooled models, so stocks with different volatility levels are comparable.

## Models

Build the baselines before any ML, so every later model has something real to beat. Pooled models are fit on all stocks at once; per-stock models are fit stock by stock.

1. **Naive and EWMA:** next week's variance equals the latest value, and an exponentially weighted average. These set the floor.
2. **HAR, three ways:** per-stock HAR on log variance, which is the standard benchmark and the reference row; pooled HAR; and pooled HAR with the bad-news terms. The pooled versions matter. If the ML models are pooled and HAR is not, part of any ML gain is just pooling. A model that beats the pooled HAR with bad-news terms shows that the nonlinear model itself helped.
3. **GARCH(1,1) and GJR-GARCH:** per stock, Student-t errors, on close-to-close returns scaled by 100 so the optimizer behaves. Refit once per fold and roll forward with fixed parameters. The 5-day forecast is the sum of the 1- to 5-step forecasts. Phase 1 found that the range proxy averages 4% (names above Rp5,000) to 57% (Rp100–200) above squared close-to-close returns. GARCH forecasts close-to-close variance, so scale its forecast by the proxy-to-close-to-close ratio measured in the training window, by price bucket. Without that, GARCH loses for a reason unrelated to forecasting. Use the `arch` package rather than Kala's hand-written GARCH(1,1) in `kala/volatility.py`: it fits GJR with Student-t errors and also has the Model Confidence Set.
4. **Regularized linear (ridge, lasso):** all features, pooled.
5. **Gradient boosting:** scikit-learn's HistGradientBoostingRegressor, pooled. LightGBM only if you want speed.

The LSTM is dropped. With at most about 1,250 days per stock and a noisy target it is unlikely to beat a tuned gradient booster, and it would take the most weeks. Phase 5 spends that time on robustness checks instead.

**From log space to a variance forecast.** Every model must output a forecast of variance in levels, since that is what QLIKE scores. There are two ways:

- **Log fit plus correction:** fit on log variance and correct the bias when converting back. exp() of a log forecast estimates roughly the median, which is too low, and QLIKE punishes forecasts that are too low the most. Multiply by a smearing factor: the mean of exp(residual) in the training window.
- **Fit QLIKE directly:** gamma deviance is twice QLIKE, so `HistGradientBoostingRegressor(loss="gamma")` and `GammaRegressor` optimize the evaluation loss itself.

The headline comparison uses the log-plus-smearing version for HAR and the ML models alike. The gamma-loss versions are extra rows.

## Evaluation

Reuse the walk-forward discipline from Kala. The model sees only the past at every fold.

- **Splits:** expanding-window walk-forward. Train on the first two years, then test in 6-month blocks. The snapshot runs from 2021-01-04 to 2026-12-02, which gives about eight folds. Leave a gap of 5 trading days between the last training day and the first test day, because the last training target looks 5 days ahead and would otherwise use test-period prices.
- **Tuning:** choose hyperparameters with a validation split inside the training window, with the same 5-day gap.
- **Losses:** QLIKE on variance levels, written as y/h − ln(y/h) − 1 for target y and forecast h, is the main loss; MSE on variance levels is the second. With a noisy proxy, only some losses rank models the same way they would with the true variance (Patton, 2011), and these two do. MSE on log variance does not, so report it as a description only. Level MSE is dominated by the most volatile weeks, so read it alongside QLIKE.
- **Significance:** for each day, average the loss difference between a model and HAR across stocks. Run Diebold-Mariano on that daily series with Newey-West errors and at least 5 lags, then repeat the test against the pooled HAR with bad-news terms. Averaging across stocks handles stocks moving together; the lags handle the overlapping 5-day targets. Clustering by date alone handles only the first. Correct the DM tests for multiple comparisons (Holm), and say how many there were. Add the Model Confidence Set (Hansen, Lunde and Nason, 2011; `arch.bootstrap.MCS`) on the daily mean losses, with a block length of 5 or more. It shows which models cannot be told apart from the best one.
- **Breakdowns:** by regime, by liquidity bucket, by price bucket and by fold. Define regimes from market variance on day t, with cutoffs set in the training window, so the label is known when the forecast is made. A gain that exists in one fold only is not a gain.
- **Reporting:** the same table for every model, with HAR as the reference row. Include the models that lost, and the results with and without limit-locked days and thin names.

## Phases

Each phase ends with something you can show. If you move faster than planned, stop after phase 4 and you still have a complete project; phases 5 and 6 are the extension.

| Phase | What you do | Output | Full pace | Fast pace |
| --- | --- | --- | --- | --- |
| 1. Data and target | Dated snapshot, dividend and split handling, rule tables, cleaning filters, proxy checked against close-to-close | Clean panel, data-quality report, sanity plots | 1-2 weeks | 2-3 days |
| 2. Baselines | Naive, EWMA, three HAR variants, GARCH and GJR, plus the walk-forward harness with QLIKE, DM and MCS | Baseline results table | 1-2 weeks | 2-3 days |
| 3. ML models | Ridge, lasso, gradient boosting on the same folds, in log and gamma-loss versions | Models compared against HAR | 2 weeks | 2-3 days |
| 4. Evaluation depth | DM tests with Newey-West errors, MCS, regime, liquidity and price breakdowns | Written result | 1-2 weeks | 1-2 days |
| 5. Robustness | Swap the proxy (Yang-Zhang, squared returns), change the horizon (1, 5, 22 days), tighten the filters, permutation importance; foreign flow as a feature if Kala's history covers enough folds | Robustness table | 2 weeks | Skip |
| 6. Write-up | README, tests, one-command reproduction, public repo | Finished repo | 1 week | 1 day |

Full pace is about 8 to 10 weeks alongside classes. Fast pace is about 2 weeks; phase 1 grew because the data needs more cleaning than planned.

**Status, Dec 4, 2026: phase 1 done.** `python scripts/build_panel.py` builds `data/processed/panel.parquet` and `results/phase1/data_report.md` with four sanity plots; `python -m pytest` runs 36 tests. Under the default liquidity rule (stale share at most 20%, median turnover at least Rp1 billion, both measured in the training window), 169 to 198 names are eligible depending on the fold. That, not 615, is the N for the resume line.

**Status, Dec 4, 2026: phase 2 done.** `.venv/Scripts/python scripts/run_baselines.py` (about 40 seconds) writes `results/phase2/baselines.md`. Test sample: 152,544 stock-days, 252 names, 928 days, 8 folds; 46 tests pass. Results, QLIKE against per-stock HAR:

- Pooled HAR with bad-news terms has the lowest loss (−3.2%), then pooled HAR (−2.1%) and EWMA (−1.7%). None of these differences from per-stock HAR is significant (Holm-adjusted DM p = 1.0). The Model Confidence Set keeps EWMA, per-stock HAR and pooled HAR with bad-news terms.
- The bad-news terms matter: pooled HAR without them is significantly worse than with them (DM p < 0.001) and drops out of the MCS.
- GARCH and GJR lose by 42–47% (DM p ≤ 0.01). Even a hindsight constant scaling leaves them 33–36% behind, so they lose on timing, not on level.
- Naive loses by 265%. Its weekly value is often near the tick floor, and QLIKE punishes forecasts that are too low the most.

For phase 3, the bar is pooled HAR with bad-news terms; it is the second reference in every DM table. One caution: every model's QLIKE improves when its forecasts are scaled up by 1.10–1.35, because QLIKE rewards erring high. A gamma-loss model learns that tilt on its own while the log-plus-smearing models do not, so report the gamma-loss rows next to the hindsight-scaling diagnostic before crediting a gain to the model itself.

**Status, Dec 4, 2026: phase 3 done.** `.venv/Scripts/python scripts/run_ml.py` (about 3 minutes, after `run_baselines.py`) writes `results/phase3/ml.md`. The models are scored on the same 152,544 phase 2 rows. Hyperparameters are tuned on the last 20% of each training window, after a 5-session gap. The log models' smearing factor comes from that validation block, because in-sample residuals understate it for flexible models. Extra features: day-t return and its sign, change in log turnover, market variance, tick size relative to price, day of week, and calendar days spanned by the next five sessions. QLIKE against per-stock HAR:

| Model | QLIKE vs HAR | Folds ahead | DM p vs per-stock HAR (Holm) | DM p vs pooled HAR + bad news (Holm) | In MCS |
| --- | ---: | ---: | ---: | ---: | :---: |
| GBM, gamma loss | −15.8% | 8 of 8 | 0.081 | 0.015 | yes |
| Linear, gamma loss, all features | −13.5% | 8 of 8 | 0.169 | 0.011 | yes |
| HAR + bad news, gamma fit | −7.7% | 6 of 8 | 0.526 | 0.071 | no |
| GBM, log fit | −7.7% | 7 of 8 | 0.322 | 0.139 | no |
| Ridge / lasso, log fit | +0.3% / +2.6% | 5 / 4 of 8 | 1.0 | ≥ 0.78 | no |

What the decomposition says:

- **Most of the gain is the loss function and the features, not the trees.** Pooling with bad-news terms gives −3.2%. Fitting the same model with gamma loss (QLIKE) adds 4.5 points, the extra features add 5.8, and trees add 2.3. The MCS cannot separate the gamma GBM from the linear gamma model.
- **It is not just QLIKE's taste for erring high.** After the best hindsight constant, the gamma models stay 13.8% and 16.9% ahead of HAR.
- **Against per-stock HAR the gain is consistent but not significant at 5%** (8 of 8 folds, Holm p = 0.081). Against the stronger pooled HAR with bad-news terms it is significant (Holm p = 0.015).
- **About half the gain sits in windows with a limit-locked day.** Without those windows (about 3% of rows), the gamma GBM's gain drops to −7.8%. Phase 4 should break the result down by this, by regime and by liquidity before any of it goes on a resume.

**Status, Dec 4, 2026: phase 4 done.** `.venv/Scripts/python scripts/run_breakdowns.py` writes `results/phase4/breakdowns.md` and a chart, and `results/phase4/result.md` is the written result with a filled-in resume line. Findings:

- 54% of the gain comes from the 2.3% of windows with a limit-down day, where every model forecasts only 46–67% of the realized proxy.
- On the 97% of windows without a limit lock, the gamma models are 7.6–7.7% ahead of per-stock HAR with Holm p < 0.001. There the trees add nothing over the linear gamma model.
- The gain holds in every regime and is largest in normal and turbulent markets. By liquidity it sits in the top and bottom thirds; by price, in names at Rp500–2,000.

**Status, Dec 5, 2026: phase 5 done.** `.venv/Scripts/python scripts/run_robustness.py` (about 15 minutes) writes `results/phase5/robustness.md`. Each setting gets its own folds, with a gap of horizon + 1 sessions. Gradient boosting fit on QLIKE against per-stock HAR:

- Target measured by Yang-Zhang: −15.6%; by squared close-to-close returns: −16.7%. Both ahead in 8 of 8 folds.
- Horizon of 1 day: −10.1%, Holm p < 0.001, 8 of 8 folds. Horizon of 22 days: −11.1%, 6 of 8 folds, not significant.
- Strict filters (stale share ≤ 10%, turnover ≥ Rp5 billion, tick ≤ 0.5%; 104 names): −25.3% on all rows but only −1.7% without limit-locked windows, and nothing significant.
- Permutation importance: the monthly HAR term dominates; tick size, turnover change and market variance each add 1–2%. The linear gamma model also leans on the day-t return and its negative part, which are correlated, so their separate shares are overstated.

Foreign flow was not added: the snapshot has no flow data. Phase 6 (README, tests on GitHub Actions, one-command reproduction) is also done.

## Repo structure and traps

Keep the layout simple and the tests real, as in optkit.

```text
idx-vol-forecast/
  README.md          question, data, method, results, limits
  PLAN.md            this plan
  data/              dated snapshot, rule tables, processed panel (not committed if large)
  src/
    data.py          snapshot fetch, calendar, dividend and split handling, bar checks, filters
    target.py        variance proxies
    features.py      features known at day t
    models/          baselines.py, har.py, garch.py, ml.py
    evaluate.py      walk-forward folds, QLIKE, DM with Newey-West, MCS
  tests/             see below
  notebooks/         exploration only, never the source of results
  results/           one table per run, with the config used
```

Tests:

- **Truncation:** features for day t computed on the full data equal features computed on data cut off at day t.
- **Target alignment:** changing prices on days t+1 to t+5 changes the target at t; changing any other day does not.
- **Fold gap:** no training target window overlaps a test day.
- **Estimator:** the proxy matches hand-worked bars, and on finely simulated random-walk prices its mean matches the true variance within tolerance.
- **Ex-dates:** the overnight return across a dividend or a split equals the hand-computed value.
- **Loss:** QLIKE equals half the gamma deviance on random inputs.

Traps to avoid:

- **Look-ahead:** any feature that uses information from after day t. The truncation test catches it.
- **Look-ahead in the filters:** dropping a stock because it became illiquid later uses the future. Decide every filter with training-window data.
- **Overlapping targets:** fold boundaries need the 5-day gap, and the DM test needs Newey-West errors, not only date clustering.
- **Stitched or phantom data:** never mix prices from fetches made on different dates, and never keep rows for days the exchange was closed. Use one dated snapshot, and handle dividends and splits explicitly.
- **Log-to-level bias:** a log forecast converted back with exp() alone is too low, and QLIKE punishes that the most.
- **Survivorship and sharia-list changes:** state both as limits in the README.
- **Thin trading:** stale bars, limit-locked days and one-tick ranges distort the proxy. Report results with and without them.
- **Tuning on the test fold:** choose hyperparameters inside the training window only.

## Resume and interview use

Add the project to the resume only after phase 4 is done, and write only numbers you measured. A template to fill in with your own results:

> Forecast 5-day forward variance (range-based proxy) for \[N\] IDX stocks, comparing HAR, GARCH and \[models\] under expanding-window walk-forward validation; \[the model\] \[beat / did not beat\] HAR by \[X\]% QLIKE (Diebold-Mariano p = \[value\], Newey-West errors on the cross-sectional mean loss), with the gain concentrated in \[regime\].

In an interview, be ready to explain:

- Why a range-based estimator replaces intraday data, what it gets wrong (the overnight gap, price discreteness, price limits) and how you handled each.
- Why the 5-day target needs a gap between train and test, and Newey-West errors in the significance test.
- Why QLIKE rather than MSE on log variance when the proxy is noisy.
- How you separated a gain from pooling from a gain from the nonlinear model.
- Why HAR is hard to beat, and what your result says about that.
- What you would do with more data, such as intraday prices.

Do not describe it as a trading strategy or claim profit. It is a forecasting study. If ML loses to HAR, say so; that answer shows you know how to test an idea properly.

## What changed from the first draft

- **Data:** Kala's warehouse has holiday rows, stale bars, very large gaps and errors from Yahoo itself. The plan now starts from one dated snapshot, handles dividends and splits explicitly, and uses calendar, bar and price-limit checks to remove bad prints.
- **Proxy:** adds the overnight return, so it measures the same variance GARCH forecasts.
- **Target:** in levels with a one-tick floor; log models get a bias correction, or are fit with gamma loss.
- **Losses:** MSE on variance levels replaces MSE on log volatility as the second loss.
- **Significance:** Newey-West errors on the daily cross-sectional mean, plus the Model Confidence Set.
- **Baselines:** adds pooled HAR and pooled HAR with bad-news terms.
- **Cleaning:** adds tick-size, price-limit, stale-bar and suspension rules, all decided in the training window.
- **Extension:** robustness checks replace the LSTM.
- **Tests:** exact truncation and alignment tests replace the score-based leakage check.

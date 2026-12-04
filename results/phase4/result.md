# Result: forecasting next-week variance of IDX stocks

Dec 4, 2026. Figures come from `results/phase2/baselines.md`, `results/phase3/ml.md` and
`results/phase4/breakdowns.md`; each script that writes them is named in `PLAN.md`.

## Question

Using only information available at the close of day t, can a model forecast the
variance of an IDX stock's returns over sessions t+1 to t+5 better than the HAR
baseline? Variance is measured with a daily range-based proxy: Garman-Klass plus the
squared overnight return, from Yahoo daily bars.

## Setup

- **Data:** 612 IDX sharia names, 2021-01-04 to 2026-12-02, one dated snapshot. Bad
  prints, prices impossible under the regular Rp50 floor, and suspensions are removed.
  The price-limit rules used by the checks were confirmed against the data.
- **Universe:** names whose training-window stale share is at most 20% and median
  turnover at least Rp1 billion, with a tick no more than 1% of the price at the origin.
  That leaves 169–198 names per fold and 252 names overall.
- **Test:** 8 expanding-window folds with 6-month test blocks from January 2023 to
  November 2026, and a 5-session gap before each test block. 152,544 stock-days and
  928 test days. Every model is scored on the same rows.
- **Loss:** QLIKE on variance levels; MSE on variance levels as the second loss.
- **Tests:** Diebold-Mariano on the daily cross-sectional mean loss difference with
  Newey-West errors (6 lags), Holm-corrected across each family of tests, plus the
  Model Confidence Set.

## Answer

**Yes, but less cleanly than the headline suggests, and mostly not because of the trees.**

1. **Best model.** Gradient boosting fit with gamma loss, which is the same as fitting
   QLIKE, has a QLIKE 15.8% below per-stock HAR and is ahead in all 8 folds. Its MSE is
   14.5% lower. Against per-stock HAR the difference is not significant at 5% after Holm
   (p = 0.081). Against the stronger pooled HAR with bad-news terms it is (p = 0.015).
   The Model Confidence Set keeps only this model and the linear gamma model.

2. **Where the gain comes from.** Stepping from per-stock HAR to the best model:
   pooling with bad-news terms gives −3.2%; fitting the same regression on QLIKE adds
   4.5 points; the extra features add 5.8; trees add 2.3. In windows without a
   limit-locked day, the trees add nothing: the linear gamma model and the gradient
   boosting are both 7.6–7.7% ahead of HAR.

3. **Concentration.** About half the gain (54%) is earned in the 2.3% of windows that
   contain a limit-down day. Every model badly under-forecasts those weeks: mean
   forecasts are 46–67% of the realized proxy. The gamma models lose less there. This
   split describes outcomes and cannot be used to select forecasts.

4. **The clean part of the result.** In the 97% of windows without a limit-locked day,
   the gain is smaller but much more reliable. Gradient boosting with gamma loss is 7.7%
   ahead of per-stock HAR (DM −4.04, Holm p < 0.001); the linear gamma model is 7.6%
   ahead (p < 0.001); and HAR with bad-news terms fit on QLIKE is 4.6% ahead (p = 0.012).

5. **By regime** (known at the origin). The gain holds in calm (−5.4%), normal (−17.0%)
   and turbulent (−17.4%) markets, each significant at 5% before correction, and 65% of
   it comes from turbulent weeks. By liquidity, it sits in the most liquid third (−28.6%)
   and the least liquid third (−13.7%); the middle third gains only 3.8%. By price, names
   at Rp500–2,000 carry 59% of the gain (−25.0%).

6. **The losers.** GARCH(1,1) and GJR-GARCH on close-to-close returns are 42–46% worse
   than HAR, and still 32–35% worse after a hindsight scaling, so they lose on timing,
   not on level. Log-fit ridge and lasso do not beat HAR. A naive last-week forecast is
   265% worse.

## What this says

HAR is hard to beat when the model is fit the usual way, on log variance. Most of the
improvement here comes from fitting the loss the forecast is judged by, and from a few
features known at t: turnover change, market variance, tick size and calendar gaps.
Nonlinearity adds little except in the rare weeks that hit a price limit. A defensible
one-line claim is the 7–8% QLIKE gain on windows without a limit lock, which is
significant after correction, with the larger all-rows figure reported next to its
weaker p-value.

## Limits

- **Proxy:** daily ranges, not intraday data. The proxy runs 7–56% above squared
  close-to-close returns depending on price, so the results are about forecasting
  this proxy.
- **Price limits:** they cap the observed range on limit days, and those days carry
  half the gain.
- **Universe:** today's sharia list, without delisted names. Special monitoring board
  names priced above Rp50 are caught only by the stale-bar and tick filters.
- **Source:** one vendor, Yahoo, with known errors that the checks catch only in part.
- **Scope:** a forecasting study, not a trading strategy.

## Resume line, filled in

> Forecast 5-day forward variance (range-based proxy) for 252 IDX stocks under
> expanding-window walk-forward validation (8 folds, 2023–2026), comparing HAR, GARCH and
> pooled ML models. Gradient boosting fit on QLIKE beat HAR by 15.8% QLIKE, ahead in all
> 8 folds (Diebold-Mariano p = 0.08 after Holm; 7.7%, p < 0.001, on weeks without a
> price-limit lock). Most of the gain came from the loss function and features, not from
> nonlinearity.

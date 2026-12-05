# Result: forecasting next-week variance of IDX stocks

Dec 4, 2026. Figures come from `results/phase2/baselines.md`, `results/phase3/ml.md` and
`results/phase4/breakdowns.md`; each script that writes them is named in `PLAN.md`.

## Question

Using only information available at the close of day t, can a model forecast the
variance of an IDX stock's returns over sessions t+1 to t+5 better than the HAR
baseline? Variance is measured with a daily range-based proxy: Garman-Klass plus the
squared overnight return, from Yahoo daily bars.

## Setup

The data is 612 IDX sharia names from 2021-01-04 to 2026-12-02, taken from one dated
snapshot. Bad prints, prices impossible under the regular Rp50 floor, and suspensions
are removed, using price-limit rules that were confirmed against the data.

A name enters a fold if its stale share in the training window is at most 20%, its median
turnover is at least Rp1 billion, and its tick is no more than 1% of the price at the
origin. That leaves 169 to 198 names per fold and 252 names overall.

There are 8 expanding-window folds with 6-month test blocks from January 2023 to
November 2026 and a 5-session gap before each test block: 152,544 stock-days over 928
test days, with every model scored on the same rows. The main loss is QLIKE on variance
levels, and MSE on variance levels is the second. Models are compared with
Diebold-Mariano tests on the daily cross-sectional mean loss difference, with Newey-West
errors (6 lags) and a Holm correction within each family of tests, and with the Model
Confidence Set.

## Answer

Yes. The best model beats HAR by 15.8% on QLIKE, but that gain is significant after
correction only against the stronger pooled baseline, and the trees contribute 2.3 of
the 15.8 points.

1. Gradient boosting fit with gamma loss, which is the same as fitting QLIKE, has a
   QLIKE 15.8% below per-stock HAR and is ahead in all 8 folds. Its MSE is 14.5% lower.
   Against per-stock HAR the difference is not significant at 5% after Holm
   (p = 0.081). Against pooled HAR with bad-news terms it is (p = 0.015). The Model
   Confidence Set keeps only this model and the linear gamma model.

2. Going from per-stock HAR to the best model, pooling with bad-news terms gives 3.2
   points, fitting the same regression on QLIKE adds 4.5, the extra features add 5.8 and
   the trees add 2.3. In windows without a limit-locked day the trees add nothing: the
   linear gamma model and gradient boosting are 7.6% and 7.7% ahead of HAR.

3. About half the gain (54%) is earned in the 2.3% of windows that contain a limit-down
   day. Every model badly under-forecasts those weeks, with mean forecasts at 46% to 67%
   of the realized proxy, and the gamma models lose less there. This split describes
   outcomes, so it cannot be used to select forecasts.

4. In the 97% of windows without a limit-locked day, the gain is smaller and much more
   reliable. Gradient boosting with gamma loss is 7.7% ahead of per-stock HAR (DM −4.04,
   Holm p < 0.001), the linear gamma model 7.6% ahead (p < 0.001), and HAR with bad-news
   terms fit on QLIKE 4.6% ahead (p = 0.012).

5. Split by market regime, which is known at the origin, the gain holds in calm (−5.4%),
   normal (−17.0%) and turbulent (−17.4%) markets, each significant at 5% before
   correction, and 65% of it comes from turbulent weeks. By liquidity, it sits in the
   most liquid third (−28.6%) and the least liquid third (−13.7%); the middle third gains
   only 3.8%. By price, names at Rp500 to 2,000 carry 59% of the gain (−25.4%).

6. GARCH(1,1) and GJR-GARCH on close-to-close returns are 42% to 47% worse than HAR. After
   a hindsight scaling that fixes their level they are still 33% to 36% worse, so their
   problem is timing. Log-fit ridge and lasso do not beat HAR, and a naive last-week
   forecast is 265% worse.

## Robustness (phase 5)

Rerun on each setting's own folds, gradient boosting fit on QLIKE stays ahead of per-stock
HAR when the target is measured by Yang-Zhang (−15.6%) or by squared close-to-close returns
(−16.7%), and at horizons of 1 day (−10.1%, Holm p < 0.001, all 8 folds) and 22 days
(−11.1%, 6 of 8 folds, not significant). On windows without a limit lock the gain is 6.9% to
10.4% in all five of these settings. A strict universe of 104 liquid names gives a large
all-rows gain (−25.3%) that comes from limit-locked weeks; on the other weeks it shrinks to
1.7%, and none of its tests is significant. The extra features each add about 1% to 2% of
QLIKE under permutation; the monthly HAR term carries most of the forecast. Figures are in
`results/phase5/robustness.md`.

## What this says

HAR is hard to beat when the model is fit the usual way, on log variance. Most of the
improvement here comes from fitting the loss the forecast is judged by, and from a few
features known at t: turnover change, market variance, tick size and calendar gaps.
Nonlinearity adds little except in the rare weeks that hit a price limit. The claim I
would defend is the 7% to 8% QLIKE gain on windows without a limit lock, which is
significant after correction, reported next to the larger all-rows figure and its
weaker p-value.

## Limits

The proxy uses daily ranges because there is no intraday data. It runs 4% to 57% above
squared close-to-close returns depending on price, so the results are about forecasting
this proxy. Price limits cap the observed range on limit days, and those days carry half
the gain.

The universe is today's sharia list, without delisted names. Special monitoring board
names priced above Rp50 are caught only by the stale-bar and tick filters. Yahoo is the
only vendor, and the checks catch its known errors only in part. The study tests
forecasts and no trading rule.

## Resume line, filled in

> Forecast 5-day forward variance (range-based proxy) for 252 IDX stocks under
> expanding-window walk-forward validation (8 folds, 2023 to 2026), comparing HAR, GARCH
> and pooled ML models. Gradient boosting fit on QLIKE beat HAR by 15.8% QLIKE, ahead in
> all 8 folds (Diebold-Mariano p = 0.08 after Holm; 7.7%, p < 0.001, on weeks without a
> price-limit lock). Most of the gain came from the loss function and features; trees
> added 2.3 points.

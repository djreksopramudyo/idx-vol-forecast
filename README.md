# Forecasting next-week variance of IDX stocks

[![tests](https://github.com/djreksopramudyo/idx-vol-forecast/actions/workflows/tests.yml/badge.svg)](https://github.com/djreksopramudyo/idx-vol-forecast/actions/workflows/tests.yml)

Can a model forecast the variance of an Indonesian (IDX) stock over the next five
sessions better than the HAR baseline, using only what is known at today's close?

Yes. Gradient boosting fit on QLIKE beats per-stock HAR by 15.8% on QLIKE and is ahead in
all 8 folds. Most of that comes from fitting the loss the forecast is judged by and from a
few extra features; the trees themselves add 2.3 points. The all-weeks gain has a Holm
p-value of only 0.081, because half of it is earned in the 2.3% of weeks that contain a
limit-down day. On weeks without a price-limit lock the model is 7.7% ahead of HAR
(Diebold-Mariano p < 0.001 after Holm).

The full write-up is [results/phase4/result.md](results/phase4/result.md). The design and
its reasoning are in [PLAN.md](PLAN.md).

## Main results

8 expanding-window folds, 6-month test blocks from January 2023 to November 2026, a
5-session gap before each test block. 252 names, 152,544 stock-days, every model scored on
the same rows. QLIKE and MSE are relative to per-stock HAR (negative is better). DM p-values
are Holm-corrected across the 10 models.

| Model | QLIKE vs HAR | MSE vs HAR | Folds ahead | DM p (Holm) | In 10% MCS |
| --- | ---: | ---: | ---: | ---: | :---: |
| EWMA | −1.7% | −5.6% | 3 / 8 | 1.000 | no |
| HAR (pooled) | −2.1% | −12.0% | 4 / 8 | 1.000 | no |
| HAR + bad news (pooled) | −3.2% | −11.1% | 4 / 8 | 1.000 | no |
| GARCH(1,1), Student-t | +42.1% | +93.3% | 0 / 8 | 0.023 | no |
| HAR + bad news, fit on QLIKE | −7.7% | −11.1% | 6 / 8 | 0.526 | no |
| Ridge (log fit) | +0.3% | −8.2% | 5 / 8 | 1.000 | no |
| Lasso (log fit) | +2.6% | −10.4% | 4 / 8 | 1.000 | no |
| Gamma GLM | −13.5% | −10.6% | 8 / 8 | 0.169 | yes |
| Gradient boosting (log fit) | −7.7% | −9.5% | 7 / 8 | 0.322 | no |
| **Gradient boosting (gamma fit)** | **−15.8%** | **−14.5%** | **8 / 8** | **0.081** | **yes** |

Going from per-stock HAR to the best model, pooling with bad-news terms gains 3.2 points,
fitting on QLIKE (gamma deviance) 4.5, the extra features 5.8 and the trees 2.3.

![Gain by group](results/phase4/gain_by_group.png)

## Robustness

The gain survives a change of target and horizon. Gradient boosting fit on QLIKE against
per-stock HAR, on each setting's own folds:

| Setting | QLIKE vs HAR | Folds ahead | Windows without a limit lock |
| --- | ---: | ---: | ---: |
| Main (5 days, Garman-Klass + overnight) | −15.8% | 8 / 8 | −7.8% |
| Target measured by Yang-Zhang | −15.6% | 8 / 8 | −6.9% |
| Target measured by squared returns | −16.7% | 8 / 8 | −9.9% |
| 1-day horizon | −10.1% | 8 / 8 | −9.1% |
| 22-day horizon | −11.1% | 6 / 8 | −10.4% |
| Strict filters (104 names) | −25.3% | 5 / 8 | −1.7% |

On the 1-day horizon the gain is significant after Holm (p < 0.001). The strict universe
is too small to tell: its gain comes almost entirely from limit-locked weeks and none of
its tests is significant. Permutation importance shows the model leans mostly on the
monthly HAR term; the extra features (tick size, turnover change, market variance) each
add 1% to 2% of QLIKE. Details in
[results/phase5/robustness.md](results/phase5/robustness.md).

## Method in brief

The data is daily bars for 612 IDX sharia stocks, 2021-01-04 to 2026-12-02, from Yahoo
Finance in one download (`auto_adjust=False`, with dividends and splits). Yahoo prices are
split-adjusted, so the traded price, which tick sizes and price limits depend on, is
rebuilt from the split history.

The session calendar comes from the cross-section. Bad prints are caught with the IDX
price-limit rules, whose auto-rejection bands and their changes in 2020, 2023 and 2025 I
checked against the data, and suspensions and stale bars are flagged. Details are in
[results/phase1/data_report.md](results/phase1/data_report.md).

The target is the mean daily variance over t+1..t+5, measured by Garman-Klass plus the
squared overnight return and floored at the variance of a one-tick move. Each fold uses
names with at most 20% stale days, median turnover of at least Rp1 billion and 120 days in
the training window, and a tick of at most 1% of the price at the origin.

The models are naive, EWMA, HAR (per stock, pooled, with bad-news terms), GARCH(1,1) and
GJR-GARCH with Student-t errors, ridge, lasso, a gamma GLM and histogram gradient boosting.
Hyperparameters are tuned on the last 20% of each training window, after the same
5-session gap. Forecasts are scored with QLIKE on variance levels, with MSE as a second
loss, and compared with Diebold-Mariano tests on the daily cross-sectional mean loss
difference (Newey-West errors), Holm correction and the Model Confidence Set.

## Limits

The target is a daily range proxy, since there is no intraday data. Price limits cap the
range on limit days, and those days carry about half the gain. The universe is today's
sharia list, so delisted names are missing. Yahoo is the only source.

## Reproduce

Python 3.13. From the repository root:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # .venv/bin/python on macOS/Linux
.venv/Scripts/python scripts/reproduce.py
```

`reproduce.py` downloads the snapshot to `data/raw/snapshot.db` if it is not there, then
builds the panel, runs the baselines, the ML models, the breakdowns and the robustness
checks, and runs the tests. It takes about 20 minutes on a 6-core laptop after the
download, 15 of them for the robustness checks. Each step is also
a script of its own in `scripts/`.

Price data is not committed. The results here come from a snapshot with this fingerprint
(printed by `scripts/fetch_snapshot.py` and written to `results/phase1/config.json`):

| Rows | Tickers | First | Last | sha256 (first 16) |
| ---: | ---: | --- | --- | --- |
| 766,223 | 612 | 2021-01-04 | 2026-12-02 | `22ff2420d0067af0` |

Yahoo revises its history, so a fresh download can differ slightly and change the numbers
a little. A test refetch of three names matched the snapshot exactly.

Run the tests alone with `.venv/Scripts/python -m pytest` (52 tests: the IDX rules, data
flags, the target, the folds and losses, and each model family on simulated data).

## Data source and disclaimer

Prices come from Yahoo Finance through the unofficial
[yfinance](https://github.com/ranaroussi/yfinance) library. They are not part of this
repository: `scripts/fetch_snapshot.py` downloads them to your machine, and using them is
subject to Yahoo's terms, which allow personal, non-commercial use. The committed results
contain only statistics and charts derived from them, not the prices themselves. This
project is not affiliated with Yahoo or the Indonesia Stock Exchange.

This is a research project and not investment advice. Nothing here recommends buying or
selling any security, and the forecasts were never tested as a trading signal.

## License

Code is released under the [MIT License](LICENSE). The license covers the code and the
write-up, not the Yahoo Finance data.

## Layout

```
config/tickers.txt        the 612 tickers in the snapshot
scripts/
  fetch_snapshot.py       Yahoo download into data/raw/snapshot.db
  build_panel.py          phase 1: clean panel, target, data report
  run_baselines.py        phase 2: naive, EWMA, HAR, GARCH
  run_ml.py               phase 3: pooled linear and boosting models
  run_breakdowns.py       phase 4: gains by regime, liquidity, price, limit locks
  run_robustness.py       phase 5: other targets, horizons and filters; feature importance
  reproduce.py            all of the above, then the tests
src/
  rules.py                IDX tick sizes, price limits and their history
  data.py                 loading, session calendar, flags, eligibility
  target.py               variance proxies and the forward target
  features.py             HAR and extra features, all known at the origin
  evaluate.py             folds, losses, Diebold-Mariano, Holm, MCS
  reporting.py            comparison tables
  models/                 baselines, HAR, GARCH, ML
tests/                    unit tests
results/phase1..5/        reports, tables and charts written by the scripts
```

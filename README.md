# Forecasting next-week variance of IDX stocks

Can a model forecast the variance of an Indonesian (IDX) stock over the next five
sessions better than the HAR baseline, using only what is known at today's close?

**Short answer: yes, by 15.8% on QLIKE, but most of the gain comes from fitting the right
loss and adding a few features, not from the trees.** On weeks without a price-limit lock,
gradient boosting fit on QLIKE is 7.7% ahead of HAR (Diebold-Mariano p < 0.001 after Holm).
Across all weeks it is 15.8% ahead and ahead in all 8 folds, but the p-value is only 0.081,
because half of that gain is earned in the 2.3% of weeks that contain a limit-down day.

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
| GARCH(1,1), Student-t | +41.6% | +91.2% | 0 / 8 | 0.024 | no |
| HAR + bad news, fit on QLIKE | −7.7% | −11.1% | 6 / 8 | 0.526 | no |
| Ridge (log fit) | +0.3% | −8.2% | 5 / 8 | 1.000 | no |
| Lasso (log fit) | +2.6% | −10.4% | 4 / 8 | 1.000 | no |
| Gamma GLM | −13.5% | −10.6% | 8 / 8 | 0.169 | yes |
| Gradient boosting (log fit) | −7.7% | −9.5% | 7 / 8 | 0.322 | no |
| **Gradient boosting (gamma fit)** | **−15.8%** | **−14.5%** | **8 / 8** | **0.081** | **yes** |

Where the gain from per-stock HAR to the best model comes from: pooling with bad-news
terms 3.2 points, fitting on QLIKE (gamma deviance) 4.5, extra features 5.8, trees 2.3.

![Gain by group](results/phase4/gain_by_group.png)

## Method in brief

- **Data.** Daily bars for 612 IDX sharia stocks, 2021-01-04 to 2026-12-02, from Yahoo
  Finance in one download (`auto_adjust=False`, with dividends and splits). Yahoo prices
  are split-adjusted, so the traded price, which tick sizes and price limits depend on, is
  rebuilt from the split history.
- **Cleaning.** Session calendar from the cross-section, bad prints caught with the IDX
  price-limit rules (the auto-rejection bands and their changes in 2020, 2023 and 2025 were
  confirmed against the data), suspensions and stale bars flagged. See
  [results/phase1/data_report.md](results/phase1/data_report.md).
- **Target.** Mean daily variance over t+1..t+5, measured by Garman-Klass plus the squared
  overnight return, floored at the variance of a one-tick move.
- **Universe per fold.** Names with at most 20% stale days, median turnover of at least
  Rp1 billion and 120 days in the training window, and a tick of at most 1% of the price at
  the origin.
- **Models.** Naive, EWMA, HAR (per stock, pooled, with bad-news terms), GARCH(1,1) and
  GJR-GARCH with Student-t errors, ridge, lasso, a gamma GLM and histogram gradient
  boosting. Hyperparameters are tuned on the last 20% of each training window, after the
  same 5-session gap.
- **Evaluation.** QLIKE on variance levels (MSE as a second loss), Diebold-Mariano on the
  daily cross-sectional mean loss difference with Newey-West errors, Holm correction, and
  the Model Confidence Set.

## Limits

The target is a daily range proxy, not intraday realized variance. Price limits cap the
range on the days that matter most. The universe is today's sharia list, so delisted names
are missing. Yahoo is the only source. This is a forecasting study, not a trading strategy.

## Reproduce

Python 3.13. From the repository root:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # .venv/bin/python on macOS/Linux
.venv/Scripts/python scripts/reproduce.py
```

`reproduce.py` downloads the snapshot to `data/raw/snapshot.db` if it is not there, then
builds the panel, runs the baselines, the ML models and the breakdowns, and runs the
tests. It takes about four minutes on a 6-core laptop after the download. Each step is also
a script of its own in `scripts/`.

Price data is not committed. The results here come from a snapshot with this fingerprint
(printed by `scripts/fetch_snapshot.py` and written to `results/phase1/config.json`):

| Rows | Tickers | First | Last | sha256 (first 16) |
| ---: | ---: | --- | --- | --- |
| 766,223 | 612 | 2021-01-04 | 2026-12-02 | `22ff2420d0067af0` |

Yahoo revises its history, so a fresh download can differ slightly and change the numbers
a little. A test refetch of three names matched the snapshot exactly.

Run the tests alone with `.venv/Scripts/python -m pytest` (50 tests: the IDX rules, data
flags, the target, the folds and losses, and each model family on simulated data).

## Data source and disclaimer

Prices come from Yahoo Finance through the unofficial
[yfinance](https://github.com/ranaroussi/yfinance) library. They are not part of this
repository: `scripts/fetch_snapshot.py` downloads them to your machine, and using them is
subject to Yahoo's terms, which allow personal, non-commercial use. The committed results
contain only statistics and charts derived from them, not the prices themselves. This
project is not affiliated with Yahoo or the Indonesia Stock Exchange.

This is a research project, not investment advice. The forecasts are not a trading
signal, and nothing here recommends buying or selling any security.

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
results/phase1..4/        reports, tables and charts written by the scripts
```

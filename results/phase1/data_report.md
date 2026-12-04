# Phase 1 data-quality report

Snapshot: `snapshot.db` (766,223 rows, 612 tickers, 2021-01-04 to 2026-12-02, fingerprint `22ff2420d0067af0`), fetched by `scripts/fetch_snapshot.py`. This report is written by `scripts/build_panel.py`.

## Snapshot

- 766,223 rows, 612 names, 2021-01-04 to 2026-12-02.
- 1,426 exchange sessions; no rows on other dates (no holiday rows).
- 1,795 dividend ex-dates and 73 splits.

## Flags

| Flag | Rows | Share | Effect |
| --- | ---: | ---: | --- |
| `bad_bar` | 27 | 0.00% | proxy dropped |
| `bad_limit` | 30 | 0.00% | proxy dropped |
| `under_rp50` | 35,066 | 4.58% | proxy dropped (under Rp50 before 28 Sep 2026: call-auction board or unrecorded split) |
| `prev_gap` | 612 | 0.08% | proxy dropped (first row or after a suspension) |
| `locked_up` | 4,058 | 0.53% | kept, flagged |
| `locked_down` | 15,023 | 1.96% | kept, flagged |
| `flat` | 86,512 | 11.29% | kept |
| `stale` | 71,010 | 9.27% | kept; drives the liquidity rule |
| tick over 1% of price | 152,589 | 19.91% | excluded as a forecast origin |

730,494 rows (95.3%) have a usable daily proxy.

Bad prints (`bad_limit`) by year: 2021: 4, 2022: 6, 2023: 2, 2024: 5, 2025: 2, 2026: 11.
They include the ENRG drops of 2026-08-11 and 2026-09-28 and the VKTR drop of 2026-09-28; every flagged row is listed in `bad_prints.csv`.

## Price-limit regimes, checked against the data

Second-worst daily close-to-close fall among names above Rp200, on days with no dividend or split, compared with the lower limit in force.

If the table is right, the second-worst fall reaches the rule on many days and goes beyond it on almost none. A fall beyond the rule by more than one point would mean a wrong date or limit.

| Regime from | Rule at Rp1,000 | Days | At the rule (within 1 pt) | Beyond the rule by >1 pt |
| --- | ---: | ---: | ---: | ---: |
| 2020-03-13 | 7% | 589 | 566 | 22 |
| 2023-06-05 | 15% | 60 | 17 | 0 |
| 2023-09-04 | symmetric (25%) | 377 | 19 | 0 |
| 2025-04-08 | 15% | 366 | 156 | 1 |
| 2026-10-19 | 7% | 33 | 25 | 8 |

In the 7% regimes, the 30 days beyond the rule all stop at 10.0% or less: some names have a 10% limit, probably on a board with its own rule. The bad-print check never uses a lower limit tighter than 10% for this reason.

## Proxy against squared close-to-close returns

Ratio of mean proxy to mean squared close-to-close return, usable rows. "Liquid" means not stale and tick no more than 1% of price.

| Price bucket | Rows | GK + overnight | Parkinson + overnight | Liquid rows | GK + overnight, liquid |
| --- | ---: | ---: | ---: | ---: | ---: |
| ≤100 | 119,357 | 1.83 | 1.76 | 1,875 | 2.21 |
| 100–200 | 141,289 | 1.57 | 1.51 | 138,186 | 1.57 |
| 200–500 | 170,040 | 1.36 | 1.33 | 162,474 | 1.36 |
| 500–2k | 193,474 | 1.31 | 1.29 | 182,337 | 1.31 |
| 2k–5k | 59,688 | 1.15 | 1.15 | 55,081 | 1.15 |
| >5k | 46,646 | 1.04 | 1.08 | 38,843 | 1.04 |

Correlation of log 5-day targets: proxy against close-to-close 0.61, against Yang-Zhang 0.99.

## Target

- 726,476 rows have a 5-day target (94.8% of session rows); 611,060 also pass the tick rule at the origin.
- The one-tick floor binds on 6.90% of targets.
- 7.3% of target windows contain a limit-locked day.
- Log target: median -7.10 (about 46% annualized), 1st–99th percentile -11.82 to -4.10.

## Universe under the default liquidity rule

Stale share at most 20%, median daily turnover at least Rp1 billion, at least 120 days, each measured in the training window only.

| Training window | Eligible names |
| --- | ---: |
| 2021-01-04 to 2022-12-31 | 169 |
| 2021-01-04 to 2023-12-31 | 185 |
| 2021-01-04 to 2024-12-31 | 193 |
| 2021-01-04 to 2025-12-31 | 198 |

## Plots

![limit_regimes.png](limit_regimes.png)
![proxy_ratio_by_price.png](proxy_ratio_by_price.png)
![median_vol_over_time.png](median_vol_over_time.png)
![target_hist.png](target_hist.png)

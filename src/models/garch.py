"""GARCH(1,1) and GJR-GARCH(1,1,1) with Student-t errors, per stock.

Fit on 100 x close-to-close log returns through the last training origin,
then roll forward over the test block with the parameters fixed: each test
origin's forecast uses returns up to that day only. The 5-day forecast is
the mean of the 1- to 5-step variance forecasts.

GARCH forecasts close-to-close variance, which sits below the range proxy
(phase 1: 4-57% depending on price). ``level_scale`` measures that ratio by
price bucket on the training rows; the runner multiplies the forecasts by it.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

PRICE_BUCKETS = [0, 100, 200, 500, 2000, 5000, np.inf]


def fit_forecast(dates: np.ndarray, returns: np.ndarray, n_train: int, gjr: bool,
                 horizon: int = 5) -> tuple[np.ndarray, np.ndarray, str]:
    """Forecasts for rows n_train..end of one stock's return series.

    Returns (dates, mean daily variance forecast, status). Status is "t",
    "normal" (Student-t failed to converge) or "failed".
    """
    from arch import arch_model

    y = pd.Series(returns * 100.0, index=pd.DatetimeIndex(dates))
    if n_train < 100 or n_train >= len(y):
        return dates[n_train:], np.full(len(y) - n_train, np.nan), "failed"
    for dist in ("t", "normal"):
        am = arch_model(y, mean="zero", vol="garch", p=1, o=1 if gjr else 0, q=1,
                        dist=dist, rescale=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                res = am.fit(last_obs=n_train, disp="off", show_warning=False)
            except Exception:  # noqa: BLE001 - optimizer failures fall through
                continue
        if res.convergence_flag != 0 or not np.all(np.isfinite(res.params)):
            continue
        fc = res.forecast(horizon=horizon, start=n_train, reindex=False, method="analytic")
        v = fc.variance.mean(axis=1).to_numpy() / 1e4
        return dates[n_train:], v, dist
    return dates[n_train:], np.full(len(y) - n_train, np.nan), "failed"


def level_scale(train: pd.DataFrame) -> pd.Series:
    """Mean proxy over mean squared close-to-close return, by traded-price bucket."""
    b = pd.cut(train["traded_close"], PRICE_BUCKETS)
    g = train.groupby(b, observed=True)
    return g["var_gk"].mean() / g["var_cc"].mean()


def apply_scale(test: pd.DataFrame, forecast: pd.Series, scale: pd.Series) -> pd.Series:
    b = pd.cut(test["traded_close"], PRICE_BUCKETS)
    return forecast * b.map(scale).astype(float).to_numpy()

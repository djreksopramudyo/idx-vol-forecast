"""HAR regressions on log variance, converted back to levels with a smearing factor.

exp() of a log forecast estimates roughly the median, which is too low for a
variance forecast, and QLIKE punishes forecasts that are too low the most.
Each fit multiplies exp(prediction) by the mean of exp(residual) on its own
training rows (Duan's smearing estimator).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..features import har_design

MIN_ROWS_PER_STOCK = 100


def _fit(x: pd.DataFrame, y: pd.Series) -> tuple[np.ndarray, float]:
    X = np.column_stack([np.ones(len(x)), x.to_numpy()])
    beta, *_ = np.linalg.lstsq(X, y.to_numpy(), rcond=None)
    resid = y.to_numpy() - X @ beta
    return beta, float(np.mean(np.exp(resid)))


def _predict(x: pd.DataFrame, beta: np.ndarray, smear: float) -> np.ndarray:
    X = np.column_stack([np.ones(len(x)), x.to_numpy()])
    return np.exp(X @ beta) * smear


def pooled(train: pd.DataFrame, test: pd.DataFrame, bad_news: bool = False) -> pd.Series:
    """One set of coefficients for every stock."""
    beta, smear = _fit(har_design(train, bad_news), np.log(train["target"]))
    return pd.Series(_predict(har_design(test, bad_news), beta, smear), index=test.index)


def per_stock(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.Series, int]:
    """Coefficients fit stock by stock; stocks with too few rows use the pooled fit.

    Returns the forecasts and the number of test stocks that fell back.
    """
    beta_p, smear_p = _fit(har_design(train), np.log(train["target"]))
    out = pd.Series(np.nan, index=test.index)
    fell_back = 0
    by_ticker = dict(tuple(train.groupby("ticker")))
    for tk, te in test.groupby("ticker"):
        tr = by_ticker.get(tk)
        if tr is not None and len(tr) >= MIN_ROWS_PER_STOCK:
            beta, smear = _fit(har_design(tr), np.log(tr["target"]))
        else:
            beta, smear = beta_p, smear_p
            fell_back += 1
        out.loc[te.index] = _predict(har_design(te), beta, smear)
    return out, fell_back

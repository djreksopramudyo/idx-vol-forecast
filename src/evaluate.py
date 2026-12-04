"""Walk-forward folds, losses and the significance tests.

Folds are expanding windows on the session calendar. A training row's target
covers t+1..t+5, so the last training origin is six sessions before the first
test day: five sessions sit between them, and no training label touches a
test-period price.

QLIKE is written as y/h - ln(y/h) - 1, which is zero for a perfect forecast
and equals half the gamma deviance.

Diebold-Mariano runs on the daily cross-sectional mean of the loss
difference, with Newey-West errors. Averaging across stocks handles stocks
that move together; the Newey-West lags handle the overlapping 5-day targets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

HORIZON = 5

# Study settings shared by the phase 2 to 4 scripts; change them here only.
FIRST_TEST = "2023-01-01"            # first test block starts here
TICK_MAX = 0.01                      # origins whose tick exceeds 1% of the price are left out
REFERENCE = "HAR (per stock)"        # every comparison is against this model
SECOND_REF = "HAR + bad news (pooled)"


@dataclass(frozen=True)
class Fold:
    number: int
    train_last: int      # last training origin (session index)
    test_first: int      # first test origin
    test_last: int       # last test origin

    def train_mask(self, sess: pd.Series) -> pd.Series:
        return sess <= self.train_last

    def test_mask(self, sess: pd.Series) -> pd.Series:
        return (sess >= self.test_first) & (sess <= self.test_last)


def make_folds(sessions: pd.DatetimeIndex, first_test: str, months: int = 6,
               horizon: int = HORIZON) -> list[Fold]:
    """Expanding folds with test blocks of ``months`` months from ``first_test``."""
    sessions = pd.DatetimeIndex(sessions)
    last_origin = len(sessions) - 1 - horizon          # last row whose target exists
    starts = pd.date_range(pd.Timestamp(first_test), sessions[last_origin], freq=f"{months}MS")
    folds = []
    for i, s in enumerate(starts):
        first = int(sessions.searchsorted(s))
        end = starts[i + 1] if i + 1 < len(starts) else sessions[-1] + pd.Timedelta(days=1)
        last = min(int(sessions.searchsorted(end)) - 1, last_origin)
        if first > last:
            continue
        folds.append(Fold(len(folds) + 1, first - horizon - 1, first, last))
    return folds


def qlike(y, h):
    r = np.asarray(y, float) / np.asarray(h, float)
    return r - np.log(r) - 1.0


def mse(y, h):
    return (np.asarray(y, float) - np.asarray(h, float)) ** 2


def mse_log(y, h):
    return (np.log(np.asarray(y, float)) - np.log(np.asarray(h, float))) ** 2


LOSSES = {"qlike": qlike, "mse": mse, "mse_log": mse_log}


def newey_west_var(x: np.ndarray, lags: int) -> float:
    """Long-run variance of a series (Bartlett kernel)."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    v = x @ x / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (x[k:] @ x[:-k]) / n
    return float(v)


def nw_lags(n: int, horizon: int = HORIZON) -> int:
    """At least the horizon; more for long samples (the usual 4(n/100)^(2/9) rule)."""
    return max(horizon, int(np.floor(4 * (n / 100) ** (2 / 9))))


def diebold_mariano(daily_diff: pd.Series, horizon: int = HORIZON) -> dict:
    """DM test on a daily series of mean loss differences (model minus benchmark).

    Negative mean = the model has the lower loss.
    """
    d = daily_diff.dropna().to_numpy()
    n = len(d)
    lags = nw_lags(n, horizon)
    se = np.sqrt(newey_west_var(d, lags) / n)
    t = d.mean() / se
    return {"mean_diff": d.mean(), "dm_stat": t, "p_value": 2 * stats.norm.sf(abs(t)),
            "days": n, "nw_lags": lags}


def holm(pvalues: pd.Series) -> pd.Series:
    """Holm step-down adjusted p-values."""
    p = pvalues.dropna().sort_values()
    m = len(p)
    adj = np.maximum.accumulate([(m - i) * v for i, v in enumerate(p.to_numpy())])
    return pd.Series(np.minimum(adj, 1.0), index=p.index).reindex(pvalues.index)


def model_confidence_set(daily_losses: pd.DataFrame, size: float = 0.10, reps: int = 2000,
                         block: int = 10, seed: int = 0) -> pd.DataFrame:
    """Hansen-Lunde-Nason MCS on daily mean losses (rows: days, columns: models)."""
    from arch.bootstrap import MCS

    mcs = MCS(daily_losses.dropna(), size=size, reps=reps, block_size=block,
              method="r", seed=seed)
    mcs.compute()
    pv = mcs.pvalues.iloc[:, 0].rename("mcs_p")
    out = pv.to_frame()
    out["in_mcs"] = out.index.isin(mcs.included)
    return out

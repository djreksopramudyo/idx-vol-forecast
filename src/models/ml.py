"""Pooled regularized-linear and gradient-boosting models.

Two ways to get a variance forecast in levels:

* "log": fit log target with squared error, then multiply exp(prediction) by
  a smearing factor. The factor is the mean of exp(residual) on the
  validation rows, not the training rows: a flexible model's training
  residuals are too small and would understate it.
* "gamma": fit the level target with gamma deviance (log link), which is
  twice QLIKE, so the model optimizes the evaluation loss itself.

Hyperparameters are chosen inside the training window: the last 20% of its
sessions are the validation block, with the same 5-session gap before it as
between a training window and its test block. The chosen setting is refit
on the whole training window.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from itertools import product
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import GammaRegressor, Lasso, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import evaluate

VAL_SHARE = 0.2
GAP = evaluate.HORIZON + 1

NUMERIC = ["log_rv_d", "log_rv_w", "log_rv_m", "neg_d", "neg_w", "neg_m", "ret_d", "sign_d",
           "dlog_turn", "log_mkt_d", "log_mkt_w", "log_tick_rel", "cal_days"]
SOURCE_COLS = ["rv_d", "rv_w", "rv_m", "neg_d", "neg_w", "neg_m", "ret_d", "sign_d",
               "dlog_turn", "mkt_d", "mkt_w", "tick_rel", "cal_days", "dow"]


def design(df: pd.DataFrame, linear: bool, cols: list[str] | None = None) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    for c in ("rv_d", "rv_w", "rv_m", "mkt_d", "mkt_w", "tick_rel"):
        x[f"log_{c}"] = np.log(df[c])
    for c in ("neg_d", "neg_w", "neg_m", "ret_d", "sign_d", "dlog_turn", "cal_days"):
        x[c] = df[c]
    x = x[cols if cols is not None else NUMERIC]
    if cols is not None:
        return x
    if linear:
        for d in range(1, 5):
            x[f"dow_{d}"] = (df["dow"] == d).astype(float)
    else:
        x["dow"] = df["dow"]
    return x


@dataclass
class Spec:
    name: str
    kind: str                       # "log" or "gamma"
    linear: bool
    make: Callable[..., object]
    grid: dict = field(default_factory=dict)
    cols: list[str] | None = None      # None = every feature


def _ridge(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def _lasso(alpha):
    return make_pipeline(StandardScaler(), Lasso(alpha=alpha, max_iter=5000))


def _gamma_lin(alpha):
    return make_pipeline(StandardScaler(), GammaRegressor(alpha=alpha, max_iter=1000))


def _hgb(loss, learning_rate, max_leaf_nodes, min_samples_leaf, max_iter):
    return HistGradientBoostingRegressor(
        loss=loss, learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf, max_iter=max_iter, l2_regularization=1.0,
        categorical_features=["dow"], early_stopping=False, random_state=0)


HGB_GRID = {"learning_rate": [0.05], "max_leaf_nodes": [15, 31],
            "min_samples_leaf": [200, 1000], "max_iter": [150, 400]}

HAR_BAD_NEWS = ["log_rv_d", "log_rv_w", "log_rv_m", "neg_d", "neg_w", "neg_m"]

SPECS = [
    Spec("HAR + bad news (gamma fit)", "gamma", True, _gamma_lin,
         {"alpha": [1e-4, 1e-3, 1e-2, 1e-1]}, cols=HAR_BAD_NEWS),
    Spec("Ridge", "log", True, _ridge, {"alpha": [0.1, 10.0, 1000.0, 1e5]}),
    Spec("Lasso", "log", True, _lasso, {"alpha": [1e-4, 1e-3, 1e-2, 3e-2]}),
    Spec("Gamma GLM", "gamma", True, _gamma_lin, {"alpha": [1e-4, 1e-3, 1e-2, 1e-1]}),
    Spec("GBM (log)", "log", False, lambda **k: _hgb("squared_error", **k), HGB_GRID),
    Spec("GBM (gamma)", "gamma", False, lambda **k: _hgb("gamma", **k), HGB_GRID),
]


def _grid(grid: dict) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, v)) for v in product(*(grid[k] for k in keys))]


def _fit_predict(spec: Spec, params: dict, x_fit, y_fit, x_pred) -> np.ndarray:
    """Raw prediction: log variance for "log", variance for "gamma"."""
    model = spec.make(**params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(x_fit, np.log(y_fit) if spec.kind == "log" else y_fit)
    return model.predict(x_pred)


def validation_split(sess: pd.Series, gap: int = GAP) -> tuple[pd.Series, pd.Series]:
    """(inner-train, validation) masks: the last VAL_SHARE of sessions, after a gap."""
    s = np.sort(sess.unique())
    first_val = s[int(np.floor(len(s) * (1 - VAL_SHARE)))]
    return sess <= first_val - gap, sess >= first_val


def fit_and_forecast(spec: Spec, train: pd.DataFrame, test: pd.DataFrame,
                     gap: int = GAP) -> tuple[pd.Series, dict]:
    """Tune on the validation block, refit on the whole window, forecast the test rows."""
    x_tr, x_te = design(train, spec.linear, spec.cols), design(test, spec.linear, spec.cols)
    y = train["target"].to_numpy()
    inner, val = validation_split(train["sess"], gap)
    inner, val = inner.to_numpy(), val.to_numpy()

    scores = []
    for params in _grid(spec.grid):
        raw = _fit_predict(spec, params, x_tr[inner], y[inner], x_tr[val])
        if spec.kind == "log":
            smear = float(np.mean(np.exp(np.log(y[val]) - raw)))
            level = np.exp(raw) * smear
        else:
            smear, level = 1.0, raw
        level = np.maximum(level, train["var_floor"].to_numpy()[val])
        scores.append((float(np.mean(evaluate.qlike(y[val], level))), params, smear))
    score, best, smear = min(scores, key=lambda s: s[0])

    raw = _fit_predict(spec, best, x_tr, y, x_te)
    level = np.exp(raw) * smear if spec.kind == "log" else raw
    return pd.Series(level, index=test.index), {"params": best, "smear": round(smear, 4),
                                                "val_qlike": round(score, 4)}

"""Naive and EWMA forecasts of the mean daily variance over the next five sessions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import evaluate

EWMA_GRID = (0.80, 0.85, 0.90, 0.94, 0.97)


def naive(test: pd.DataFrame) -> pd.Series:
    """Next week's variance equals the last week's (mean proxy over t-4..t)."""
    return test["rv_w"]


def add_ewma(panel: pd.DataFrame, grid=EWMA_GRID) -> pd.DataFrame:
    """EWMA of the floored daily proxy for each decay in ``grid``; causal by construction."""
    n = int(panel["sess"].max()) + 1
    idx = pd.RangeIndex(n, name="sess")
    var = panel.pivot(index="sess", columns="ticker", values="var_gk").reindex(idx)
    floor = panel.pivot(index="sess", columns="ticker", values="var_floor").reindex(idx)
    var = var.where(var.isna(), np.maximum(var, floor))
    out = panel
    for lam in grid:
        e = var.ewm(alpha=1 - lam, adjust=False, ignore_na=True).mean()
        e = e.where(var.notna())          # no forecast from a day with no usable bar
        out = out.join(e.stack(future_stack=True).rename(f"ewma_{lam:.2f}"), on=["sess", "ticker"])
    return out


def ewma(train: pd.DataFrame, test: pd.DataFrame, grid=EWMA_GRID) -> tuple[pd.Series, float]:
    """EWMA with the decay that minimizes QLIKE on the training rows."""
    scores = {lam: np.nanmean(evaluate.qlike(train["target"], train[f"ewma_{lam:.2f}"]))
              for lam in grid}
    best = min(scores, key=scores.get)
    return test[f"ewma_{best:.2f}"], best

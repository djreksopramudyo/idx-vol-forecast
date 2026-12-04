"""Features known at the close of day t.

Every feature at row t uses session rows up to and including t of the same
stock, plus cross-sectional values from day t. Daily variances are floored at
the one-tick variance before any mean or log, so logs are defined on flat days.

    rv_d, rv_w, rv_m     mean daily proxy over the last 1, 5 and 22 sessions
    neg_d, neg_w, neg_m  min(0, mean close-to-close return) over the same windows
    mkt_d, mkt_w         equal-weighted mean of rv_d across stocks on day t,
                         and its mean over the last 5 sessions
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS = {"d": 1, "w": 5, "m": 22}
MIN_SHARE = 0.8   # share of a window that must be present


def _wide(panel: pd.DataFrame, col: str) -> pd.DataFrame:
    n = int(panel["sess"].max()) + 1
    return (panel.pivot(index="sess", columns="ticker", values=col)
            .reindex(pd.RangeIndex(n, name="sess")).astype(float))


def _long(w: pd.DataFrame, name: str) -> pd.Series:
    return w.stack(future_stack=True).rename(name)


def add_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Add HAR, bad-news and market features to a panel from ``target.add_targets``."""
    floor = _wide(panel, "var_floor")
    var = _wide(panel, "var_gk")
    var = var.where(var.isna(), np.maximum(var, floor))
    ret = _wide(panel, "r_cc")

    cols = []
    for k, n in WINDOWS.items():
        mp = max(1, int(np.ceil(MIN_SHARE * n)))
        cols.append(_long(var.rolling(n, min_periods=mp).mean(), f"rv_{k}"))
        neg = np.minimum(ret.rolling(n, min_periods=mp).mean(), 0.0)
        cols.append(_long(neg, f"neg_{k}"))
    mkt = var.mean(axis=1)
    mkt_w = mkt.rolling(5, min_periods=4).mean()
    out = panel.join(pd.concat(cols, axis=1), on=["sess", "ticker"])
    out["mkt_d"] = out["sess"].map(mkt)
    out["mkt_w"] = out["sess"].map(mkt_w)
    return out


def add_ml_features(panel: pd.DataFrame, sessions: pd.DatetimeIndex, h: int = 5) -> pd.DataFrame:
    """Extra features for the ML models, on a panel from ``add_features``.

    ret_d      close-to-close return on day t, and sign_d its sign
    dlog_turn  log turnover on day t minus log mean turnover over t-22..t-1
    dow        day of week of t (0 = Monday)
    cal_days   calendar days from t to the 5th next session. IDX publishes its
               holiday calendar in advance, so this is known at day t; it is the
               one feature that reads the session calendar ahead of t.
    """
    out = panel.copy()
    out["ret_d"] = out["r_cc"]
    out["sign_d"] = np.sign(out["r_cc"])
    turn = np.log(_wide(out, "turnover") + 1.0)
    prior = np.log(np.exp(turn).shift(1).rolling(22, min_periods=18).mean())
    out = out.join(_long(turn - prior, "dlog_turn"), on=["sess", "ticker"])
    out["dow"] = out["date"].dt.day_of_week
    s = pd.Series(pd.DatetimeIndex(sessions))
    ahead = (s.shift(-h) - s).dt.days
    out["cal_days"] = out["sess"].map(ahead)
    return out


HAR_COLS = ["rv_d", "rv_w", "rv_m"]
NEG_COLS = ["neg_d", "neg_w", "neg_m"]


def har_design(df: pd.DataFrame, bad_news: bool = False) -> pd.DataFrame:
    """Regressors for a log-HAR: logs of rv_d, rv_w, rv_m (and raw bad-news terms)."""
    x = np.log(df[HAR_COLS])
    x.columns = [f"log_{c}" for c in HAR_COLS]
    if bad_news:
        x = pd.concat([x, df[NEG_COLS]], axis=1)
    return x

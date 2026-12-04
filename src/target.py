"""Daily variance proxies and the 5-day forward target.

Main proxy (Garman-Klass plus the overnight gap):

    var_t = on_t^2 + 0.5 ln(H_t/L_t)^2 - (2 ln 2 - 1) ln(C_t/O_t)^2,
    on_t  = ln((O_t + D_t) / C_{t-1})

D_t is the cash dividend on an ex-date, zero otherwise. Cross-checks:
Parkinson plus the overnight gap, squared close-to-close returns, and
Yang-Zhang over the 5-day window.

The target at day t is the mean daily proxy over sessions t+1 to t+5. It is
missing when any of those five sessions is missing or unusable for the stock;
the window is never stretched over a suspension.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LN2 = np.log(2.0)
HORIZON = 5


def overnight(open_, prev_close, dividend=0.0):
    return np.log((open_ + dividend) / prev_close)


def close_to_close(close, prev_close, dividend=0.0):
    return np.log((close + dividend) / prev_close)


def gk_intraday(open_, high, low, close):
    """Garman-Klass open-to-close part. Never negative when low <= open, close <= high."""
    return 0.5 * np.log(high / low) ** 2 - (2 * LN2 - 1) * np.log(close / open_) ** 2


def parkinson_intraday(high, low):
    return np.log(high / low) ** 2 / (4 * LN2)


def rogers_satchell(open_, high, low, close):
    return (np.log(high / close) * np.log(high / open_)
            + np.log(low / close) * np.log(low / open_))


def yz_weight(n: int) -> float:
    """Yang-Zhang k for an n-day window."""
    return 0.34 / (1.34 + (n + 1) / (n - 1))


def usable(panel: pd.DataFrame) -> pd.Series:
    """Rows whose proxy can be computed: clean bar, a previous session, no bad print."""
    bad = panel["bad_bar"] | panel["bad_limit"] | panel["under_rp50"] | panel["prev_gap"]
    return ~bad & panel["pc"].notna()


def add_daily(panel: pd.DataFrame) -> pd.DataFrame:
    """Add daily proxy columns; unusable rows get NaN."""
    p = panel.copy()
    ok = usable(p)
    o, h, low, c = p["open"], p["high"], p["low"], p["close"]
    on = overnight(o, p["pc"], p["dividends"])
    p["r_on"] = on.where(ok)
    p["r_oc"] = np.log(c / o).where(ok)
    p["r_cc"] = close_to_close(c, p["pc"], p["dividends"]).where(ok)
    p["var_gk"] = (on ** 2 + gk_intraday(o, h, low, c)).where(ok)
    p["var_park"] = (on ** 2 + parkinson_intraday(h, low)).where(ok)
    p["var_cc"] = p["r_cc"] ** 2
    p["rs"] = rogers_satchell(o, h, low, c).where(ok)
    # Variance of a one-tick day: the smallest move the price grid can show.
    p["var_floor"] = 0.5 * np.log1p(p["tick_rel"]) ** 2
    return p


def forward_mean(wide: pd.DataFrame, h: int = HORIZON) -> pd.DataFrame:
    """Mean over rows t+1..t+h of a (session x ticker) frame; NaN if any is NaN."""
    return wide.rolling(h, min_periods=h).mean().shift(-h)


def add_targets(daily: pd.DataFrame, h: int = HORIZON) -> pd.DataFrame:
    """Add forward targets on the session grid.

    target       mean var_gk over t+1..t+h, floored at the one-tick variance of day t
    target_raw   the same before the floor
    target_park, target_cc, target_yz   cross-check targets (not floored)
    floor_binds  the floor raised the target
    win_locked   a day in t+1..t+h closed at a price limit
    win_stale    share of stale days in t+1..t+h
    """
    d = daily
    n_sess = int(d["sess"].max()) + 1
    grid = pd.RangeIndex(n_sess, name="sess")

    def wide(col: str) -> pd.DataFrame:
        return d.pivot(index="sess", columns="ticker", values=col).reindex(grid)

    fw = {c: forward_mean(wide(c).astype(float), h)
          for c in ("var_gk", "var_park", "var_cc", "r_on", "r_oc", "rs")}
    # Yang-Zhang with zero-mean variances: the window is too short to demean.
    k = yz_weight(h)
    on2, oc2 = forward_mean(wide("r_on") ** 2, h), forward_mean(wide("r_oc") ** 2, h)
    yz = on2 + k * oc2 + (1 - k) * fw["rs"]
    has = wide("var_gk").notna()
    flag = lambda col: wide(col).astype(float).fillna(0.0)  # noqa: E731
    locked = forward_mean(((flag("locked_up") + flag("locked_down")) > 0).astype(float).where(has), h)
    stale = forward_mean(flag("stale").where(has), h)

    def long(w: pd.DataFrame, name: str) -> pd.Series:
        return w.stack(future_stack=True).rename(name)

    cols = pd.concat([long(fw["var_gk"], "target_raw"), long(fw["var_park"], "target_park"),
                      long(fw["var_cc"], "target_cc"), long(yz, "target_yz"),
                      long(locked, "win_locked"), long(stale, "win_stale")], axis=1)
    out = d.join(cols, on=["sess", "ticker"])
    out["target"] = np.maximum(out["target_raw"], out["var_floor"]).where(out["target_raw"].notna())
    out["floor_binds"] = out["target_raw"] < out["var_floor"]
    out["win_locked"] = out["win_locked"] > 0
    return out

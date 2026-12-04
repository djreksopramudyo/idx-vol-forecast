"""Load the price snapshot and flag what the variance proxy cannot use.

The snapshot is the ``raw_bars`` table of a one-run Yahoo download
(``auto_adjust=False`` plus dividends and splits). Two facts about it shape
everything here:

* Yahoo adjusts even these prices for splits. Ratios across a split are
  continuous, but the price that actually traded, which tick sizes and price
  limits depend on, is the stored price times every later split factor.
* They are not adjusted for dividends, so a return that crosses an ex-date
  adds the dividend back.

Nothing here drops a row on its own. ``prepare`` returns every session row
with flags; the target and the eligibility rules decide what to leave out.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from . import rules

PRICE_TOL = 0.002   # slack on price-limit checks, on top of one tick


def load_snapshot(path: str | Path) -> pd.DataFrame:
    """``raw_bars`` from the snapshot database, opened read-only."""
    uri = f"file:{Path(path).as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        df = pd.read_sql(
            "SELECT ticker, date, open, high, low, close, volume, dividends, splits "
            "FROM raw_bars ORDER BY ticker, date", conn)
    df["date"] = pd.to_datetime(df["date"])
    df[["dividends", "splits"]] = df[["dividends", "splits"]].fillna(0.0)
    return df


def snapshot_fingerprint(path: str | Path) -> dict:
    """Row and ticker counts, date range and a hash of the columns the study reads.

    Prices are hashed at 6 significant digits so that float noise between two
    otherwise identical downloads does not change the hash.
    """
    import hashlib

    df = load_snapshot(path)
    h = hashlib.sha256()
    cols = ["open", "high", "low", "close", "volume", "dividends", "splits"]
    text = df[["ticker"]].assign(date=df["date"].dt.strftime("%Y-%m-%d"),
                                 **{c: df[c].map(lambda v: f"{v:.6g}") for c in cols})
    h.update(text.to_csv(index=False, header=False).encode())
    return {"rows": len(df), "tickers": int(df["ticker"].nunique()),
            "first": f"{df['date'].min():%Y-%m-%d}", "last": f"{df['date'].max():%Y-%m-%d}",
            "sha256_16": h.hexdigest()[:16]}


def exchange_sessions(df: pd.DataFrame, min_share: float = 0.5) -> pd.DatetimeIndex:
    """Dates the exchange was open.

    A date counts when it has at least ``min_share`` of the usual number of
    names and at least ``min_share`` of its rows traded. Yahoo's holiday rows
    (a flat, zero-volume copy of the last quote) fail the second test.
    """
    by = df.groupby("date")
    n = by.size()
    traded = by["volume"].apply(lambda v: float((v > 0).mean()))
    typical = n.rolling(21, center=True, min_periods=1).median()
    ok = (n >= min_share * typical) & (traded >= min_share)
    return pd.DatetimeIndex(n.index[ok.to_numpy()])


def split_factor_after(splits: pd.Series, ticker: pd.Series) -> pd.Series:
    """Product of the split ratios strictly after each row, per ticker.

    Multiply a stored price by this to get the price that traded that day.
    """
    s = splits.where(splits > 0, 1.0)

    def later(x: pd.Series) -> pd.Series:
        through = x[::-1].cumprod()[::-1]           # this row and later
        return (through / x).astype(float)          # later only

    return s.groupby(ticker, sort=False).transform(later)


def prepare(df: pd.DataFrame, sessions: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Session rows with traded prices, previous-session links and flags.

    Columns added
    -------------
    sess          position of the date in the session calendar
    pc            previous stored close of the same ticker (split-adjusted units)
    prev_gap      the previous row is not the previous session (suspension, listing)
    ref           reference price in traded rupiah: yesterday's close in today's units
    traded_close  the close that actually traded (stored close times later splits);
                  use it, not ``close``, for anything that depends on the price level
    tick_rel      tick size over today's traded close (known at the close)
    bad_bar       a price missing or non-positive, or high/low not bracketing open/close
    bad_limit     open, high or low outside the widest limit the rules allow
    under_rp50    traded low under Rp50 before the Rp1 rule: a call-auction-board
                  name or an unrecorded split (see ``rules``)
    locked_up     closed at the upper limit (close = high)
    locked_down   closed at the lower limit in force (close = low)
    flat          high = low
    stale         flat and close equal to the previous close
    turnover      volume times close, in rupiah
    """
    if sessions is None:
        sessions = exchange_sessions(df)
    out = df[df["date"].isin(sessions)].sort_values(["ticker", "date"]).reset_index(drop=True)
    sess_pos = pd.Series(np.arange(len(sessions)), index=sessions)
    out["sess"] = sess_pos.reindex(out["date"]).to_numpy()

    g = out.groupby("ticker", sort=False)
    out["pc"] = g["close"].shift()
    out["prev_gap"] = (out["sess"] - g["sess"].shift()).ne(1)

    f = split_factor_after(out["splits"], out["ticker"])
    out["traded_close"] = out["close"] * f
    out["ref"] = out["pc"] * f
    out["tick_rel"] = rules.tick_size(out["traded_close"]) / out["traded_close"]
    out["under_rp50"] = ((out["low"] * f < rules.MIN_PRICE_BEFORE_RP1 - 1e-9)
                        & (out["date"] < rules.RP1_RULE_FROM))

    o, h, low, c = (out[k].to_numpy() for k in ("open", "high", "low", "close"))
    prices = np.column_stack([o, h, low, c])
    eps = 1e-9 * np.abs(prices).max(axis=1)
    out["bad_bar"] = (
        ~np.isfinite(prices).all(axis=1) | (prices <= 0).any(axis=1)
        | ~np.isfinite(out["volume"].to_numpy()) | (out["volume"].to_numpy() < 0)
        | (h < np.maximum(o, c) - eps) | (low > np.minimum(o, c) + eps)
    )

    ref = out["ref"].to_numpy()
    up, down = rules.limits(ref, out["date"])
    tol = rules.tick_size(ref) / ref + PRICE_TOL
    env_down = np.maximum(down, rules.ENVELOPE_MIN_DOWN)
    pc = out["pc"].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        hi_move, lo_move, op_move = h / pc - 1, low / pc - 1, o / pc - 1
        cl_move = c / pc - 1
    has_ref = np.isfinite(pc)
    out["bad_limit"] = has_ref & (
        (hi_move > up + tol) | (op_move > up + tol)
        | (lo_move < -env_down - tol) | (op_move < -env_down - tol)
    )
    same = lambda a, b: np.isclose(a, b, rtol=1e-9, atol=0.0)  # noqa: E731
    out["locked_up"] = has_ref & same(c, h) & (cl_move >= up - tol)
    out["locked_down"] = has_ref & same(c, low) & (cl_move <= -down + tol)
    out["flat"] = same(h, low)
    out["stale"] = out["flat"] & has_ref & same(c, np.where(has_ref, pc, np.nan))
    out["turnover"] = out["volume"] * out["close"]
    return out


def eligible(panel: pd.DataFrame, start, end, max_stale_share: float = 0.2,
             min_median_turnover: float = 1e9, min_days: int = 120) -> pd.Index:
    """Tickers that pass the liquidity rules inside [start, end].

    Call it with the training window of a fold, never a test window: a name
    that turned illiquid later must not be dropped from an earlier test.
    """
    w = panel[(panel["date"] >= pd.Timestamp(start)) & (panel["date"] <= pd.Timestamp(end))]
    g = w.groupby("ticker")
    stats = pd.DataFrame({
        "days": g.size(),
        "stale_share": g["stale"].mean(),
        "median_turnover": g["turnover"].median(),
    })
    ok = ((stats["days"] >= min_days) & (stats["stale_share"] <= max_stale_share)
          & (stats["median_turnover"] >= min_median_turnover))
    return stats.index[ok]

"""Small synthetic snapshots for the tests."""

from __future__ import annotations

import numpy as np
import pandas as pd


def bars(n: int = 30, tickers=("AAA.JK",), seed: int = 0, start: str = "2024-01-02",
         price: float = 1000.0) -> pd.DataFrame:
    """Random-walk OHLCV bars on consecutive business days, prices on the tick grid."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    rows = []
    for t in tickers:
        close = price
        for d in dates:
            open_ = round(close * np.exp(rng.normal(0, 0.005)) / 5) * 5
            c = round(open_ * np.exp(rng.normal(0, 0.015)) / 5) * 5
            hi = max(open_, c) + 5 * rng.integers(0, 4)
            lo = min(open_, c) - 5 * rng.integers(0, 4)
            rows.append((t, d, float(open_), float(hi), float(lo), float(c),
                         float(rng.integers(1e5, 1e7)), 0.0, 0.0))
            close = c
    return pd.DataFrame(rows, columns=["ticker", "date", "open", "high", "low", "close",
                                       "volume", "dividends", "splits"])

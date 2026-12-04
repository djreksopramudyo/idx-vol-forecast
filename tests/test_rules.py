import numpy as np
import pandas as pd

from src import rules


def test_tick_bands_are_lower_inclusive():
    p = [50, 199, 200, 499, 500, 1995, 2000, 4990, 5000, 30000]
    assert rules.tick_size(p).tolist() == [1, 1, 2, 2, 5, 5, 10, 10, 25, 25]


def test_upper_limit_tiers():
    assert rules.ara([150, 200, 201, 5000, 5001]).tolist() == [0.35, 0.35, 0.25, 0.25, 0.20]


def test_lower_limit_regimes():
    dates = pd.to_datetime(["2022-01-03", "2023-06-05", "2023-09-04", "2025-04-07",
                            "2025-04-08", "2026-10-16", "2026-10-19"])
    ref = np.full(len(dates), 1000.0)
    assert rules.arb(ref, dates).tolist() == [0.07, 0.15, 0.25, 0.25, 0.15, 0.15, 0.07]


def test_symmetric_regime_follows_price_tier():
    d = pd.to_datetime(["2024-01-02"] * 3)
    assert rules.arb([100, 1000, 9000], d).tolist() == [0.35, 0.25, 0.20]


def test_rp1_rule_only_for_cheap_names_after_it_starts():
    d = pd.to_datetime(["2026-09-25", "2026-09-28", "2026-09-28"])
    up, down = rules.limits([8.0, 8.0, 50.0], d)
    assert up.tolist() == [0.35, 1 / 8, 0.35]
    assert down.tolist() == [0.15, 1 / 8, 0.15]

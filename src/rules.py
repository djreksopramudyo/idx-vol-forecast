"""IDX trading rules the cleaning checks need: tick sizes and daily price limits.

Sources and evidence (checked 2026-12-04)
-----------------------------------------
Tick size (fraksi harga), the same table over the whole sample: Rp1 below
Rp200, Rp2 from Rp200, Rp5 from Rp500, Rp10 from Rp2,000, Rp25 from Rp5,000
(IDX Rule II-A, 2016; restated for the 28 Sep 2026 revision).

Upper limit (ARA), unchanged over the sample: 35% for a reference price up
to Rp200, 25% up to Rp5,000, 20% above.

Lower limit (ARB), by first day in force:

    2020-03-13  7%          COVID-era asymmetric limit
    2023-06-05  15%         phase I of the return to symmetry
    2023-09-04  symmetric   ARB equals the ARA tier
    2025-04-08  15%         after the March 2025 sell-off
    2026-10-19  7%          temporary, announced to run to 31 Dec 2026

Press coverage gave the 2023 and 2026 dates. The data confirm all five: the
second-worst daily fall among names above Rp200 sits at the limit and
changes on exactly those dates (`results/phase1/data_report.md`).

Before 28 Sep 2026 the regular-market minimum price was Rp50. From that date
it is Rp1, and names at Rp10 or below move at most Rp1 a day in either
direction. A traded price under Rp50 before that date has two sources in this
data. Most rows, rising from mid-2023 to about 75 names in 2024, look like
special-monitoring-board names trading by call auction below the regular
floor. A handful of names from 2021 on look like splits Yahoo does not
record. The plan excludes both, so these rows lose their proxy.

Some names fall about 10% on days the main rule says 7%, likely on boards
with their own limits. The bad-print check therefore never uses a lower
limit tighter than 10% (``ENVELOPE_MIN_DOWN``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TICK_BANDS = ((200.0, 1.0), (500.0, 2.0), (2000.0, 5.0), (5000.0, 10.0), (np.inf, 25.0))

ARA_TIERS = ((200.0, 0.35), (5000.0, 0.25), (np.inf, 0.20))

ARB_REGIMES = (
    ("2020-03-13", 0.07),
    ("2023-06-05", 0.15),
    ("2023-09-04", "symmetric"),
    ("2025-04-08", 0.15),
    ("2026-10-19", 0.07),
)

RP1_RULE_FROM = pd.Timestamp("2026-09-28")
MIN_PRICE_BEFORE_RP1 = 50.0     # regular-market floor before the Rp1 rule
ENVELOPE_MIN_DOWN = 0.10


def tick_size(price) -> np.ndarray:
    """Tick in rupiah for a price (array-like). Bands are lower-inclusive."""
    p = np.asarray(price, dtype=float)
    out = np.full(p.shape, np.nan)
    lower = 0.0
    for upper, tick in TICK_BANDS:
        out[(p >= lower) & (p < upper)] = tick
        lower = upper
    return out


def ara(ref) -> np.ndarray:
    """Upper limit as a fraction of the reference price."""
    r = np.asarray(ref, dtype=float)
    return np.select([r <= ARA_TIERS[0][0], r <= ARA_TIERS[1][0]],
                     [ARA_TIERS[0][1], ARA_TIERS[1][1]], ARA_TIERS[2][1])


def arb(ref, date) -> np.ndarray:
    """Lower limit in force on each date, as a positive fraction of the reference price."""
    r = np.asarray(ref, dtype=float)
    d = pd.DatetimeIndex(np.asarray(date, dtype="datetime64[ns]"))
    out = np.full(r.shape, np.nan)
    starts = [pd.Timestamp(s) for s, _ in ARB_REGIMES] + [pd.Timestamp.max]
    for (start, rule), end in zip(ARB_REGIMES, starts[1:]):
        m = np.asarray((d >= pd.Timestamp(start)) & (d < end))
        out[m] = ara(r[m]) if rule == "symmetric" else rule
    return out


def nominal_rp1(ref, date) -> np.ndarray:
    """True where the Rp1-a-day rule applies instead of a percentage."""
    d = pd.DatetimeIndex(np.asarray(date, dtype="datetime64[ns]"))
    return np.asarray(d >= RP1_RULE_FROM) & (np.asarray(ref, dtype=float) <= 10)


def limits(ref, date) -> tuple[np.ndarray, np.ndarray]:
    """(up, down) limits in force, as fractions of the reference price."""
    r = np.asarray(ref, dtype=float)
    up, down = ara(r), arb(r, date)
    rp1 = nominal_rp1(r, date)
    up = np.where(rp1, 1.0 / r, up)
    down = np.where(rp1, 1.0 / r, down)
    return up, down

import numpy as np
import pandas as pd
import pytest

from src import data, target
from tests.helpers import bars


def build(df, sessions=None):
    return target.add_targets(target.add_daily(data.prepare(df, sessions)))


def test_proxy_on_a_hand_worked_bar():
    # O=1000, H=1050, L=980, C=1020, previous close 990, no dividend.
    on = np.log(1000 / 990)
    expected = on ** 2 + 0.5 * np.log(1050 / 980) ** 2 - (2 * np.log(2) - 1) * np.log(1020 / 1000) ** 2
    got = on ** 2 + target.gk_intraday(1000.0, 1050.0, 980.0, 1020.0)
    assert np.isclose(got, expected)
    assert np.isclose(got, 0.0023295, atol=1e-6)


def test_gk_is_unbiased_on_fine_random_walk():
    rng = np.random.default_rng(1)
    sigma, days, steps = 0.02, 4000, 2000
    paths = np.cumsum(rng.normal(0, sigma / np.sqrt(steps), (days, steps)), axis=1)
    paths = np.hstack([np.zeros((days, 1)), paths])
    o, c = np.exp(paths[:, 0]), np.exp(paths[:, -1])
    h, low = np.exp(paths.max(axis=1)), np.exp(paths.min(axis=1))
    est = target.gk_intraday(o, h, low, c).mean()
    assert est == pytest.approx(sigma ** 2, rel=0.05)


def test_gk_intraday_never_negative():
    rng = np.random.default_rng(2)
    low = rng.uniform(90, 100, 1000)
    h = low + rng.uniform(0, 10, 1000)
    o, c = rng.uniform(low, h), rng.uniform(low, h)
    assert (target.gk_intraday(o, h, low, c) >= -1e-15).all()


def test_overnight_adds_dividend_back_on_ex_date():
    df = bars(4)
    df.loc[2, "dividends"] = 30.0
    p = target.add_daily(data.prepare(df))
    assert np.isclose(p.loc[2, "r_on"], np.log((p.loc[2, "open"] + 30.0) / p.loc[1, "close"]))
    assert np.isclose(p.loc[2, "r_cc"], np.log((p.loc[2, "close"] + 30.0) / p.loc[1, "close"]))


def test_split_day_overnight_is_continuous():
    df = bars(5)
    df.loc[3, "splits"] = 2.0
    p = target.add_daily(data.prepare(df))
    assert abs(p.loc[3, "r_on"]) < 0.05


def test_target_is_mean_of_next_five_days():
    p = build(bars(20))
    t = 6
    assert np.isclose(p.loc[t, "target_raw"], p.loc[t + 1:t + 5, "var_gk"].mean())
    assert p["target_raw"].iloc[-5:].isna().all()


@pytest.mark.parametrize("day", range(3, 17))
def test_target_alignment_high(day):
    """A day's high moves the target at t exactly when the day is in t+1..t+5."""
    df = bars(20)
    base = build(df)
    df2 = df.copy()
    df2.loc[day, "high"] += 50
    moved = ~np.isclose(build(df2)["target_raw"], base["target_raw"], equal_nan=True)
    expected = np.zeros(len(df), bool)
    expected[max(0, day - 5):day] = True
    expected &= base["target_raw"].notna().to_numpy()
    assert (moved == expected).all()


def test_truncation_does_not_change_known_values():
    """Values for day t computed on data cut at t equal those on the full data."""
    df = bars(40)
    full = target.add_daily(data.prepare(df))
    for t in (10, 25, 39):
        cut = target.add_daily(data.prepare(df.iloc[:t + 1]))
        cols = ["r_on", "r_cc", "var_gk", "var_floor", "stale", "locked_down", "bad_limit"]
        pd.testing.assert_frame_equal(cut.loc[[t], cols], full.loc[[t], cols])


def test_suspension_inside_window_drops_target():
    df = bars(20)
    sessions = pd.DatetimeIndex(df["date"])
    gone = df.drop(index=10).reset_index(drop=True)
    p = build(gone, sessions)
    by_date = p.set_index("date")["target_raw"]
    for d in sessions[5:10]:     # windows holding the missing day, or the day after it (no previous session)
        assert np.isnan(by_date.get(d, np.nan))
    assert not np.isnan(by_date[sessions[11]])


def test_floor_applies_to_flat_windows():
    df = bars(12)
    c = df.loc[3, "close"]
    df.loc[4:9, ["open", "high", "low", "close"]] = c
    p = build(df)
    assert p.loc[3, "floor_binds"] or p.loc[4, "floor_binds"]
    assert (p["target"].dropna() > 0).all()


def test_other_horizons():
    p1 = target.add_targets(target.add_daily(data.prepare(bars(40))), h=1)
    assert np.allclose(p1["target_raw"].iloc[1:20], p1["var_gk"].shift(-1).iloc[1:20])
    assert p1["target_yz"].isna().all()
    p22 = target.add_targets(target.add_daily(data.prepare(bars(40))), h=22)
    assert np.isclose(p22.loc[1, "target_raw"], p22["var_gk"].iloc[2:24].mean())
    assert p22["target_raw"].iloc[-22:].isna().all()

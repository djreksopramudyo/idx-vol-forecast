import numpy as np
import pandas as pd

from src import data
from tests.helpers import bars


def test_holiday_rows_are_not_sessions():
    df = bars(30, tickers=("AAA.JK", "BBB.JK", "CCC.JK"))
    holiday = df["date"] == df["date"].iloc[10]
    for k in ("open", "high", "low"):
        df.loc[holiday, k] = df.loc[holiday, "close"]
    df.loc[holiday, "volume"] = 0.0
    sessions = data.exchange_sessions(df)
    assert df["date"].iloc[10] not in sessions
    assert len(sessions) == 29


def test_split_factor_counts_only_later_splits():
    s = pd.Series([0.0, 0.0, 2.0, 0.0, 5.0, 0.0])
    t = pd.Series(["A"] * 6)
    assert data.split_factor_after(s, t).tolist() == [10.0, 10.0, 5.0, 5.0, 1.0, 1.0]


def test_traded_reference_uses_split_units():
    df = bars(6)
    df.loc[3, "splits"] = 2.0
    p = data.prepare(df)
    # Before the split the stored prices are halved, so the traded price is twice them.
    assert np.isclose(p.loc[2, "ref"], p.loc[1, "close"] * 2.0)
    # On the split day the reference is yesterday's close in post-split units.
    assert np.isclose(p.loc[3, "ref"], p.loc[2, "close"])


def test_price_groups_use_the_traded_price():
    # A name stored at Rp1,000 that later split 10-for-1 traded at Rp10,000.
    df = bars(6)
    df.loc[4, "splits"] = 10.0
    p = data.prepare(df)
    assert np.allclose(p.loc[:3, "traded_close"], p.loc[:3, "close"] * 10.0)
    assert np.allclose(p.loc[4:, "traded_close"], p.loc[4:, "close"])
    scale = pd.Series({pd.Interval(5000, np.inf): 2.0, pd.Interval(500, 2000): 1.0})
    from src.models import garch
    f = garch.apply_scale(p, pd.Series(1.0, index=p.index), scale.rename_axis(None))
    assert (f.loc[:3] == 2.0).all() and (f.loc[4:] == 1.0).all()


def test_bar_checks():
    df = bars(5)
    df.loc[2, "high"] = df.loc[2, ["open", "close"]].max() - 5
    df.loc[3, "low"] = 0.0
    p = data.prepare(df)
    assert p["bad_bar"].tolist() == [False, False, True, True, False]


def test_impossible_move_is_a_bad_print_but_a_limit_move_is_not():
    df = bars(5, start="2025-06-02")          # lower limit 15%, upper 25% at Rp1,000
    pc = df.loc[1, "close"]
    df.loc[2, ["open", "high", "low", "close"]] = [pc * 0.86, pc * 0.86, pc * 0.85, pc * 0.85]
    pc2 = df.loc[2, "close"]
    df.loc[3, ["open", "high", "low", "close"]] = [pc2, pc2, pc2 * 0.60, pc2 * 0.62]
    p = data.prepare(df)
    assert not p.loc[2, "bad_limit"] and p.loc[2, "locked_down"]
    assert p.loc[3, "bad_limit"]


def test_price_under_old_floor_is_flagged_only_before_rp1_rule():
    df = bars(4, price=100.0, start="2026-09-23")       # Wed..Mon, Rp1 rule starts Mon 28 Sep
    for k in ("open", "high", "low", "close"):
        df[k] = 3.0
    p = data.prepare(df)
    assert p["under_rp50"].tolist() == [True, True, True, False]


def test_stale_and_gap_flags():
    df = bars(6)
    c = df.loc[2, "close"]
    df.loc[3, ["open", "high", "low", "close"]] = c
    df = df.drop(index=5).reset_index(drop=True)
    sessions = pd.DatetimeIndex(bars(6)["date"])
    df = df[df["date"] != sessions[4]].reset_index(drop=True)
    p = data.prepare(df, sessions)
    assert p.loc[3, "stale"] and p.loc[3, "flat"]
    assert p["prev_gap"].tolist() == [True, False, False, False]


def test_eligible_uses_only_the_window():
    df = bars(200, tickers=("LIQ.JK", "THIN.JK"))
    thin = df["ticker"] == "THIN.JK"
    late = df["date"] > df["date"].iloc[150]
    for k in ("open", "high", "low", "close"):
        df.loc[thin & late, k] = 500.0
    p = data.prepare(df)
    early = data.eligible(p, df["date"].min(), df["date"].iloc[140], min_median_turnover=0, min_days=100)
    assert list(early) == ["LIQ.JK", "THIN.JK"]
    later = data.eligible(p, df["date"].iloc[60], df["date"].max(), min_median_turnover=0, min_days=100)
    assert list(later) == ["LIQ.JK"]

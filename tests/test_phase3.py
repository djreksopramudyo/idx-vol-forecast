import numpy as np
import pandas as pd

from src import data, evaluate, features, target
from src.models import ml
from tests.helpers import bars


def ml_panel(df):
    p = target.add_targets(target.add_daily(data.prepare(df)))
    sessions = pd.DatetimeIndex(sorted(df["date"].unique()))
    return features.add_ml_features(features.add_features(p), sessions)


def test_ml_features_do_not_change_when_the_future_is_cut():
    df = bars(80, tickers=("AAA.JK", "BBB.JK"))
    full = ml_panel(df).set_index(["ticker", "date"])
    cols = ["ret_d", "sign_d", "dlog_turn", "dow"]
    for t in (40, 79):
        cut_dates = df["date"].drop_duplicates().iloc[:t + 1]
        cut = ml_panel(df[df["date"].isin(cut_dates)]).set_index(["ticker", "date"])
        last = cut_dates.iloc[-1]
        pd.testing.assert_frame_equal(cut.xs(last, level="date")[cols],
                                      full.xs(last, level="date")[cols])


def test_calendar_days_count_holidays_ahead():
    df = bars(20)
    sessions = pd.DatetimeIndex(df["date"]).delete(12)       # a holiday on session 12
    p = features.add_ml_features(
        features.add_features(target.add_targets(target.add_daily(data.prepare(df[df["date"].isin(sessions)], sessions)))),
        sessions)
    by = p.set_index("date")["cal_days"]
    assert by[sessions[0]] == 7                     # Mon -> next Mon, no holiday
    assert by[sessions[9]] == 8                     # window crosses the holiday


def test_validation_block_has_the_gap():
    sess = pd.Series(np.repeat(np.arange(500), 3))
    inner, val = ml.validation_split(sess)
    assert sess[val].min() - sess[inner].max() == ml.GAP
    assert abs(val.mean() - ml.VAL_SHARE) < 0.01


def test_log_and_gamma_models_recover_a_known_signal():
    rng = np.random.default_rng(0)
    n = 6000
    df = pd.DataFrame({
        "rv_d": np.exp(rng.normal(-8, 0.6, n)), "rv_w": np.exp(rng.normal(-8, 0.4, n)),
        "rv_m": np.exp(rng.normal(-8, 0.3, n)), "neg_d": -np.abs(rng.normal(0, .01, n)),
        "neg_w": -np.abs(rng.normal(0, .005, n)), "neg_m": -np.abs(rng.normal(0, .002, n)),
        "ret_d": rng.normal(0, .02, n), "dlog_turn": rng.normal(0, .5, n),
        "mkt_d": np.exp(rng.normal(-8, .2, n)), "mkt_w": np.exp(rng.normal(-8, .1, n)),
        "tick_rel": rng.uniform(.001, .01, n), "cal_days": 7.0, "dow": rng.integers(0, 5, n),
        "sess": np.repeat(np.arange(n // 10), 10), "var_floor": 1e-9,
    })
    df["sign_d"] = np.sign(df["ret_d"])
    mean = np.exp(-0.5 + 0.5 * np.log(df["rv_w"]) + 0.4 * np.log(df["rv_m"]))
    df["target"] = mean * rng.gamma(4, 0.25, n)          # mean-one multiplicative noise
    train, test = df.iloc[:5000], df.iloc[5000:]
    truth = mean.iloc[5000:]
    oracle = evaluate.qlike(test["target"], truth).mean()
    for spec in ml.SPECS:
        f, info = ml.fit_and_forecast(spec, train, test)
        assert (f > 0).all()
        assert evaluate.qlike(test["target"], f).mean() < oracle * 1.05, spec.name
        assert 0.85 < f.mean() / truth.mean() < 1.15, spec.name

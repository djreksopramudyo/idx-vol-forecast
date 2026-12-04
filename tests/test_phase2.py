import numpy as np
import pandas as pd
import pytest

from src import data, evaluate, features, target
from src.models import baselines, garch, har
from tests.helpers import bars


def panel_with_features(df):
    p = target.add_targets(target.add_daily(data.prepare(df)))
    return features.add_features(p)


# --- folds -------------------------------------------------------------

def test_folds_leave_five_sessions_and_no_label_overlap():
    sessions = pd.bdate_range("2021-01-04", "2026-12-02")
    folds = evaluate.make_folds(sessions, "2023-01-01")
    assert len(folds) == 8
    for f in folds:
        assert f.test_first - f.train_last == 6            # five sessions in between
        assert f.train_last + evaluate.HORIZON < f.test_first   # last label ends before the test
        assert sessions[f.test_first] >= pd.Timestamp("2023-01-01")
    for a, b in zip(folds, folds[1:]):
        assert b.test_first == a.test_last + 1               # test blocks tile without gaps
    assert folds[-1].test_last == len(sessions) - 1 - evaluate.HORIZON


# --- losses and tests --------------------------------------------------

def test_qlike_is_half_the_gamma_deviance():
    rng = np.random.default_rng(0)
    y, h = rng.gamma(2, 1e-4, 1000), rng.gamma(2, 1e-4, 1000)
    gamma_dev = 2 * (np.log(h / y) + y / h - 1)
    assert np.allclose(evaluate.qlike(y, h), gamma_dev / 2)
    assert evaluate.qlike(1e-4, 1e-4) == 0.0


def test_dm_on_identical_losses_and_on_a_clear_winner():
    rng = np.random.default_rng(1)
    noise = pd.Series(rng.normal(0, 1, 800))
    r = evaluate.diebold_mariano(noise)
    assert r["p_value"] > 0.01 and r["nw_lags"] >= 5
    better = evaluate.diebold_mariano(noise - 0.5)
    assert better["dm_stat"] < -5 and better["p_value"] < 1e-6


def test_newey_west_matches_plain_variance_without_lags():
    x = np.random.default_rng(2).normal(size=500)
    assert np.isclose(evaluate.newey_west_var(x, 0), np.var(x))


def test_holm_adjustment():
    p = pd.Series({"a": 0.01, "b": 0.04, "c": 0.03})
    adj = evaluate.holm(p)
    assert np.allclose(adj[["a", "c", "b"]], [0.03, 0.06, 0.06])


# --- features ------------------------------------------------------------

def test_features_do_not_change_when_the_future_is_cut():
    df = bars(80, tickers=("AAA.JK", "BBB.JK"))
    full = panel_with_features(df).set_index(["ticker", "date"])
    cols = ["rv_d", "rv_w", "rv_m", "neg_d", "neg_w", "neg_m", "mkt_d", "mkt_w"]
    for t in (30, 55, 79):
        cut_dates = df["date"].drop_duplicates().iloc[:t + 1]
        cut = panel_with_features(df[df["date"].isin(cut_dates)]).set_index(["ticker", "date"])
        last = cut_dates.iloc[-1]
        pd.testing.assert_frame_equal(cut.xs(last, level="date")[cols],
                                      full.xs(last, level="date")[cols])


def test_ewma_is_causal_and_starts_from_the_proxy():
    df = bars(40)
    p = baselines.add_ewma(panel_with_features(df), grid=(0.9,))
    q = baselines.add_ewma(panel_with_features(df.iloc[:25]), grid=(0.9,))
    assert np.allclose(p.loc[:24, "ewma_0.90"], q["ewma_0.90"], equal_nan=True)


# --- HAR ---------------------------------------------------------------

def test_pooled_har_recovers_log_linear_coefficients():
    rng = np.random.default_rng(3)
    n = 5000
    x = pd.DataFrame({c: np.exp(rng.normal(-8, 0.5, n)) for c in features.HAR_COLS})
    eps = rng.normal(0, 0.3, n)
    logy = -1.0 + 0.2 * np.log(x["rv_d"]) + 0.3 * np.log(x["rv_w"]) + 0.4 * np.log(x["rv_m"]) + eps
    train = x.assign(target=np.exp(logy), ticker="A")
    beta, smear = har._fit(features.har_design(train), np.log(train["target"]))
    assert np.allclose(beta[1:], [0.2, 0.3, 0.4], atol=0.03)
    assert beta[0] == pytest.approx(-1.0, abs=0.25)   # regressors sit near -8, so the intercept is noisy
    assert smear == pytest.approx(np.exp(0.3 ** 2 / 2), rel=0.02)   # lognormal mean correction


# --- GARCH -------------------------------------------------------------

def test_garch_forecast_ignores_future_returns():
    rng = np.random.default_rng(4)
    n = 700
    r, s2 = np.zeros(n), 4.0                         # simulate GARCH(1,1) in percent
    for i in range(n):
        r[i] = np.sqrt(s2) * rng.standard_t(6) / np.sqrt(1.5)
        s2 = 0.2 + 0.1 * r[i] ** 2 + 0.85 * s2
    r /= 100
    dates = pd.bdate_range("2022-01-03", periods=n).to_numpy()
    d1, v1, s1 = garch.fit_forecast(dates, r, 500, gjr=False)
    r2 = r.copy()
    r2[650:] *= 5                                    # change only the future
    d2, v2, s2 = garch.fit_forecast(dates, r2, 500, gjr=False)
    assert s1 == s2 == "t"
    assert np.allclose(v1[:150], v2[:150])           # origins up to row 649 are unchanged
    assert not np.allclose(v1[150:], v2[150:])
    assert 0.5 * 0.02 ** 2 < np.median(v1) < 3 * 0.02 ** 2


def test_level_scale_by_price_bucket():
    train = pd.DataFrame({"traded_close": [50, 50, 3000, 3000], "var_gk": [2.0, 4.0, 1.0, 1.0],
                          "var_cc": [1.0, 1.0, 1.0, 1.0]})
    s = garch.level_scale(train)
    assert s.iloc[0] == pytest.approx(3.0) and s.iloc[-1] == pytest.approx(1.0)

"""No look-ahead in the cross-sectional pipeline."""

import numpy as np
import pandas as pd
import pytest

from scripts.evaluate_cross_section import CONTEXT, build, folds


def _market(days=400):
    rng = np.random.default_rng(0)
    names = sorted({t for t, _ in CONTEXT} | {"AAA", "BBB"})
    index = pd.bdate_range("2012-01-02", periods=days)
    close = pd.DataFrame(100 * np.exp(rng.normal(0, 0.01, (days, len(names))).cumsum(0)),
                         index=index, columns=names)
    volume = pd.DataFrame(rng.uniform(1e5, 1e6, (days, len(names))),
                          index=index, columns=names)
    return close, volume


def test_features_ignore_the_future():
    close, volume = _market()
    X, y, _ = build(close, volume, horizon=5, context=True)
    later = close.copy()
    later.iloc[300:] *= np.random.default_rng(1).uniform(0.5, 2.0, later.iloc[300:].shape)
    X2, y2, _ = build(later, volume, horizon=5, context=True)
    np.testing.assert_array_equal(X[:300], X2[:300])
    # targets change only where their window reaches day 300
    np.testing.assert_array_equal(y[:295], y2[:295])
    assert not np.allclose(y[296], y2[296])


@pytest.mark.parametrize("horizon", [5, 20])
def test_training_targets_stop_before_the_test_period(horizon):
    dates = pd.bdate_range("2008-01-01", "2020-12-31")
    for train_end, test in folds(dates, horizon):
        # last training row is train_end - 1; its target ends horizon days later
        assert train_end - 1 + horizon < test.start


def test_portfolio_is_neutral_and_delay_shifts_it():
    from scripts.report_cross_section import portfolio, weights

    scores = np.random.default_rng(0).standard_normal((50, 6))
    w = weights(scores, horizon=1)
    np.testing.assert_allclose(w.sum(1), 0, atol=1e-12)
    np.testing.assert_allclose(np.abs(w).sum(1), 1)
    returns = np.random.default_rng(1).normal(0, 0.01, (50, 6))
    late = portfolio(w, returns, cost_bp=0, delay=1)
    np.testing.assert_allclose(late[1:], (w[:-1] * returns[1:]).sum(1))
    assert late[0] == 0

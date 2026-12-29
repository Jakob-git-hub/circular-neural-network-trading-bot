"""The rule-based portfolio must only use past prices."""

import numpy as np
import pandas as pd
import pytest

from scripts.improved_portfolio import portfolio


def _prices(seed=0, days=700):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2000-01-03", periods=days)
    close = pd.DataFrame(100 * np.exp(rng.normal(0.0003, 0.01, (days, 4)).cumsum(0)),
                         index=index, columns=list("ABCD"))
    close.iloc[:300, 3] = np.nan            # listed later than the others
    return close, pd.Series(0.0001, index=index)


@pytest.mark.parametrize("trend,voltgt", [(False, False), (True, True)])
def test_no_look_ahead(trend, voltgt):
    close, cash = _prices()
    r, w = portfolio(close, cash, trend, voltgt)
    changed = close.copy()
    changed.iloc[500:] *= np.random.default_rng(1).uniform(0.5, 1.5, changed.iloc[500:].shape)
    r2, w2 = portfolio(changed, cash, trend, voltgt)
    pd.testing.assert_frame_equal(w.iloc[:500], w2.iloc[:500])
    pd.testing.assert_series_equal(r.iloc[:500], r2.iloc[:500])
    assert (w.iloc[:500]["D"] == 0).all() or w["D"].iloc[:550].eq(0).any()
    assert w.sum(axis=1).max() <= (2.0 + 1e-9 if voltgt else 40)


def test_late_listing_waits_for_a_year_of_history():
    close, cash = _prices()
    _, w = portfolio(close, cash, False, False)
    assert (w["D"].iloc[:552] == 0).all() and w["D"].iloc[-1] > 0

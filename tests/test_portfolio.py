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
    assert (w.iloc[:500]["D"] == 0).all()     # not yet a year of history
    assert w.sum(axis=1).max() <= (2.0 + 1e-9 if voltgt else 40)


def test_late_listing_waits_for_a_year_of_history():
    close, cash = _prices()
    _, w = portfolio(close, cash, False, False)
    assert (w["D"].iloc[:552] == 0).all() and w["D"].iloc[-1] > 0


def test_classes_get_equal_risk_and_blend_scales_holdings():
    close, cash = _prices()
    classes = {"A": "x", "B": "x", "C": "x", "D": "y"}
    _, w = portfolio(close, cash, False, False, classes)
    vol = close.pct_change(fill_method=None).ewm(span=60, min_periods=60).std() * np.sqrt(252)
    risk = (w * vol).iloc[-1]
    assert risk["D"] == pytest.approx(risk[["A", "B", "C"]].sum())
    _, full = portfolio(close, cash, False, False)
    _, blend = portfolio(close, cash, (21, 63, 252), False)
    share = (blend / full.where(full > 0)).iloc[-1]
    assert all(np.isclose(3 * share, np.round(3 * share)))


def test_monthly_weights_change_only_after_month_end():
    from scripts.simple_portfolio import monthly

    close, cash = _prices()
    w = portfolio(close, cash, True, False)[1]
    m = monthly(w)
    changed = m.diff().abs().sum(axis=1) > 0
    for day in m.index[changed]:
        i = m.index.get_loc(day)
        assert i == len(m) - 1 or m.index[i + 1].month != day.month
        pd.testing.assert_series_equal(m.loc[day], w.loc[day])

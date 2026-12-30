"""The paper-trading log must not score days that were already known."""

import numpy as np
import pandas as pd
import pytest

from scripts.paper_trade import finished_days, make_entry, score


def _market(days=400):
    index = pd.bdate_range("2025-01-01", periods=days)
    rng = np.random.default_rng(0)
    close = pd.DataFrame(100 * np.exp(rng.normal(0.001, 0.01, (days, 3)).cumsum(0)),
                         index=index, columns=["SPY", "A", "B"])
    return close, pd.Series(0.0, index=index)


def test_today_is_dropped_and_gaps_are_refused():
    close, _ = _market()
    assert finished_days(close, close.index[-1]).index[-1] == close.index[-2]
    close.iloc[-2, 1] = np.nan
    with pytest.raises(SystemExit):
        finished_days(close, close.index[-1])


def test_only_days_after_the_record_count():
    close, cash = _market()
    entry = make_entry(close.iloc[:300], cash.iloc[:300], close.index[304])
    assert entry["data_through"] == str(close.index[299].date())
    returns = score([entry], close, cash)
    assert returns.index[0] == close.index[305]     # not 300..304, already known
    changed = close.copy()
    changed.iloc[:304] *= 1.1
    pd.testing.assert_frame_equal(score([entry], changed, cash), returns)

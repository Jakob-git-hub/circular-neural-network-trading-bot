"""Short-horizon rules must trade only on prices already known."""

import numpy as np
import pandas as pd

from scripts.fast_strategies import intraday, reversal


def test_reversal_uses_the_previous_day_only():
    close = pd.DataFrame({"A": [10, 11, 11, 11.0], "B": [10, 9, 9.9, 9.9]},
                         index=pd.bdate_range("2020-01-01", periods=4))
    gross, traded = reversal(close)
    assert gross.iloc[1] == 0                        # nothing known to act on
    assert np.isclose(gross.iloc[2], 0.5 * 0.1)      # short A (flat), long B (+10%)
    assert traded.iloc[2] == 1.0


def test_intraday_holds_the_sign_of_the_first_hour():
    times = pd.DatetimeIndex(
        ["2024-01-02 09:30", "2024-01-02 15:30", "2024-01-03 09:30", "2024-01-03 15:30"]
    ).tz_localize("America/New_York")
    bars = pd.DataFrame({"Open": [100, 100, 101, 102.0], "Close": [100, 100, 99, 100.98]},
                        index=times)
    gross, traded = intraday(bars)
    assert len(gross) == 1                           # first day has no prior close
    assert np.isclose(gross.iloc[0], +0.01)          # fell by 10:30, so short into -1%
    assert traded.iloc[0] == 2.0


def test_liquid_universe_comes_from_the_year_before():
    from scripts.fast_executable import liquid_mask

    index = pd.to_datetime(["2020-06-01", "2021-06-01", "2022-06-01"])
    close = pd.DataFrame(1.0, index=index, columns=["A", "B"])
    volume = pd.DataFrame({"A": [9, 1, 1], "B": [1, 9, 9]}, index=index)
    mask = liquid_mask(close, volume, top=1)
    assert not mask.iloc[0].any()                    # no earlier year
    assert mask.iloc[1].tolist() == [True, False]
    assert mask.iloc[2].tolist() == [False, True]


def test_reversal_changes_ignore_the_future():
    from scripts.reversal_improvements import book

    index = pd.bdate_range("2019-01-01", periods=400)
    rng = np.random.default_rng(0)
    daily = pd.DataFrame(rng.normal(0, 0.01, (400, 4)), index=index, columns=list("ABCD"))
    vix = pd.Series(rng.uniform(10, 40, 400), index=index)
    mask = daily.notna()
    later, vix2 = daily.copy(), vix.copy()
    later.iloc[300:] *= -3
    vix2.iloc[300:] *= 3
    a, b = book(daily, mask, True, vix), book(later, mask, True, vix2)
    pd.testing.assert_frame_equal(a.iloc[:300], b.iloc[:300])
    assert a.abs().sum(axis=1).max() <= 2.0 + 1e-9

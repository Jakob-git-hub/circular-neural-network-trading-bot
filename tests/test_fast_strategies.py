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

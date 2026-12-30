"""The Massive downloader, without the network."""

import pandas as pd
import pytest

from scripts.fetch_massive import BASE, bars, get_json


def test_bars_follow_pages_and_use_new_york_time():
    bar = lambda t, c: {"t": t, "o": 1, "h": 2, "l": 0.5, "c": c, "v": 10}
    pages = [{"results": [bar(1704205800000, 1.0)], "next_url": BASE + "/next"},
             {"results": [bar(1704209400000, 2.0)]}]
    seen = []
    frame = bars("SPY", "hour", "2024-01-02", "2024-01-02",
                 fetch=lambda url: seen.append(url) or pages[len(seen) - 1])
    assert frame["close"].tolist() == [1.0, 2.0] and seen[1] == BASE + "/next"
    assert str(frame.index[0]) == "2024-01-02 09:30:00-05:00"


def test_key_only_goes_to_massive():
    with pytest.raises(ValueError):
        get_json("https://api.massive.com.example.org/v2")


def test_reversal_fills_at_the_close_and_earns_the_next_day():
    import pandas as pd
    from scripts.massive_reversal import evaluate

    days = pd.bdate_range("2026-01-05", periods=3)
    close = pd.DataFrame({"A": [100, 100, 110.0], "B": [100, 100, 100.0]}, index=days)
    at_1530 = pd.DataFrame({"A": [100, 99, 110.0], "B": [100, 101, 100.0]}, index=days)
    gross, traded = evaluate(close, at_1530, close.notna())
    assert gross.tolist() == pytest.approx([0.0, 0.05])   # bought A on day 2
    assert traded.tolist() == pytest.approx([0.0, 1.0])


def test_daily_bars_are_dated_by_session():
    bar = lambda stamp: {"t": int(pd.Timestamp(stamp).timestamp() * 1000),
                         "o": 1, "h": 1, "l": 1, "c": 1, "v": 1}
    stamps = ["2026-12-04T05:00Z", "2026-12-07T02:00Z"]     # Friday, then Monday
    frame = bars("SPY", "day", "a", "b", fetch=lambda url: {"results": [bar(s) for s in stamps]})
    assert [str(d.date()) for d in frame.index] == ["2026-12-04", "2026-12-07"]


def test_signal_uses_the_price_basis_of_the_1530_price():
    from scripts.massive_reversal import evaluate

    days = pd.bdate_range("2026-01-05", periods=3)
    raw = pd.DataFrame({"A": [100, 100, 100.0], "B": [100, 100, 100.0]}, index=days)
    adjusted = raw * [0.95, 1.0]                      # A has paid dividends since
    at_1530 = pd.DataFrame({"A": [100, 99, 100.0], "B": [100, 101, 100.0]}, index=days)
    _, traded = evaluate(adjusted, at_1530, raw.notna(), prior=raw)
    assert traded.tolist() == pytest.approx([0.0, 1.0])     # only B and A on day 2
    move = at_1530 / adjusted.shift(1) - 1            # the mistake: A looks up 4%
    assert move["A"].iloc[1] > move["B"].iloc[1]

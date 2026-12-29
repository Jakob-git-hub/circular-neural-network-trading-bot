"""The Massive downloader, without the network."""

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

"""The spread measurement, without the network."""

import numpy as np
import pytest

from scripts.alpaca_spreads import get_json, half_spread_bp, window_quotes


def test_half_spread_ignores_broken_quotes():
    quotes = [{"bp": 99.99, "ap": 100.01}, {"bp": 0, "ap": 100}, {"bp": 101, "ap": 100}]
    assert half_spread_bp(quotes) == pytest.approx(1.0)
    assert np.isnan(half_spread_bp([]))


def test_window_is_one_new_york_minute_and_keys_stay_with_alpaca():
    seen = []
    window_quotes("SPY", "2026-07-01", 15, 30, fetch=lambda url: seen.append(url) or {})
    assert "start=2026-07-01T15%3A30%3A00-04%3A00" in seen[0] and "feed=sip" in seen[0]
    with pytest.raises(ValueError):
        get_json("https://data.alpaca.markets.example.org/v2")

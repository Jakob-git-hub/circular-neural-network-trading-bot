"""The spread measurement, without the network."""

import numpy as np
import pandas as pd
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


def test_bars_follow_pages_and_line_up_by_session():
    from scripts.alpaca_reversal import all_bars, tables

    pages = [{"bars": {"SPY": [{"t": "2026-07-01T04:00:00Z", "o": 1, "c": 2}]},
              "next_page_token": "x"},
             {"bars": {"SPY": [{"t": "2026-07-02T04:00:00Z", "o": 2, "c": 3}]}}]
    seen = []
    daily = all_bars(["SPY"], "1Day", "a", "b",
                     fetch=lambda url: seen.append(url) or pages[len(seen) - 1])
    assert "page_token=x" in seen[1]
    half = pd.DataFrame({"ticker": "SPY", "open": [5.0, 6.0], "close": [0, 0],
                         "time": ["2026-07-01T19:30:00Z", "2026-07-02T20:00:00Z"]})
    close, at = tables(daily, half)
    assert close["SPY"].tolist() == [2, 3] and at["SPY"].tolist() == [5.0]
    assert at.index[0] == close.index[0]


def test_spread_cost_charges_each_etf_its_own_spread():
    from scripts.alpaca_reversal import spread_cost

    days = pd.bdate_range("2026-01-05", periods=3)
    w = pd.DataFrame({"A": [0.5, -0.5, 0], "B": [-0.5, 0.5, 0]}, index=days)
    spreads = pd.DataFrame({"year": 2026, "ticker": ["A", "B"], "window": "15:59",
                            "bp": [1.0, 3.0]})
    cost = spread_cost(w, spreads)
    assert cost.iloc[1] == pytest.approx((0.5 * 1 + 0.5 * 3) * 1e-4)    # open
    assert cost.iloc[2] == pytest.approx((1.0 * 1 + 1.0 * 3) * 1e-4)    # flip

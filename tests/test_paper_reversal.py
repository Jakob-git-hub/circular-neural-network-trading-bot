"""The daily paper run must only record decisions it could have made in time."""

from datetime import datetime

import pandas as pd
import pytest

from scripts.paper_reversal import NY, in_window, make_record, score, universe


def test_only_logs_between_1530_and_1550_on_weekdays():
    at = lambda day, h, m: datetime(2027, 1, day, h, m, tzinfo=NY)
    assert in_window(at(5, 15, 31))
    assert not in_window(at(5, 15, 29)) and not in_window(at(5, 16, 0))
    assert not in_window(at(9, 15, 35))            # Saturday


def test_record_buys_losers_and_refuses_missing_prices():
    names = list("ABCDE")
    prior = pd.Series(100.0, index=names)
    now = datetime(2027, 1, 5, 15, 31, tzinfo=NY)
    r = make_record(now, prior, pd.Series([99, 101, 100, 100, 100.0], index=names))
    assert r["weights"] == {"A": 0.5, "B": -0.5}
    with pytest.raises(SystemExit):
        make_record(now, prior, pd.Series([99.0], index=["A"]))


def test_universe_uses_last_year_volume():
    index = pd.to_datetime([f"2026-03-{d:02d}" for d in range(2, 7)])
    names = [f"T{i:02d}" for i in range(40)]
    close = pd.DataFrame(10.0, index=index, columns=names)
    volume = pd.DataFrame([range(40)] * 5, index=index, columns=names)
    assert universe(close, volume, 2027) == names[10:]


def test_scoring_uses_the_next_close_and_charges_exits():
    days = pd.to_datetime(["2027-01-04", "2027-01-05", "2027-01-06", "2027-01-07"])
    close = pd.DataFrame({"A": [100, 100, 110, 99.0], "B": [100, 100, 100, 100.0]}, index=days)
    book = {"A": 0.5, "B": -0.5}
    one = score([{"date": "2027-01-05", "weights": book}], close)
    assert one.loc[days[1], "gross"] == pytest.approx(0.05)
    assert one.loc[days[1], "traded"] == 2.0          # in and out
    two = score([{"date": d, "weights": book} for d in ("2027-01-05", "2027-01-06")], close)
    assert two["traded"].tolist() == [1.0, 1.0]       # held over, then closed
    assert score([{"date": "2027-01-07", "weights": book}], close).empty


def test_vix_sizing_uses_the_previous_day():
    from scripts.paper_reversal import scaled, vix_scale

    index = pd.bdate_range("2026-01-01", periods=200)
    vix = pd.Series(20.0, index=index)
    vix.iloc[-2], vix.iloc[-1] = 30.0, 80.0
    scale = vix_scale(vix)
    assert scale.iloc[-1] == pytest.approx(1.5)        # today's 80 is not used
    record = {"date": str(index[-1].date()), "weights": {"A": 0.5}}
    assert scaled([record], scale)[0]["weights"] == {"A": 0.75}
    assert record["weights"] == {"A": 0.5}             # the log is left as it was

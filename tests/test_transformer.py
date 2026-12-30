"""The transformer's inputs must be knowable at 15:30."""

import numpy as np
import pandas as pd

from scripts.transformer import SEQ, make_features, samples, summarise_day, windows


def _data(seed=0, days=320):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2016-01-04", periods=days)
    close = pd.DataFrame(100 * np.exp(rng.normal(0, 0.01, (days, 3)).cumsum(0)),
                         index, ["SPY", "A", "B"])
    near = lambda s: close * (1 + rng.normal(0, s, close.shape))
    d = {"close": close, "open": near(0.004), "p10": near(0.003), "p15": near(0.002),
         "p1530": near(0.002), "volume": close * 0 + 1000.0, "day_volume": close * 0 + 1200.0}
    d["high"], d["low"] = d["p1530"] * 1.01, d["p1530"] * 0.99
    return d


def test_features_ignore_todays_close_and_the_future():
    d = _data()
    changed = {k: v.copy() for k, v in d.items()}
    changed["close"].iloc[300:] *= 1.07                 # today's close and later
    for k in ("open", "p10", "p15", "p1530", "high", "low", "volume"):
        changed[k].iloc[301:] *= 1.05
    a, names, ya, _ = make_features(d)
    b, _, yb, _ = make_features(changed)
    np.testing.assert_array_equal(a[:301], b[:301])
    assert not np.allclose(ya[299], yb[299])            # the target does look ahead
    assert len(names) == a.shape[2]


def test_windows_end_on_the_sample_day():
    x = np.arange(100, dtype=np.float32).reshape(50, 2, 1)
    w = windows(x, np.array([[30, 1]]))
    assert w.shape == (1, SEQ, 1) and w[0, -1, 0] == x[30, 1, 0]
    dates = pd.bdate_range("2016-01-04", periods=50)
    pairs = samples(np.ones((50, 2), bool), np.ones((50, 2)), dates, 2016, 2016)
    assert pairs[:, 0].min() == SEQ - 1


def test_day_summary_stops_at_1530():
    times = ["2026-07-01T13:30Z", "2026-07-01T19:00Z", "2026-07-01T19:30Z"]
    half = pd.DataFrame({"ticker": "SPY", "time": times, "o": [1, 5, 6.0], "h": [2, 7, 99.0],
                         "l": [1, 4, 0.1], "c": [2, 6, 50.0], "v": [10, 20, 1000.0]})
    row = summarise_day(half).iloc[0]
    assert (row["open"], row["p15"], row["p1530"]) == (1, 5, 6)
    assert (row["high"], row["low"], row["volume"]) == (7, 1, 30)


def test_extra_indicators_and_joined_groups_ignore_the_future():
    from scripts.transformer_big import join

    etfs = _data(0)
    stocks = {k: v.rename(columns={"SPY": "X", "A": "Y", "B": "Z"}) for k, v in _data(1).items()}
    later = [{k: v.copy() for k, v in g.items()} for g in (etfs, stocks)]
    for g in later:
        g["close"].iloc[300:] *= 1.07
        g["day_volume"].iloc[300:] *= 3
        for k in ("open", "p10", "p15", "p1530", "high", "low", "volume"):
            g[k].iloc[301:] *= 1.05
    a, names, _, _, n_etf, _ = join(etfs, stocks)
    b = join(*later)[0]
    np.testing.assert_array_equal(a[:301], b[:301])
    assert n_etf == 3 and a.shape[1:] == (6, len(names))


def test_cash_like_funds_have_no_target():
    d = _data()
    calm = pd.Series(100 * 1.0001 ** np.arange(len(d["close"])), d["close"].index)
    d["close"]["B"] = calm
    y, valid = make_features(d)[2:]
    assert np.isnan(y[-10, 2]) and np.isfinite(y[-10, :2]).all() and valid[-10, 2]

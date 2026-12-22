"""Tests for the expanded FeatureBuilder in nn_trading/features.py."""

import numpy as np

from nn_trading.features import FeatureBuilder


def _row(rng, t, close_prev):
    ret = rng.normal(0, 0.01)
    close = close_prev * (1 + ret)
    spread = close * rng.uniform(0.001, 0.005)
    return {
        "open": close_prev,
        "high": close + spread,
        "low": close - spread,
        "close": close,
        "volume": rng.uniform(100, 1000),
    }


def test_shape_and_n_features():
    fb = FeatureBuilder()
    assert fb.n_features == 22
    rng = np.random.default_rng(0)
    close = 100.0
    for _ in range(60):
        row = _row(rng, 0, close)
        close = row["close"]
        x = fb.update(row)
        assert x.shape == (fb.n_features,)
        assert np.all(np.isfinite(x))


def test_first_bar_finite():
    fb = FeatureBuilder()
    x = fb.update({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 500.0})
    assert x.shape == (fb.n_features,)
    assert np.all(np.isfinite(x))


def test_deterministic():
    rng = np.random.default_rng(1)
    close = 100.0
    rows = []
    for _ in range(80):
        row = _row(rng, 0, close)
        close = row["close"]
        rows.append(row)

    # Same stream fed to two independent builders must match.
    fb_a, fb_b = FeatureBuilder(), FeatureBuilder()
    outs_a = [fb_a.update(r) for r in rows]
    outs_b = [fb_b.update(r) for r in rows]
    for a, b in zip(outs_a, outs_b):
        assert np.array_equal(a, b)


def test_long_stream_stable():
    fb = FeatureBuilder()
    rng = np.random.default_rng(2)
    close = 100.0
    for _ in range(200):
        row = _row(rng, 0, close)
        close = row["close"]
        x = fb.update(row)
        assert x.shape == (fb.n_features,)
        assert np.all(np.isfinite(x))


def test_custom_config_changes_n_features():
    fb = FeatureBuilder(ret_horizons=(1, 5), vol_windows=(10,))
    expected = 2 + 1 + 1 + 3 + 2 + 1 + 2 + 3 + 1 + 1
    assert fb.n_features == expected


if __name__ == "__main__":
    test_shape_and_n_features()
    test_first_bar_finite()
    test_deterministic()
    test_zscore_normalized_over_history()
    test_custom_config_changes_n_features()
    print("tests/test_features.py: all passed")

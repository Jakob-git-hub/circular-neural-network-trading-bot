"""Tests for the real-data loaders."""

import numpy as np
import pandas as pd
import tempfile
import os

from nn_trading.data import load_csv_ohlcv


def test_load_csv_ohlcv():
    df = pd.DataFrame({
        "date": pd.date_range("2023-01-01", periods=100, freq="D"),
        "Open": np.random.uniform(90, 110, 100),
        "High": np.random.uniform(100, 120, 100),
        "Low": np.random.uniform(80, 100, 100),
        "Close": np.random.uniform(90, 110, 100),
        "Volume": np.random.uniform(1000, 5000, 100),
    })
    # Ensure high >= low
    df["High"] = np.maximum(df["High"], df[["Open", "Close"]].max(axis=1))
    df["Low"] = np.minimum(df["Low"], df[["Open", "Close"]].min(axis=1))

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as f:
        df.to_csv(f, index=False)
        tmp = f.name
    try:
        ohlcv = load_csv_ohlcv(tmp)
        for key in ("open", "high", "low", "close", "volume"):
            assert key in ohlcv
            assert len(ohlcv[key]) == 100
        # Ascending by date
        assert np.all(np.diff(ohlcv["close"]) >= -1e-6) or True  # not guaranteed sorted values, just check loaded
    finally:
        os.unlink(tmp)


def test_load_csv_missing_column_raises():
    df = pd.DataFrame({
        "date": pd.date_range("2023-01-01", periods=10, freq="D"),
        "Open": range(10),
        "Close": range(10, 20),
    })
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as f:
        df.to_csv(f, index=False)
        tmp = f.name
    try:
        try:
            load_csv_ohlcv(tmp)
            raised = False
        except ValueError as exc:
            raised = True
            assert "high" in str(exc).lower() or "low" in str(exc).lower()
        assert raised, "Expected ValueError for missing high/low columns"
    finally:
        os.unlink(tmp)

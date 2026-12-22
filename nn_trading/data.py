"""OHLCV -> features pipeline.

Generates synthetic OHLCV with a weakly predictable return component so the
network has something to learn, and builds normalized technical features.
"""

from __future__ import annotations

import numpy as np
import torch


def synthetic_ohlcv(
    n_bars: int = 2000,
    seed: int = 0,
    drift: float = 0.0002,
    vol: float = 0.01,
    predictability: float = 0.05,
) -> dict[str, np.ndarray]:
    """Synthetic OHLCV with a mean-reverting + mildly autocorrelated return.

    Returns dict with keys: open, high, low, close, volume (arrays length n_bars).
    """
    rng = np.random.default_rng(seed)
    # Latent slow trend + fast noise
    trend = np.cumsum(rng.normal(0, 0.0005, n_bars)) + drift * np.arange(n_bars)
    noise = rng.normal(0, vol, n_bars)
    # Mild autocorrelation in returns (predictable component)
    ar = np.zeros(n_bars)
    for t in range(1, n_bars):
        ar[t] = 0.15 * ar[t - 1] + rng.normal(0, 0.005)
    log_ret = trend[1:] - trend[:-1] + noise[1:] + ar[1:] * predictability
    log_ret = np.concatenate([[0.0], log_ret])
    close = np.exp(np.cumsum(log_ret)) * 100.0
    # OHLC around close
    intraday_vol = rng.uniform(0.0005, 0.002, n_bars)
    high = close * (1 + intraday_vol)
    low = close * (1 - intraday_vol)
    open_ = np.concatenate([[close[0]], close[:-1]]) * (
        1 + rng.normal(0, 0.0005, n_bars)
    )
    volume = rng.uniform(100, 1000, n_bars)
    return {"open": open_, "high": high, "low": low, "close": close, "volume": volume}


class FeatureBuilder:
    """Rolling-window technical features, z-scored online."""

    def __init__(self, windows: tuple[int, ...] = (5, 10, 20)):
        self.windows = windows
        self.history: list[dict[str, float]] = []
        self.feature_history: list[np.ndarray] = []

    def update(self, ohlcv_row: dict[str, float]) -> np.ndarray:
        self.history.append(ohlcv_row)
        close = np.array([r["close"] for r in self.history])
        high = np.array([r["high"] for r in self.history])
        low = np.array([r["low"] for r in self.history])
        vol = np.array([r["volume"] for r in self.history])
        feats: list[float] = []

        ret = np.diff(np.log(close))
        for w in self.windows:
            if len(ret) >= w:
                feats.append(float(np.mean(ret[-w:])))        # rolling mean return
                feats.append(float(np.std(ret[-w:]) + 1e-8))  # rolling vol
            else:
                feats.extend([0.0, 0.0])
        # momentum vs longer window
        if len(close) >= 20:
            feats.append(float((close[-1] / close[-20] - 1.0)))
        else:
            feats.append(0.0)
        # RSI-like: avg gain / avg loss over last 14
        if len(ret) >= 14:
            gains = np.maximum(ret[-14:], 0).mean()
            losses = np.maximum(-ret[-14:], 0).mean()
            feats.append(float(gains / (losses + 1e-8)))
        else:
            feats.append(0.0)
        # volume z-score
        if len(vol) >= 10:
            feats.append(float((vol[-1] - vol[-10:].mean()) / (vol[-10:].std() + 1e-8)))
        else:
            feats.append(0.0)
        # high-low spread
        feats.append(float((high[-1] - low[-1]) / (close[-1] + 1e-8)))

        x = np.array(feats, dtype=np.float32)
        self.feature_history.append(x.copy())
        # Online z-score normalization using actual past feature vectors
        if len(self.feature_history) > 1:
            hist = np.stack(self.feature_history[:-1])
            mu = hist.mean(0)
            sigma = hist.std(0) + 1e-8
            x = (x - mu) / sigma
        return x

    @property
    def n_features(self) -> int:
        return 2 * len(self.windows) + 4


# ----------------------------------------------------------------------
# Real data loaders
# ----------------------------------------------------------------------

def _find_col(df, candidates):
    """Return the first matching column (case-insensitive), or None."""
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def load_csv_ohlcv(path, date_col="date", **read_csv_kwargs):
    """Load OHLCV from a CSV file.

    Column names are matched case-insensitively. Accepts any of:
        close / adj close / adjusted close
        open
        high
        low
        volume / vol
    Returns dict with keys: open, high, low, close, volume (np.float64 arrays)
    sorted ascending by date.
    """
    import pandas as pd

    df = pd.read_csv(path, **read_csv_kwargs)

    close_col = _find_col(df, ["close", "adj close", "adjusted close"])
    open_col = _find_col(df, ["open"])
    high_col = _find_col(df, ["high"])
    low_col = _find_col(df, ["low"])
    vol_col = _find_col(df, ["volume", "vol"])

    missing = [name for name, col in [
        ("close", close_col), ("open", open_col),
        ("high", high_col), ("low", low_col),
    ] if col is None]
    if missing:
        raise ValueError(f"CSV missing required column(s): {missing}. "
                         f"Found columns: {list(df.columns)}")

    if date_col and date_col in df.columns:
        df = df.sort_values(date_col).reset_index(drop=True)

    out = {
        "open": df[open_col].to_numpy(dtype=np.float64),
        "high": df[high_col].to_numpy(dtype=np.float64),
        "low": df[low_col].to_numpy(dtype=np.float64),
        "close": df[close_col].to_numpy(dtype=np.float64),
    }
    if vol_col is not None:
        out["volume"] = df[vol_col].to_numpy(dtype=np.float64)
    else:
        out["volume"] = np.ones(len(df), dtype=np.float64)
    return out


def load_yfinance(symbol, period="2y", interval="1d", **kwargs):
    """Load OHLCV from Yahoo Finance (requires `pip install yfinance`).

    Returns dict with keys: open, high, low, close, volume.
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError(
            "yfinance is not installed. Run: pip install yfinance"
        ) from exc

    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval=interval, **kwargs)
    if df.empty:
        raise ValueError(f"No data returned for {symbol}")

    return {
        "open": df["Open"].to_numpy(dtype=np.float64),
        "high": df["High"].to_numpy(dtype=np.float64),
        "low": df["Low"].to_numpy(dtype=np.float64),
        "close": df["Close"].to_numpy(dtype=np.float64),
        "volume": df["Volume"].to_numpy(dtype=np.float64),
    }

"""Expanded online technical features for the circular network trading bot.

Extends the idea of ``nn_trading.data.FeatureBuilder`` with a much larger
indicator set while keeping the exact same bar-by-bar contract::

    fb = FeatureBuilder()
    x = fb.update(row_dict)   # np.ndarray of length fb.n_features

All features are computed from the rolling history of rows seen so far and
z-scored online using the statistics of previously emitted feature vectors,
so every update is deterministic and depends only on past bars.
"""

from __future__ import annotations

import numpy as np


class FeatureBuilder:
    """Rolling-window technical features, z-scored online.

    Features (emitted in this order):
        * log returns at ``ret_horizons``
        * rolling log-return volatility at ``vol_windows``
        * RSI over ``rsi_window``
        * MACD line, signal and histogram
        * Bollinger Band position and width
        * ATR over ``atr_window`` (scaled by close)
        * rate of change at ``roc_horizons``
        * volume change, volume z-score, OBV
        * high-low spread and close position within the day's range

    Rows are dicts with at least ``open``, ``high``, ``low``, ``close``,
    ``volume`` (missing values are treated as 0 where required).
    """

    def __init__(
        self,
        ret_horizons: tuple[int, ...] = (1, 3, 5, 10, 20),
        vol_windows: tuple[int, ...] = (5, 10, 20),
        rsi_window: int = 14,
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9,
        bb_window: int = 20,
        bb_num_std: float = 2.0,
        atr_window: int = 14,
        roc_horizons: tuple[int, ...] = (10, 20),
        vol_window: int = 20,
        eps: float = 1e-8,
    ):
        self.ret_horizons = tuple(ret_horizons)
        self.vol_windows = tuple(vol_windows)
        self.rsi_window = rsi_window
        self.macd_fast = macd_fast
        self.macd_slow = macd_slow
        self.macd_signal = macd_signal
        self.bb_window = bb_window
        self.bb_num_std = bb_num_std
        self.atr_window = atr_window
        self.roc_horizons = tuple(roc_horizons)
        self.vol_window = vol_window
        self.eps = eps

        self.history: list[dict[str, float]] = []
        self.feature_history: list[np.ndarray] = []

    @property
    def n_features(self) -> int:
        return (
            len(self.ret_horizons)    # returns
            + len(self.vol_windows)   # rolling volatility
            + 1                       # RSI
            + 3                       # MACD (line, signal, histogram)
            + 2                       # Bollinger (position, width)
            + 1                       # ATR
            + len(self.roc_horizons)  # rate of change
            + 3                       # volume (change, z-score, OBV)
            + 1                       # high-low spread
            + 1                       # close position in day's range
        )

    @staticmethod
    def _ema(values: np.ndarray, span: int) -> np.ndarray:
        """Exponential moving average, deterministic recursion (adjust=False)."""
        alpha = 2.0 / (span + 1.0)
        out = np.empty(values.shape[0], dtype=np.float64)
        out[0] = values[0]
        for i in range(1, values.shape[0]):
            out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
        return out

    def update(self, row: dict[str, float]) -> np.ndarray:
        self.history.append(row)
        close = np.array([r["close"] for r in self.history], dtype=np.float64)
        high = np.array([r["high"] for r in self.history], dtype=np.float64)
        low = np.array([r["low"] for r in self.history], dtype=np.float64)
        volume = np.array([r["volume"] for r in self.history], dtype=np.float64)
        n = len(close)
        feats: list[float] = []

        # ---- log returns at multiple horizons ----
        log_ret = np.diff(np.log(close))
        for h in self.ret_horizons:
            if n > h:
                feats.append(float(np.log(close[-1]) - np.log(close[-1 - h])))
            else:
                feats.append(0.0)

        # ---- rolling volatility ----
        for w in self.vol_windows:
            if len(log_ret) >= w:
                feats.append(float(np.std(log_ret[-w:])))
            else:
                feats.append(0.0)

        # ---- RSI ----
        if len(log_ret) >= self.rsi_window:
            gains = np.maximum(log_ret[-self.rsi_window :], 0.0).mean()
            losses = np.maximum(-log_ret[-self.rsi_window :], 0.0).mean()
            rs = gains / (losses + self.eps)
            feats.append(float(100.0 - 100.0 / (1.0 + rs)))
        else:
            feats.append(0.0)

        # ---- MACD (line, signal, histogram) ----
        if n >= self.macd_slow:
            ema_fast = self._ema(close, self.macd_fast)
            ema_slow = self._ema(close, self.macd_slow)
            macd_line = ema_fast - ema_slow
            signal = self._ema(macd_line, self.macd_signal)[-1]
            feats.append(float(macd_line[-1]))
            feats.append(float(signal))
            feats.append(float(macd_line[-1] - signal))
        else:
            feats.extend([0.0, 0.0, 0.0])

        # ---- Bollinger Bands (position, width) ----
        if n >= self.bb_window:
            win = close[-self.bb_window :]
            middle = float(win.mean())
            std = float(win.std())
            upper = middle + self.bb_num_std * std
            lower = middle - self.bb_num_std * std
            feats.append(float((close[-1] - lower) / (upper - lower + self.eps)))
            feats.append(float((upper - lower) / (middle + self.eps)))
        else:
            feats.extend([0.0, 0.0])

        # ---- ATR(14), scaled by close ----
        if n >= self.atr_window + 1:
            tr = np.maximum.reduce(
                [
                    high[1:] - low[1:],
                    np.abs(high[1:] - close[:-1]),
                    np.abs(low[1:] - close[:-1]),
                ]
            )
            atr = float(tr[-self.atr_window :].mean())
            feats.append(atr / (close[-1] + self.eps))
        else:
            feats.append(0.0)

        # ---- rate of change / momentum ----
        for h in self.roc_horizons:
            if n > h:
                feats.append(float(close[-1] / close[-1 - h] - 1.0))
            else:
                feats.append(0.0)

        # ---- volume: change, z-score, OBV ----
        if n >= 2:
            feats.append(float(volume[-1] / (volume[-2] + self.eps) - 1.0))
        else:
            feats.append(0.0)
        if n >= self.vol_window:
            v_win = volume[-self.vol_window :]
            feats.append(float((volume[-1] - v_win.mean()) / (v_win.std() + self.eps)))
        else:
            feats.append(0.0)
        if n >= 2:
            obv = float((np.sign(np.diff(close)) * volume[1:]).sum())
        else:
            obv = 0.0
        feats.append(obv)

        # ---- high-low spread ----
        feats.append(float((high[-1] - low[-1]) / (close[-1] + self.eps)))

        # ---- close position within the day's range ----
        feats.append(float((close[-1] - low[-1]) / (high[-1] - low[-1] + self.eps)))

        x = np.array(feats, dtype=np.float32)
        self.feature_history.append(x.copy())

        # Online z-score normalization using only previously emitted vectors
        if len(self.feature_history) > 1:
            hist = np.stack(self.feature_history[:-1])
            mu = hist.mean(0)
            sigma = hist.std(0) + self.eps
            x = (x - mu) / sigma
        return x

"""Dopamine-like reward: risk-adjusted PnL (Sharpe-like) over a rolling window."""

from __future__ import annotations

from collections import deque


class RiskAdjustedReward:
    """Tracks per-step returns and emits a Sharpe-like dopamine signal.

    dopamine = mean(window_returns) / (std(window_returns) + eps)
    """

    def __init__(self, window: int = 20, eps: float = 1e-6):
        self.window = window
        self.eps = eps
        self.returns: deque[float] = deque(maxlen=window)

    def observe(self, ret: float) -> float:
        self.returns.append(ret)
        return self.signal()

    def signal(self) -> float:
        if len(self.returns) < 2:
            return 0.0
        import numpy as np

        r = np.array(list(self.returns), dtype=np.float64)
        mu = r.mean()
        sigma = r.std() + self.eps
        return float(mu / sigma)

    def reset(self) -> None:
        self.returns.clear()

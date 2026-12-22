"""Tests for the data pipeline and end-to-end backtest."""

import numpy as np
import torch

from nn_trading.backtest import CircularBacktest
from nn_trading.data import FeatureBuilder, synthetic_ohlcv


def test_feature_dimension_consistent():
    builder = FeatureBuilder(windows=(5, 10, 20))
    ohlcv = synthetic_ohlcv(n_bars=60, seed=3)
    feats = []
    for t in range(len(ohlcv["close"])):
        row = {k: float(v[t]) for k, v in ohlcv.items()}
        x = builder.update(row)
        feats.append(x)
    assert feats[-1].shape[0] == builder.n_features == 10


def test_backtest_runs_and_tracks():
    ohlcv = synthetic_ohlcv(n_bars=300, seed=7, predictability=0.08)
    bt = CircularBacktest(n_nodes=64, n_lobes=2, steps=4, position_scale=1.0, lr=1e-3)
    rows = bt.run(ohlcv)
    assert len(rows) == len(ohlcv["close"]) - 1
    assert all("pnl" in r and "dopamine" in r and "loss" in r for r in rows)
    summary = bt.summary()
    for key in ("total_pnl", "sharpe", "win_rate", "final_edges"):
        assert key in summary
    # edges should only decrease or stay (monotonic mask)
    assert summary["final_edges"] <= 64 * 64


def test_predictive_coding_shapes():
    from nn_trading.cnn import CircularNeuralNetwork
    net = CircularNeuralNetwork(n_nodes=32, n_lobes=2, n_features=8, steps=3)
    x = torch.randn(2, 8)
    out = net(x)
    assert "pc_loss" in out
    assert out["pc_loss"].shape == ()
    assert out["return"].shape == (2,)
    assert out["direction"].shape == (2,)

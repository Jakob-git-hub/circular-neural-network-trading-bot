"""Spectral-radius initialisation and the expanded-feature backtest."""

import numpy as np
import pytest
import torch

from nn_trading.backtest import CircularBacktest
from nn_trading.cnn import CircularNeuralNetwork
from nn_trading.data import synthetic_ohlcv


def _radius(net):
    return float(torch.linalg.eigvals(net.graph.W.detach()).abs().max())


def test_spectral_radius_is_applied_only_when_asked():
    torch.manual_seed(0)
    assert _radius(CircularNeuralNetwork(n_nodes=64)) > 1.5
    torch.manual_seed(0)
    net = CircularNeuralNetwork(n_nodes=64, spectral_radius=0.9)
    assert _radius(net) == pytest.approx(0.9, abs=1e-4)


def test_backtest_runs_with_expanded_features():
    bt = CircularBacktest(n_nodes=16, n_lobes=2, steps=2,
                          features="expanded", spectral_radius=0.9)
    assert bt.n_features == bt.feature_builder.n_features == 22
    bt.run(synthetic_ohlcv(n_bars=80, seed=0))
    assert np.isfinite(bt.pnls).all()

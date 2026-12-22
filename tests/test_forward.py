"""Smoke tests for the circular network forward pass and plasticity."""

import torch

from nn_trading.cnn import CircularNeuralNetwork


def test_forward_shapes():
    net = CircularNeuralNetwork(n_nodes=64, n_lobes=4, n_features=8, steps=5)
    x = torch.randn(4, 8)
    out = net(x)
    assert out["return"].shape == (4,)
    assert out["direction"].shape == (4,)
    assert out["h_final"].shape == (4, 64)


def test_prune_and_sprout():
    net = CircularNeuralNetwork(n_nodes=32, n_lobes=2, n_features=4, steps=3)
    before = int((net.graph.mask > 0).sum().item())
    pruned = net.prune()
    after_prune = int((net.graph.mask > 0).sum().item())
    assert after_prune <= before
    sprouted = net.sprout(n_new_edges=10)
    after_sprout = int((net.graph.mask > 0).sum().item())
    assert after_sprout == after_prune + min(10, sprouted)


def test_dale_penalty():
    net = CircularNeuralNetwork(n_nodes=16, n_lobes=2, n_features=4, steps=2)
    pen = net.dale_penalty()
    assert pen.shape == () and pen.item() >= 0


def test_weights_stay_clipped():
    net = CircularNeuralNetwork(n_nodes=16, n_lobes=2, n_features=4, steps=2)
    assert (net.graph.W.abs() <= 1.0 + 1e-5).all()

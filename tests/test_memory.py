"""Carrying network state across bars."""

import pytest
import torch

from nn_trading.cnn import CircularNeuralNetwork


def _net():
    torch.manual_seed(0)
    return CircularNeuralNetwork(n_nodes=16, n_lobes=2, steps=2, spectral_radius=0.9)


def test_first_bar_matches_forward():
    net, x = _net(), torch.randn(3, 10)
    preds, _ = net.forward_sequence(x[:, None])
    torch.testing.assert_close(preds[:, 0], net(x)["return"])


def test_memory_is_causal_and_resumable():
    net, x = _net(), torch.randn(1, 6, 10)
    base, _ = net.forward_sequence(x)
    changed = x.clone()
    changed[0, 2] += 1.0
    other, _ = net.forward_sequence(changed)
    torch.testing.assert_close(other[:, :2], base[:, :2])  # no look-ahead
    assert not torch.allclose(other[:, 3], base[:, 3])     # earlier bar matters

    first, state = net.forward_sequence(x[:, :3])
    second, _ = net.forward_sequence(x[:, 3:], state)
    torch.testing.assert_close(torch.cat([first, second], dim=1), base)


@pytest.mark.parametrize("gate", ["multiply", "keep"])
def test_gate_is_optional_and_trainable(gate):
    x = torch.randn(2, 5, 10)
    torch.manual_seed(0)
    net = CircularNeuralNetwork(n_nodes=16, n_lobes=2, steps=2, gate=gate)
    # stateless use is unaffected by the gate
    plain = _net_without_radius()
    torch.testing.assert_close(net(x[:, 0])["return"], plain(x[:, 0])["return"])
    net.forward_sequence(x)[0].sum().backward()
    assert net.gate.weight.grad.abs().sum() > 0


def _net_without_radius():
    torch.manual_seed(0)
    return CircularNeuralNetwork(n_nodes=16, n_lobes=2, steps=2)

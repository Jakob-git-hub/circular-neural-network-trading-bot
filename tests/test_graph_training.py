"""Graph weights W/b must be trainable by backprop, and only when asked to."""

import torch

from nn_trading.backtest import CircularBacktest
from nn_trading.cnn import CircularNeuralNetwork
from nn_trading.ppo import PPOAgent

SMALL = dict(n_nodes=16, n_lobes=2, steps=2)


def _has(params, tensor):
    return any(p is tensor for p in params)


def _optimizer_params(opt):
    return [p for group in opt.param_groups for p in group["params"]]


def test_graph_weights_are_parameters():
    net = CircularNeuralNetwork(**SMALL)
    assert _has(net.parameters(), net.graph.W)
    assert _has(net.parameters(), net.graph.b)


def test_optimizers_include_graph_only_when_asked():
    for bptt in (False, True):
        bt = CircularBacktest(bptt=bptt, **SMALL)
        params = _optimizer_params(bt.opt)
        assert _has(params, bt.net.graph.W) is bptt
        assert _has(params, bt.net.graph.b) is bptt
    agent = PPOAgent(CircularNeuralNetwork(**SMALL))
    assert _has(_optimizer_params(agent.opt), agent.net.graph.W)


def test_optimizer_step_keeps_weight_invariants():
    torch.manual_seed(0)
    net = CircularNeuralNetwork(**SMALL)
    pruned = net.graph.mask == 0
    assert pruned.any()
    opt = torch.optim.Adam(net.parameters(), lr=10.0)  # huge step to force clipping
    b = net.graph.b.detach().clone()
    net(torch.ones(4, 10))["return"].sum().backward()
    opt.step()
    net.constrain_weights()
    assert net.graph.W.abs().max() <= 1.0
    assert (net.graph.W[pruned] == 0).all()
    assert not torch.equal(b, net.graph.b)

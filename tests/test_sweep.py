"""Regression tests for the training wrappers in experiments/sweep_all.py."""

import numpy as np
import pytest
import torch

pytest.importorskip("matplotlib")  # imported by sweep_all at module level

from experiments.sweep_all import CircularNetA2C, CircularNetHebbian, CircularNetPPO

SMALL = dict(n_nodes=16, n_lobes=2, steps=2)


def test_a2c_trains_the_network():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    agent = CircularNetA2C(10, **SMALL)
    gates = agent.net.dynamics.phi.logits.detach().clone()
    proj = agent.net.input_proj.weight.detach().clone()
    X = rng.standard_normal((64, 10)).astype(np.float32)
    y = (0.01 * rng.standard_normal(64)).astype(np.float32)
    agent.train_episode(X, y, position_scale=0.3, cost_rate=0.001)
    # graph W/b are not checked: they are not registered parameters (see docs)
    assert not torch.equal(gates, agent.net.dynamics.phi.logits)
    assert not torch.equal(proj, agent.net.input_proj.weight)


def test_hebbian_uses_every_feature():
    torch.manual_seed(0)
    agent = CircularNetHebbian(22, **SMALL)
    assert agent.bt.net.input_proj.in_features == 22
    x = torch.zeros(22)
    changed = x.clone()
    changed[-1] = 1.0
    a = agent.bt._features_to_tensor(x.numpy()).unsqueeze(0)
    b = agent.bt._features_to_tensor(changed.numpy()).unsqueeze(0)
    assert not torch.equal(agent.bt.net(a)["return"], agent.bt.net(b)["return"])


def test_ppo_action_matches_its_log_prob():
    torch.manual_seed(0)
    agent = CircularNetPPO(10, **SMALL)
    # push the policy mean away from 0, where tanh(a) ~ a would hide a mismatch
    with torch.no_grad():
        agent.agent.position_head.weight.zero_()
        agent.agent.position_head.bias.fill_(1.0)
    action, log_prob, _ = agent.select(np.ones(10, dtype=np.float32))
    h = agent.net(torch.ones(1, 10))["h_final"]
    _, expected, _, _ = agent.agent._evaluate(h, actions=torch.tensor([action]))
    assert log_prob == pytest.approx(float(expected), abs=1e-3)

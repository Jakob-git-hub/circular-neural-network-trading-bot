"""Tests for the PPO agent in nn_trading/ppo.py."""

import numpy as np

from nn_trading.cnn import CircularNeuralNetwork
from nn_trading.ppo import PPOAgent


def test_select_action_ranges():
    net = CircularNeuralNetwork(n_nodes=32, n_lobes=2, n_features=8, steps=2)
    agent = PPOAgent(net)
    for _ in range(5):
        obs = np.random.randn(agent.n_features)
        action, log_prob, value = agent.select_action(obs)
        assert -1.0 <= action <= 1.0
        assert np.isfinite(log_prob)
        assert np.isfinite(value)


def test_update_runs_and_clears_buffer():
    agent = PPOAgent(CircularNeuralNetwork(n_nodes=16, n_lobes=2, n_features=4, steps=2))
    for i in range(12):
        obs = np.random.randn(agent.n_features)
        action, log_prob, value = agent.select_action(obs)
        reward = 0.01 * (i % 3 - 1)  # PnL-like rewards
        agent.store_transition(obs, action, log_prob, value, reward=reward, done=False)
    stats = agent.update(epochs=2, clip_eps=0.2)
    assert stats["n_transitions"] == 12
    assert len(agent.buffer) == 0
    assert np.isfinite(stats["policy_loss"])
    assert np.isfinite(stats["value_loss"])


def test_empty_update_noop():
    agent = PPOAgent(CircularNeuralNetwork(n_nodes=8, n_lobes=1, n_features=4, steps=1))
    stats = agent.update()
    assert stats["n_transitions"] == 0
    assert stats["policy_loss"] == 0.0


def test_constructs_from_feature_size():
    agent = PPOAgent(n_features=22, n_nodes=16)
    assert agent.n_features == 22
    obs = np.random.randn(22)
    action, _, _ = agent.select_action(obs)
    assert -1.0 <= action <= 1.0


if __name__ == "__main__":
    test_select_action_ranges()
    test_update_runs_and_clears_buffer()
    test_empty_update_noop()
    test_constructs_from_feature_size()
    print("tests/test_ppo.py: all passed")

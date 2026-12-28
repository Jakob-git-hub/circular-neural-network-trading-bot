"""Proximal Policy Optimization agent wrapping CircularNeuralNetwork.

The network trunk (``CircularNeuralNetwork``) processes market features through
the graph + diffusion dynamics. Two heads are appended on top of ``h_final``
(the graph output, ``[batch, n_nodes]``):

    * position head -> mean of the action distribution, tanh-squashed to [-1, 1]
    * value head    -> state value estimate

The action distribution is a squashed Gaussian::

    pre  = mean + sigma * eps,   eps ~ Normal(0, 1)
    action = tanh(pre)

with fixed ``sigma``. The log-density includes the tanh change-of-variables
correction, so ``select_action`` and ``update`` use the same density.

Reward is expected to be PnL minus transaction costs, as computed by the
backtest loop.

Usage::

    agent = PPOAgent(net, n_features=fb.n_features)
    action, log_prob, value = agent.select_action(features)
    # ... step the environment, observe reward (PnL - costs) ...
    agent.store_transition(features, action, log_prob, value, reward, done)
    stats = agent.update(epochs=4, clip_eps=0.2)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Normal

from .cnn import CircularNeuralNetwork


class PPOAgent:
    """PPO agent: continuous position in [-1, 1] plus a value estimate."""

    def __init__(
        self,
        net: CircularNeuralNetwork | None = None,
        n_features: int | None = None,
        n_nodes: int | None = None,
        action_std: float = 0.2,
        gamma: float = 1.0,
        lr: float = 3e-4,
        vf_coef: float = 0.5,
        device: str = "cpu",
    ):
        self.device = device
        if net is None:
            if n_features is None:
                n_features = 10
            net = CircularNeuralNetwork(
                n_features=n_features, n_nodes=n_nodes, device=device
            )
        self.net = net
        # If a network was supplied, its input projection / graph fix these sizes.
        self.n_features = int(
            n_features if n_features is not None else self.net.input_proj.in_features
        )
        self.n_nodes = int(self.net.graph.n_nodes)

        # Heads on top of the graph output (h_final: [batch, n_nodes])
        self.position_head = torch.nn.Linear(self.n_nodes, 1)
        self.value_head = torch.nn.Linear(self.n_nodes, 1)

        self.action_std = float(action_std)
        self.gamma = float(gamma)
        self.vf_coef = float(vf_coef)

        opt_params = (
            list(self.net.parameters())
            + list(self.position_head.parameters())
            + list(self.value_head.parameters())
        )
        self.opt = torch.optim.Adam(opt_params, lr=lr)

        # On-policy experience buffer (cleared by update()).
        self.buffer: list[dict] = []
        self._last: dict | None = None

    # ------------------------------------------------------------------ act

    @torch.no_grad()
    def select_action(self, features) -> tuple[float, float, float]:
        """Return ``(action, log_prob, value)`` for one feature vector.

        ``action`` is a float in [-1, 1] (target position). ``log_prob`` is the
        log-density of the squashed Gaussian policy and ``value`` the critic
        estimate. Pass them straight into ``store_transition`` after the step.
        """
        self.net.eval()
        x = self._as_tensor(features)  # [1, n_features]
        h = self.net(x)["h_final"]  # [1, n_nodes]
        _, log_prob, value, action = self._evaluate(h)
        self._last = {
            "obs": np.asarray(features, dtype=np.float32).reshape(-1),
            "action": float(action),
            "log_prob": float(log_prob),
            "value": float(value),
        }
        return float(action), float(log_prob), float(value)

    def _evaluate(
        self, h: torch.Tensor, actions: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Policy/value for graph states ``h``.

        Returns ``(mean, log_prob, value, action)``. When ``actions`` is given
        (e.g. stored actions during an update), the density is evaluated at
        those actions instead of sampling.
        """
        raw = self.position_head(h).squeeze(-1)  # [B]
        mean = torch.tanh(raw)
        value = self.value_head(h).squeeze(-1)  # [B]
        dist = Normal(mean, self.action_std)

        if actions is None:
            pre = mean + self.action_std * torch.randn_like(mean)
            action = torch.tanh(pre)
        else:
            action = actions
            pre = self._atanh(action.clamp(-1.0 + 1e-5, 1.0 - 1e-5))

        # Squashed-Gaussian log density (tanh change of variables)
        log_prob = dist.log_prob(pre) - torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(-1)
        return mean, log_prob, value, action

    @staticmethod
    def _atanh(x: torch.Tensor) -> torch.Tensor:
        return 0.5 * torch.log((1.0 + x) / (1.0 - x))

    def _as_tensor(self, features) -> torch.Tensor:
        arr = np.asarray(features, dtype=np.float32).reshape(1, -1)
        return torch.tensor(arr, dtype=torch.float32)

    def _values(self, obs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            h = self.net(obs)["h_final"]
        return self.value_head(h).squeeze(-1)

    # --------------------------------------------------- experience buffer

    def store_transition(
        self,
        obs,
        action: float,
        log_prob: float,
        value: float,
        reward: float,
        done: bool,
    ) -> None:
        """Append one transition to the on-policy buffer."""
        self.buffer.append(
            {
                "obs": np.asarray(obs, dtype=np.float32).reshape(-1),
                "action": float(action),
                "log_prob": float(log_prob),
                "value": float(value),
                "reward": float(reward),
                "done": bool(done),
            }
        )

    # ------------------------------------------------------------------ update

    def update(
        self,
        epochs: int = 4,
        clip_eps: float = 0.2,
        batch_size: int | None = None,
    ) -> dict[str, float]:
        """PPO clip-objective update over the buffered transitions.

        Advantages are single-step: ``adv = reward - value`` (returns are the
        observed rewards, i.e. PnL net of transaction costs). Clears the
        buffer afterwards.
        """
        if not self.buffer:
            return {"policy_loss": 0.0, "value_loss": 0.0, "mean_ratio": 1.0, "n_transitions": 0}

        obs = torch.tensor(np.stack([t["obs"] for t in self.buffer]), dtype=torch.float32)
        actions = torch.tensor([t["action"] for t in self.buffer], dtype=torch.float32)
        old_logp = torch.tensor([t["log_prob"] for t in self.buffer], dtype=torch.float32)
        rewards = torch.tensor([t["reward"] for t in self.buffer], dtype=torch.float32)

        with torch.no_grad():
            values = self._values(obs)
        returns = rewards
        advantages = returns - values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        n = len(self.buffer)
        batch_size = n if batch_size is None else min(int(batch_size), n)

        stats = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "mean_ratio": 1.0,
            "n_transitions": n,
        }
        n_updates = epochs * max(1, (n + batch_size - 1) // batch_size)
        for _ in range(epochs):
            perm = torch.randperm(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]

                self.net.train()
                h = self.net(obs[idx])["h_final"]
                _, log_p, values_pred, _ = self._evaluate(h, actions=actions[idx])

                ratio = torch.exp(log_p - old_logp[idx])
                surr1 = ratio * advantages[idx]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages[idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(values_pred, returns[idx])
                loss = policy_loss + self.vf_coef * value_loss

                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                self.net.constrain_weights()

                stats["policy_loss"] += float(policy_loss.item())
                stats["value_loss"] += float(value_loss.item())
                stats["mean_ratio"] += float(ratio.mean().item())

        stats["policy_loss"] /= n_updates
        stats["value_loss"] /= n_updates
        stats["mean_ratio"] /= n_updates

        self.buffer = []
        self._last = None
        return stats

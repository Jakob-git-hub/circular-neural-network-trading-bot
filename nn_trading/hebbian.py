"""Three-factor Hebbian learning: local co-activation eligibility gated by global dopamine."""

from __future__ import annotations

import torch


class ThreeFactorHebbian:
    """Δw_ij = eta * dopamine * eligibility_ij

    eligibility_ij is an exponential trace of pre/post co-activation:
        e_ij <- decay * e_ij + h_i * h_j
    Applied only to currently existing edges (mask). Weights clipped to [-1, 1].
    """

    def __init__(
        self,
        graph,
        eta: float = 1e-3,
        decay: float = 0.9,
        weight_decay: float = 1e-4,
        clip: float = 1.0,
    ):
        self.graph = graph
        self.eta = eta
        self.decay = decay
        self.weight_decay = weight_decay
        self.clip = clip
        self.register_trace = torch.zeros_like(graph.W)

    def compute_eligibility(self, h: torch.Tensor) -> torch.Tensor:
        """Outer product h_i * h_j — local co-activation signal."""
        return torch.outer(h, h)

    def update_trace(self, h: torch.Tensor) -> None:
        e = self.compute_eligibility(h)
        self.register_trace = self.decay * self.register_trace + e

    def step(self, dopamine: float) -> dict[str, float]:
        """Apply Hebbian update gated by the global dopamine signal."""
        with torch.no_grad():
            W = self.graph.W
            mask = self.graph.mask
            eligible = self.register_trace * mask

            dw = self.eta * dopamine * eligible
            # weight decay pushes weak edges toward pruning
            dw = dw - self.weight_decay * W

            W_new = (W + dw).clamp(-self.clip, self.clip)
            self.graph.W.copy_(W_new)

        stats = {
            "mean_weight": float(W_new.mean().item()),
            "abs_mean": float(W_new.abs().mean().item()),
            "n_edges": int((mask > 0).sum().item()),
            "dopamine": float(dopamine),
        }
        return stats

    def reset_trace(self) -> None:
        self.register_trace.zero_()


def hebbian_loss_dopamine(reward: float, baseline: float | None = None) -> float:
    """Dopamine = reward prediction error: reward - baseline (running average)."""
    return reward - (baseline if baseline is not None else 0.0)

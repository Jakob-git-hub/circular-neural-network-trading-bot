"""Predictive coding between lobes.

Higher lobes generate top-down predictions of lower-lobe activity; the
prediction error (bottom-up residual) is an auxiliary loss that shapes
hierarchical representations — the brain's 'predict, then learn from error' loop.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PredictiveCoding(nn.Module):
    """Auxiliary predictive-coding loss between adjacent lobes.

    For each adjacent pair (lobe i+1 -> lobe i), a linear map predicts the
    activation of lobe i from lobe i+1. Loss = MSE between prediction and
    actual lower-lobe activity.
    """

    def __init__(self, graph):
        super().__init__()
        self.graph = graph
        self.n_lobes = graph.n_lobes
        self.lobe_idx = [
            (graph.lobe_id == i).nonzero(as_tuple=False).squeeze(1)
            for i in range(self.n_lobes)
        ]
        # Top-down prediction weights: lobe i+1 -> lobe i
        self.topdown = nn.ModuleList(
            nn.Linear(len(self.lobe_idx[i + 1]), len(self.lobe_idx[i]), bias=False)
            for i in range(self.n_lobes - 1)
        )

    def forward(self, states: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        """states: list of per-step activations [batch, n_nodes] (final state used)."""
        h = states[-1]
        errors = []
        for i in range(self.n_lobes - 1):
            upper = h.index_select(1, self.lobe_idx[i + 1])
            pred = self.topdown[i](upper)
            actual = h.index_select(1, self.lobe_idx[i])
            errors.append(actual - pred)
        loss = torch.stack([e.pow(2).mean() for e in errors]).mean()
        return {"pc_loss": loss, "pc_errors": errors}

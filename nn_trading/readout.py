"""Readout head: maps network state to trading predictions (return + direction)."""

from __future__ import annotations

import torch
import torch.nn as nn


class ReadoutHead(nn.Module):
    """Linear projection from output-lobe activations to scalar return + direction logit.

    Optionally combines final state and time-averaged state.
    """

    def __init__(self, graph, output_lobe: int | None = -1, time_average: bool = False):
        super().__init__()
        self.graph = graph
        self.output_lobe = output_lobe
        self.time_average = time_average

        if output_lobe is None:
            idx = torch.arange(graph.n_nodes)
        else:
            idx = (graph.lobe_id == output_lobe).nonzero(as_tuple=False).squeeze(1)
        self.register_buffer("output_idx", idx)

        n_out = len(idx)
        self.return_proj = nn.Linear(n_out, 1)
        self.direction_proj = nn.Linear(n_out, 1)

    def forward(self, states: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.time_average and len(states) > 1:
            h = torch.stack(states).mean(0)
        else:
            h = states[-1]
        h_out = h.index_select(1, self.output_idx) if h.dim() == 2 else h[self.output_idx]
        ret = self.return_proj(h_out).squeeze(-1)
        direction = self.direction_proj(h_out).squeeze(-1)
        return {"return": ret, "direction": direction, "h_out": h_out}

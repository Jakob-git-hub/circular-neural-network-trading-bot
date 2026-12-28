"""Top-level CircularNeuralNetwork module tying graph, dynamics, and readout together."""

from __future__ import annotations

import torch
import torch.nn as nn

from .dynamics import DiffusionDynamics
from .graph import CircularGraph
from .predictive_coding import PredictiveCoding
from .readout import ReadoutHead


class CircularNeuralNetwork(nn.Module):
    """Brain-oriented circular network for next-bar return prediction.

    Forward:
        h0 = input projection of market features -> node activations
        h_t, states = diffusion dynamics for T steps
        prediction = readout(head over output lobe)
    """

    def __init__(
        self,
        n_nodes: int = 256,
        n_lobes: int = 4,
        n_features: int = 10,
        output_lobe: int = -1,
        alpha: float = 0.5,
        steps: int = 10,
        activation: str = "mixed",
        time_average: bool = False,
        device: str = "cpu",
        spectral_radius: float | None = None,
    ):
        super().__init__()
        self.device = device
        self.graph = CircularGraph(n_nodes, n_lobes=n_lobes, device=device)
        # CircularGraph is not an nn.Module, so register its weights here to put
        # them in parameters() / state_dict(). Registering only at the top level
        # keeps them out of the submodules' parameter lists (used when bptt=False).
        self.register_parameter("graph_W", self.graph.W)
        self.register_parameter("graph_b", self.graph.b)
        self.dynamics = DiffusionDynamics(
            self.graph, activation=activation, alpha=alpha, steps=steps,
            time_average=time_average,
        )
        self.readout = ReadoutHead(self.graph, output_lobe=output_lobe, time_average=time_average)
        self.predictive_coding = PredictiveCoding(self.graph)
        self.pc_weight = 0.1
        # Optional stable initialisation, see scripts/evaluate_architecture.py
        if spectral_radius is not None:
            self.graph.scale_to_spectral_radius(spectral_radius)

        # Input projection: features -> initial node activation
        self.input_proj = nn.Linear(n_features, n_nodes)

    def forward(
        self, x: torch.Tensor, mode: str = "fixed"
    ) -> dict[str, torch.Tensor]:
        # x: [batch, n_features]
        h0 = torch.tanh(self.input_proj(x))
        h_final, states = self.dynamics(h0, mode=mode)
        out = self.readout(states)
        out["pc_loss"] = self.predictive_coding(states)["pc_loss"]
        out["h_final"] = h_final
        out["states"] = states
        out["mode"] = mode
        return out

    def prune(self, **kwargs) -> int:
        return self.graph.prune(**kwargs)

    def sprout(self, **kwargs) -> int:
        return self.graph.sprout(**kwargs)

    def refresh_mask(self) -> None:
        self.graph.refresh_mask()

    def dale_penalty(self) -> torch.Tensor:
        return self.graph.dale_penalty()

    def constrain_weights(self) -> None:
        """Call after an optimizer step that may have moved the graph weights."""
        self.graph.constrain()

    def enforce_dale(self) -> None:
        self.graph.enforce_dale()

    def parameters_with_graph(self):
        """All trainable parameters including graph weights."""
        return list(self.parameters())

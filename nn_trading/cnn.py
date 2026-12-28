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
        gate: str | None = None,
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

        # Optional gate on the carried state (forward_sequence only):
        #   "multiply": the current input scales the remembered state
        #   "keep":     the input decides how much of the old state survives
        # Created last and zero-initialised, so other weights are unaffected.
        if gate not in (None, "multiply", "keep"):
            raise ValueError(f"unknown gate {gate!r}")
        self.gate_mode = gate
        self.gate = None
        if gate is not None:
            self.gate = nn.Linear(n_features, n_nodes)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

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

    def forward_sequence(
        self, x: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run consecutive bars, carrying the network state from bar to bar.

        ``x`` is [batch, bars, n_features]. Each bar starts from
        ``tanh(input_proj(x_t) + previous final state)``, so with no previous
        state one bar is the same as ``forward``. Returns the predicted returns
        [batch, bars] and the last state, to continue from later.
        """
        if state is None:
            state = x.new_zeros(x.shape[0], self.graph.n_nodes)
        preds = []
        for t in range(x.shape[1]):
            carried = state
            if self.gate_mode == "multiply":
                carried = state * (1.0 + self.gate(x[:, t]))
            h0 = torch.tanh(self.input_proj(x[:, t]) + carried)
            new, states = self.dynamics(h0)
            if self.gate_mode == "keep":
                keep = torch.sigmoid(self.gate(x[:, t]))
                new = keep * state + (1.0 - keep) * new
                states = [new]
            state = new
            preds.append(self.readout(states)["return"])
        return torch.stack(preds, dim=1), state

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

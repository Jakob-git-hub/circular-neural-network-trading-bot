"""Neural dynamics: iterative message passing (random-walk-like diffusion) with KAN-style activations."""

from __future__ import annotations

import torch
import torch.nn as nn


class BSplineActivation(nn.Module):
    """Per-neuron learnable b-spline-like activation: sum of shifted bumps scaled by learnable coeffs.

    Simple, cheap alternative to full KAN edge splines (too expensive for N^2 edges).
    Each neuron i has its own small spline applied elementwise to its pre-activation.
    """

    def __init__(self, n_neurons: int, n_knots: int = 8, domain: float = 3.0):
        super().__init__()
        self.n_neurons = n_neurons
        self.n_knots = n_knots
        knots = torch.linspace(-domain, domain, n_knots)
        self.register_buffer("knots", knots)
        # coeffs: [n_neurons, n_knots] plus bias
        self.coeffs = nn.Parameter(torch.zeros(n_neurons, n_knots))
        self.bias = nn.Parameter(torch.zeros(n_neurons))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, n_neurons] or [n_neurons]
        if x.dim() == 1:
            x = x.unsqueeze(0)
            squeezed = True
        else:
            squeezed = False
        # distance to each knot: [batch, n_neurons, n_knots]
        d = x.unsqueeze(-1) - self.knots.view(1, 1, -1)
        bumps = torch.relu(1.0 - d.abs() / (self.knots[1] - self.knots[0]))
        out = (bumps * self.coeffs.view(1, self.n_neurons, self.n_knots)).sum(-1) + self.bias.view(
            1, self.n_neurons
        )
        return out.squeeze(0) if squeezed else out


class MixedActivation(nn.Module):
    """Library of fixed nonlinearities (relu, sin, arctan) mixed per neuron with learnable gates."""

    def __init__(self, n_neurons: int):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(n_neurons, 3))  # relu, sin, arctan

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.logits, dim=-1)
        if x.dim() == 1:
            x = x.unsqueeze(0)
            squeezed = True
        else:
            squeezed = False
        a = torch.relu(x)
        s = torch.sin(x)
        t = torch.atan(x)
        lib = torch.stack([a, s, t], dim=-1)  # [batch, n, 3]
        out = (lib * w.view(1, self.logits.shape[0], 3)).sum(-1)
        return out.squeeze(0) if squeezed else out


class DiffusionDynamics(nn.Module):
    """Iterative diffusion: h(t+1) = (1-alpha) h(t) + alpha * phi(A h(t) + b).

    Modes:
        "fixed"    - run a fixed number of T steps (default)
        "attractor"- run until the state settles (||h(t+1)-h(t)|| < tol)
                     or max_steps is reached

    Final state (or time average across steps) is used by the readout.
    """

    def __init__(
        self,
        graph,
        activation: str = "mixed",
        alpha: float = 0.5,
        steps: int = 10,
        time_average: bool = False,
    ):
        super().__init__()
        self.graph = graph
        self.alpha = alpha
        self.steps = steps
        self.time_average = time_average
        if activation == "spline":
            self.phi = BSplineActivation(graph.n_nodes)
        else:
            self.phi = MixedActivation(graph.n_nodes)

    def forward(
        self,
        h0: torch.Tensor,
        mode: str = "fixed",
        tol: float = 1e-4,
        max_steps: int | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h = h0
        states = []
        A = self.graph.masked_weights()
        b = self.graph.b
        if mode == "attractor":
            n_steps = max_steps if max_steps is not None else self.steps
            for _ in range(n_steps):
                h_new = (1.0 - self.alpha) * h + self.alpha * self.phi(h @ A.T + b)
                states.append(h_new)
                if (h_new - h).abs().max().item() < tol:
                    break
                h = h_new
        else:
            for _ in range(self.steps):
                h = (1.0 - self.alpha) * h + self.alpha * self.phi(h @ A.T + b)
                states.append(h)
        if self.time_average:
            out = torch.stack(states).mean(0)
        else:
            out = states[-1]
        return out, states

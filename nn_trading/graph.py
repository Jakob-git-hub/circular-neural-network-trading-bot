"""Graph structure: adjacency matrix, lobe assignment, Dale tags, structural plasticity."""

from __future__ import annotations

import torch


class CircularGraph:
    """Weighted adjacency matrix with lobe structure, Dale tags, and prune/sprout plasticity.

    Parameters
    ----------
    n_nodes : int
        Total number of neurons.
    n_lobes : int
        Number of modules ("lobes"). Nodes are split contiguously across lobes.
    exc_ratio : float
        Fraction of neurons tagged excitatory (rest inhibitory — Dale's law).
    threshold : float
        Edge exists while |w| >= threshold; below it is treated as pruned.
    init_scale : float
        Initial weights ~ Uniform(-init_scale, init_scale).
    sparse_inter_lobe : float
        Probability of keeping an inter-lobe edge at init (1.0 = fully connected).
    """

    def __init__(
        self,
        n_nodes: int,
        n_lobes: int = 4,
        exc_ratio: float = 0.8,
        threshold: float = 0.05,
        init_scale: float = 0.5,
        sparse_inter_lobe: float = 0.2,
        device: str | torch.device = "cpu",
    ):
        self.n_nodes = n_nodes
        self.n_lobes = n_lobes
        self.threshold = threshold
        self.device = device

        # Adjacency weight matrix W in [-1, 1]
        self.W = torch.nn.Parameter(
            torch.empty(n_nodes, n_nodes, device=device).uniform_(-init_scale, init_scale)
        )
        self.b = torch.nn.Parameter(torch.zeros(n_nodes, device=device))

        # Lobes: contiguous blocks of nodes
        sizes = [n_nodes // n_lobes] * n_lobes
        remainder = n_nodes - sum(sizes)
        for i in range(remainder):
            sizes[i] += 1
        self.lobe_sizes = sizes
        self.lobe_id = torch.repeat_interleave(
            torch.arange(n_lobes, device=device),
            torch.tensor(sizes, device=device),
        )

        # Dale's law tags: +1 excitatory, -1 inhibitory
        n_exc = int(round(exc_ratio * n_nodes))
        tags = torch.ones(n_nodes, device=device)
        tags[n_exc:] = -1.0
        perm = torch.randperm(n_nodes, device=device)
        self.tags = tags[perm]

        # Connectivity mask: edge exists if |w| >= threshold
        self.register_buffer_like("mask", self._compute_mask())

        # Inter-lobe sparsity at init
        if sparse_inter_lobe < 1.0:
            self._apply_inter_lobe_sparsity(sparse_inter_lobe)

    # ------------------------------------------------------------------
    def _compute_mask(self) -> torch.Tensor:
        # 0 weight == no connection; any nonzero weight (including -1) is a valid edge.
        with torch.no_grad():
            return (self.W.abs() > 1e-12).float()

    def refresh_mask(self) -> None:
        # 0 == no connection. Recompute existence from nonzero weights and zero out
        # any pruned (mask==0) weights so W and mask stay consistent.
        with torch.no_grad():
            self.mask = self._compute_mask()
            self.W.data[self.mask == 0] = 0.0

    def _apply_inter_lobe_sparsity(self, p: float) -> None:
        with torch.no_grad():
            same_lobe = (self.lobe_id.unsqueeze(1) == self.lobe_id.unsqueeze(0)).float()
            keep = torch.bernoulli(
                torch.full((self.n_nodes, self.n_nodes), p, device=self.device)
            )
            # keep all intra-lobe edges, thin inter-lobe ones
            keep = same_lobe + (1 - same_lobe) * keep
            self.mask = self.mask * keep
            # enforce: masked-out edges have exactly zero weight
            self.W.data[self.mask == 0] = 0.0

    def scale_to_spectral_radius(self, radius: float) -> None:
        """Rescale W so its largest |eigenvalue| equals ``radius``.

        Keeps the recurrence from amplifying perturbations step after step.
        """
        with torch.no_grad():
            current = torch.linalg.eigvals(self.W).abs().max()
            if current > 0:
                self.W.mul_(radius / current)

    def constrain(self) -> None:
        """Restore the weight invariants: W in [-1, 1], exactly 0 where pruned."""
        with torch.no_grad():
            self.W.clamp_(-1.0, 1.0)
            self.W.mul_(self.mask)

    def masked_weights(self) -> torch.Tensor:
        """Adjacency actually used in dynamics: W * mask."""
        return self.W * self.mask

    # ------------------------------------------------------------------
    def connection_stats(self) -> dict[str, torch.Tensor]:
        """Per-node in-degree / out-degree counts from the mask."""
        out_deg = self.mask.sum(1)   # edges leaving each neuron
        in_deg = self.mask.sum(0)    # edges entering each neuron
        return {"out_deg": out_deg, "in_deg": in_deg}

    def unconnected_neurons(self, mode: str = "isolated") -> torch.Tensor:
        """Indices of neurons with few/no connections.

        Parameters
        ----------
        mode : {"isolated", "no_out", "no_in", "any"}
            - isolated: no incoming AND no outgoing edges
            - no_out:   no outgoing edges (sink)
            - no_in:    no incoming edges  (source)
            - any:      missing either incoming or outgoing
        """
        stats = self.connection_stats()
        out_deg = stats["out_deg"]
        in_deg = stats["in_deg"]
        if mode == "isolated":
            idx = (out_deg == 0) & (in_deg == 0)
        elif mode == "no_out":
            idx = out_deg == 0
        elif mode == "no_in":
            idx = in_deg == 0
        elif mode == "any":
            idx = (out_deg == 0) | (in_deg == 0)
        else:
            raise ValueError(f"unknown mode {mode}")
        return idx.nonzero(as_tuple=False).squeeze(1)

    def display_unconnected(self, mode: str = "isolated") -> None:
        """Print a readable summary of unconnected neurons."""
        idx = self.unconnected_neurons(mode)
        stats = self.connection_stats()
        out_deg = stats["out_deg"]
        in_deg = stats["in_deg"]
        total = self.n_nodes
        n = len(idx)
        print(f"Unconnected neurons ({mode}): {n}/{total}")
        if n > 0:
            for i in idx.tolist():
                print(f"  neuron {i:4d}  lobe {int(self.lobe_id[i]):2d}  "
                      f"out_deg {int(out_deg[i]):3d}  in_deg {int(in_deg[i]):3d}  "
                      f"tag {'E' if self.tags[i] > 0 else 'I'}")
        else:
            print("  (none)")



    def register_buffer_like(self, name: str, tensor: torch.Tensor) -> None:
        setattr(self, name, tensor)

    # ------------------------------------------------------------------
    def prune(self, min_strength: float | None = None) -> int:
        """Prune edges with |w| below threshold (or min_strength if given).
        Returns number of edges pruned in this call."""
        thr = self.threshold if min_strength is None else min_strength
        with torch.no_grad():
            newly = (self.mask > 0) & (self.W.abs() < thr)
            count = int(newly.sum().item())
            self.mask[newly] = 0.0
            self.W.data[newly] = 0.0
        return count

    def sprout(self, n_new_edges: int, init_scale: float | None = None) -> int:
        """Randomly add n_new_edges currently-pruned edges with small weights."""
        scale = init_scale if init_scale is not None else 0.05
        with torch.no_grad():
            candidates = (self.mask == 0).nonzero(as_tuple=False)
            if len(candidates) == 0:
                return 0
            n = min(n_new_edges, len(candidates))
            idx = torch.randperm(len(candidates), device=self.device)[:n]
            rows = candidates[idx, 0]
            cols = candidates[idx, 1]
            self.W.data[rows, cols] = torch.empty(n, device=self.device).uniform_(
                -scale, scale
            )
            self.mask[rows, cols] = 1.0
        return n

    def dale_penalty(self) -> torch.Tensor:
        """Soft Dale's law penalty: excitatory weights >= 0, inhibitory <= 0."""
        exc = self.tags > 0
        viol = torch.where(
            exc, torch.relu(-self.W), torch.relu(self.W)
        )  # exc wants w>=0, inh wants w<=0
        return viol.mean()

    def enforce_dale(self) -> None:
        """Hard Dale's law constraint: clamp outgoing weights per neuron tag.

        Excitatory neurons (tag +1): outgoing weights W[i, :] >= 0.
        Inhibitory neurons (tag -1): outgoing weights W[i, :] <= 0.
        Applied in-place to W and mask so pruned edges stay at exactly 0.
        """
        with torch.no_grad():
            exc = self.tags > 0  # [n] bool
            # clamp each row according to its neuron's Dale tag
            for i in range(self.n_nodes):
                if exc[i]:
                    self.W.data[i].clamp_(min=0.0)
                else:
                    self.W.data[i].clamp_(max=0.0)
            # keep W and mask consistent: zero-weight edges are pruned
            self.refresh_mask()


def make_block_graph(n_nodes: int, n_lobes: int = 4, **kwargs) -> CircularGraph:
    return CircularGraph(n_nodes=n_nodes, n_lobes=n_lobes, **kwargs)

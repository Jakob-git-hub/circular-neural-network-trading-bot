"""Can the network remember across bars?

The next return depends on the volume three bars ago (``recall``), or on that
times the last return (``recall_interaction``). No feature holds past volume, so
a model has to carry it itself. Compares the circular network with and without
carried state against a GRU, all trained on the same chunks.

    python scripts/evaluate_memory.py --seeds 10 11 12 --task recall
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_architecture import ic, make_data
from nn_trading.cnn import CircularNeuralNetwork

CHUNK = 32  # bars of gradient history
SKIP = 8    # first bars of each chunk are not scored: the state is still empty


class Gru(torch.nn.Module):
    def __init__(self, n_features: int, hidden: int = 128):
        super().__init__()
        self.gru = torch.nn.GRU(n_features, hidden, batch_first=True)
        self.head = torch.nn.Linear(hidden, 1)

    def forward_sequence(self, x, state=None):
        out, state = self.gru(x, state)
        return self.head(out)[..., 0], state


# (epochs, learning rate) per task, each the best found for that model on seeds
# 0 and 1. The circular network uses 8 steps per bar throughout.
SETTINGS = {
    "circular, no memory": {"recall": (15, 1e-3), "recall_interaction": (15, 1e-3)},
    "circular, carried state": {"recall": (15, 1e-3), "recall_interaction": (45, 3e-3)},
    "circular, gated state": {"recall": (15, 1e-3), "recall_interaction": (30, 3e-3)},
    "gru": {"recall": (10, 3e-3), "recall_interaction": (10, 1e-2)},
}


def build(name: str, n_features: int, steps: int):
    if name == "gru":
        return Gru(n_features)
    return CircularNeuralNetwork(
        n_nodes=128, n_lobes=4, n_features=n_features, steps=steps,
        spectral_radius=0.9,
        gate="multiply" if name == "circular, gated state" else None,
    )


def run(name, X, y, split, seed, steps=8, epochs=15, lr=1e-3) -> float:
    torch.manual_seed(seed)
    net = build(name, X.shape[1], steps)
    carry = name != "circular, no memory"

    def predict(x, state=None):
        if carry:
            return net.forward_sequence(x, state)[0]
        return net(x.flatten(0, 1))["return"].view(x.shape[:2])

    opt = torch.optim.Adam(net.parameters(), lr=lr)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    for _ in range(epochs):
        offset = int(torch.randint(CHUNK, ()))
        starts = torch.arange(offset, split - CHUNK + 1, CHUNK)
        for batch in starts[torch.randperm(len(starts))].split(4):
            idx = batch[:, None] + torch.arange(CHUNK)
            loss = ((predict(Xt[idx]) - yt[idx])[:, SKIP:] ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if isinstance(net, CircularNeuralNetwork):
                net.constrain_weights()
    with torch.no_grad():
        # one continuous pass, starting early enough to fill the state
        pred = predict(Xt[split - SKIP:][None])[0, SKIP:].numpy()
    return ic(pred, y[split:])


MODELS = list(SETTINGS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[10, 11, 12])
    ap.add_argument("--task", choices=["recall", "recall_interaction"], default="recall")
    ap.add_argument("--n-bars", type=int, default=4000)
    args = ap.parse_args()

    scores = {m: [] for m in MODELS}
    for seed in args.seeds:
        X, y, split = make_data("expanded", seed, args.n_bars, 0.0, args.task)
        for name in MODELS:
            epochs, lr = SETTINGS[name][args.task]
            scores[name].append(run(name, X, y, split, seed, epochs=epochs, lr=lr))
        print(f"seed {seed} " + " ".join(f"{scores[m][-1]:+.3f}" for m in MODELS),
              flush=True)

    print(f"\n{args.task}: out-of-sample IC, mean of {len(args.seeds)} seeds")
    for name, vals in scores.items():
        print(f"  {name:>24}: {np.mean(vals):+.4f}  "
              f"[{' '.join(f'{v:+.3f}' for v in vals)}]")


if __name__ == "__main__":
    main()

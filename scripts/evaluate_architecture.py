"""Do architecture changes improve out-of-sample prediction?

Trains each variant on the first part of a synthetic series with a known lag-1
signal and reports the information coefficient (IC, correlation of prediction
with the next return) on the later, unseen part. A ridge regression on the same
features is the linear reference.

    python scripts/evaluate_architecture.py --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nn_trading.cnn import CircularNeuralNetwork
from nn_trading.data import FeatureBuilder as BasicFeatures
from nn_trading.data import synthetic_ohlcv
from nn_trading.features import FeatureBuilder as ExpandedFeatures

# name -> (feature set, network keyword arguments)
VARIANTS = {
    "baseline": ("basic", {}),
    "radius": ("basic", {"spectral_radius": 0.9}),
    "features": ("expanded", {}),
    "features+radius": ("expanded", {"spectral_radius": 0.9}),
}
BUILDERS = {"basic": BasicFeatures, "expanded": ExpandedFeatures}
BURN_IN = 60  # rolling features are not meaningful before this


def make_data(kind: str, seed: int, n_bars: int, predictability: float):
    ohlcv = synthetic_ohlcv(n_bars=n_bars, seed=seed, predictability=predictability)
    close = ohlcv["close"]
    fb = BUILDERS[kind]()
    X = np.stack([
        fb.update({k: float(v[t]) for k, v in ohlcv.items()})
        for t in range(n_bars - 1)
    ])[BURN_IN:]
    y = (close[1:] / close[:-1] - 1.0)[BURN_IN:]
    split = int(len(y) * 2 / 3)
    # standardize with training statistics only
    mu, sd = X[:split].mean(0), X[:split].std(0) + 1e-8
    X = np.clip((X - mu) / sd, -5.0, 5.0).astype(np.float32)
    y = ((y - y[:split].mean()) / y[:split].std()).astype(np.float32)
    return X, y, split


def ic(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(pred, y)[0, 1]) if pred.std() > 0 else 0.0


def ridge_ic(X, y, split, lam: float = 10.0) -> float:
    A, b = X[:split], y[:split]
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ b)
    return ic(X[split:] @ w, y[split:])


def network_ic(X, y, split, kwargs, seed, nodes=128, epochs=15, batch=128, lr=1e-3):
    torch.manual_seed(seed)
    net = CircularNeuralNetwork(
        n_nodes=nodes, n_lobes=4, n_features=X.shape[1], steps=8, **kwargs
    )
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    for _ in range(epochs):
        for idx in torch.randperm(split).split(batch):
            loss = ((net(Xt[idx])["return"] - yt[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            net.constrain_weights()
    with torch.no_grad():
        return ic(net(Xt[split:])["return"].numpy(), y[split:])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-bars", type=int, default=4000)
    ap.add_argument("--predictability", type=float, default=5.0)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    args = ap.parse_args()

    scores: dict[str, list[float]] = {}
    for seed in args.seeds:
        t0 = time.time()
        data = {
            k: make_data(k, seed, args.n_bars, args.predictability) for k in BUILDERS
        }
        for kind in BUILDERS:
            scores.setdefault(f"ridge ({kind})", []).append(ridge_ic(*data[kind]))
        for name in args.variants:
            kind, kwargs = VARIANTS[name]
            scores.setdefault(name, []).append(network_ic(*data[kind], kwargs, seed))
        print(f"seed {seed} done ({time.time() - t0:.0f}s)", flush=True)

    print(f"\nout-of-sample IC, mean of {len(args.seeds)} seeds")
    for name, vals in scores.items():
        print(f"  {name:>24}: {np.mean(vals):+.4f}  "
              f"[{' '.join(f'{v:+.3f}' for v in vals)}]")


if __name__ == "__main__":
    main()

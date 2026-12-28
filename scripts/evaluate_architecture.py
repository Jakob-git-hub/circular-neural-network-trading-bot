"""Do architecture changes improve out-of-sample prediction?

Trains each variant on the first part of a synthetic series with a known lag-1
signal and reports the information coefficient (IC, correlation of prediction
with the next return) on the later, unseen part. A ridge regression on the same
features is the linear reference.

A small MLP, trained with the same budget, shows whether the graph adds anything
beyond being nonlinear. ``--task square`` and ``--task interaction`` use signals
that a linear model cannot capture.

    python scripts/evaluate_architecture.py --seeds 0 1 2 --task square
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
LAG = 3
BURN_IN = 60  # rolling features are not meaningful before this


def nonlinear_ohlcv(task: str, seed: int, n_bars: int, strength: float = 0.25):
    """Next return depends nonlinearly on the current bar.

    ``square``: on the squared last return. ``interaction``: on the last return
    times the last volume. ``strength`` is the best achievable IC, approximately.
    """
    rng = np.random.default_rng(seed)
    vol = 0.01
    volume = rng.uniform(100, 1000, n_bars)
    v = (volume - 550.0) / 260.0  # roughly zero mean, unit variance
    noise = rng.standard_normal(n_bars)
    ret = np.zeros(n_bars)
    for t in range(1, n_bars):
        z = ret[t - 1] / vol
        if task == "square":
            f = (z * z - 1.0) / np.sqrt(2.0)
        elif task == "interaction":
            f = z * v[t - 1]
        else:
            # memory tasks: volume from LAG bars before the current one, which
            # no feature contains
            past = v[t - 1 - LAG] if t - 1 >= LAG else 0.0
            f = past if task == "recall" else z * past
        # clipped so that the recursion cannot run away
        f = float(np.clip(f, -3.0, 3.0))
        ret[t] = vol * (strength * f + np.sqrt(1.0 - strength**2) * noise[t])
    close = 100.0 * np.cumprod(1.0 + ret)
    spread = rng.uniform(0.0005, 0.002, n_bars)
    return {
        "open": np.concatenate([[close[0]], close[:-1]]),
        "high": close * (1 + spread),
        "low": close * (1 - spread),
        "close": close,
        "volume": volume,
    }


def make_data(kind: str, seed: int, n_bars: int, predictability: float, task: str):
    if task == "linear":
        ohlcv = synthetic_ohlcv(n_bars=n_bars, seed=seed, predictability=predictability)
    else:
        # the memory tasks use a stronger signal: at 0.25 even a GRU barely learns
        strength = 0.5 if task.startswith("recall") else 0.25
        ohlcv = nonlinear_ohlcv(task, seed, n_bars, strength)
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


def _train_ic(net, forward, X, y, split, epochs, batch, lr) -> float:
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    for _ in range(epochs):
        for idx in torch.randperm(split).split(batch):
            loss = ((forward(Xt[idx]) - yt[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if isinstance(net, CircularNeuralNetwork):
                net.constrain_weights()
    with torch.no_grad():
        return ic(forward(Xt[split:]).numpy(), y[split:])


def network_ic(X, y, split, kwargs, seed, nodes=128, epochs=15, batch=128, lr=1e-3):
    torch.manual_seed(seed)
    net = CircularNeuralNetwork(
        n_nodes=nodes, n_lobes=4, n_features=X.shape[1], steps=8, **kwargs
    )
    return _train_ic(net, lambda x: net(x)["return"], X, y, split, epochs, batch, lr)


def mlp_ic(X, y, split, seed, epochs=15, batch=128, lr=1e-3):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(X.shape[1], 64), torch.nn.ReLU(),
        torch.nn.Linear(64, 32), torch.nn.ReLU(),
        torch.nn.Linear(32, 1),
    )
    return _train_ic(net, lambda x: net(x)[:, 0], X, y, split, epochs, batch, lr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-bars", type=int, default=4000)
    ap.add_argument("--predictability", type=float, default=5.0)
    ap.add_argument("--task", choices=["linear", "square", "interaction"], default="linear")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    args = ap.parse_args()

    scores: dict[str, list[float]] = {}
    for seed in args.seeds:
        t0 = time.time()
        data = {
            k: make_data(k, seed, args.n_bars, args.predictability, args.task)
            for k in BUILDERS
        }
        for kind in BUILDERS:
            scores.setdefault(f"ridge ({kind})", []).append(ridge_ic(*data[kind]))
        scores.setdefault("mlp (expanded)", []).append(
            mlp_ic(*data["expanded"], seed, epochs=args.epochs)
        )
        for name in args.variants:
            kind, kwargs = VARIANTS[name]
            scores.setdefault(name, []).append(
                network_ic(*data[kind], kwargs, seed, epochs=args.epochs)
            )
        print(f"seed {seed} done ({time.time() - t0:.0f}s)", flush=True)

    print(f"\nout-of-sample IC, mean of {len(args.seeds)} seeds")
    for name, vals in scores.items():
        print(f"  {name:>24}: {np.mean(vals):+.4f}  "
              f"[{' '.join(f'{v:+.3f}' for v in vals)}]")


if __name__ == "__main__":
    main()

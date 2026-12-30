"""Walk-forward test on real price data.

Each model trains on everything before a test block, predicts that block, and
the window then grows (four blocks, the last 60% of each series). Settings come
from the synthetic experiments; nothing is tuned on this data.

    python scripts/fetch_real_data.py data/
    python scripts/evaluate_real.py data/SP500.csv --out results/SP500.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_memory import CHUNK, SKIP, Gru
from nn_trading.backtest import CircularBacktest
from nn_trading.cnn import CircularNeuralNetwork
from nn_trading.data import load_csv_ohlcv
from nn_trading.features import FeatureBuilder

COST = 0.0015  # per unit of position changed, the repository default
BURN_IN = 60
BLOCKS = [0.4, 0.55, 0.7, 0.85, 1.0]
EPOCHS = {"mlp": 15, "circular": 15, "circular memory": 15,
          "circular gated": 15, "gru": 10}


def prepare(path):
    ohlcv = load_csv_ohlcv(path)
    close = ohlcv["close"]
    fb = FeatureBuilder()
    X = np.stack([
        fb.update({k: float(v[t]) for k, v in ohlcv.items()})
        for t in range(len(close) - 1)
    ])[BURN_IN:]
    return ohlcv, X, (close[1:] / close[:-1] - 1.0)[BURN_IN:]


def fit_network(name, X, y, split, seed):
    """Train on the first ``split`` bars; return predictions for every row of X."""
    torch.manual_seed(seed)
    n = X.shape[1]
    carry = name in ("circular memory", "circular gated", "gru")
    if name == "mlp":
        net = torch.nn.Sequential(
            torch.nn.Linear(n, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1),
        )
    elif name == "gru":
        net = Gru(n)
    else:
        net = CircularNeuralNetwork(
            n_nodes=128, n_lobes=4, n_features=n, steps=8, spectral_radius=0.9,
            gate="multiply" if name == "circular gated" else None,
        )

    def predict(x):  # x: [bars, n] or, when carrying state, [batch, bars, n]
        if carry:
            return net.forward_sequence(x)[0]
        return net(x)[:, 0] if name == "mlp" else net(x)["return"]

    lr = 3e-3 if name == "gru" else 1e-3
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    for _ in range(EPOCHS[name]):
        if carry:
            starts = torch.arange(int(torch.randint(CHUNK, ())), split - CHUNK + 1, CHUNK)
            batches = [b[:, None] + torch.arange(CHUNK)
                       for b in starts[torch.randperm(len(starts))].split(4)]
        else:
            batches = torch.randperm(split).split(128)
        for idx in batches:
            err = predict(Xt[idx]) - yt[idx]
            loss = ((err[:, SKIP:] if carry else err) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if isinstance(net, CircularNeuralNetwork):
                net.constrain_weights()
    with torch.no_grad():
        return (predict(Xt[None])[0] if carry else predict(Xt)).numpy()


def ridge(X, y, split, lam=10.0):
    A, b = X[:split], y[:split]
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ b)
    return X @ w


def walk_forward(model, X, ret, seed):
    """Out-of-sample signal (prediction in units of its training std)."""
    signal = []
    edges = [int(len(ret) * f) for f in BLOCKS]
    for start, end in zip(edges[:-1], edges[1:]):
        # all scaling uses training bars only
        mu, sd = X[:start].mean(0), X[:start].std(0) + 1e-8
        Z = np.clip((X[:end] - mu) / sd, -5.0, 5.0).astype(np.float32)
        y = ((ret[:end] - ret[:start].mean()) / ret[:start].std()).astype(np.float32)
        pred = (ridge(Z, y, start) if model == "ridge"
                else fit_network(model, Z, y, start, seed))
        signal.append(pred[start:] / (pred[SKIP:start].std() + 1e-8))
    return np.concatenate(signal), edges[0]


def metrics(signal, position, ret):
    turnover = np.abs(np.diff(position, prepend=0.0))
    net = position * ret - COST * turnover
    sharpe = lambda p: float(p.mean() / (p.std() + 1e-12))  # per bar
    ic = float(np.corrcoef(signal, ret)[0, 1]) if signal.std() > 0 else 0.0
    return {"ic": ic, "gross": sharpe(position * ret), "net": sharpe(net),
            "turnover": float(turnover.mean())}


def online(ohlcv, ret, first, seed, **kwargs):
    """The repository's own bar-by-bar backtest, scored on the same test bars."""
    torch.manual_seed(seed)
    bt = CircularBacktest(n_nodes=128, **kwargs)
    bt.run(ohlcv)
    s = slice(BURN_IN + first, None)
    position = np.array(bt.positions)[s]
    return metrics(np.array(bt.predictions)[s], position, ret[first:])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out")
    ap.add_argument("--signals", help="save offline signals here (.npz)")
    ap.add_argument("--skip-online", action="store_true")
    args = ap.parse_args()
    ohlcv, X, ret = prepare(args.csv)
    first = int(len(ret) * BLOCKS[0])
    test = ret[first:]

    results = {"test_bars": len(test),
               "buy and hold": metrics(np.zeros(len(test)), np.ones(len(test)), test)}
    signal, _ = walk_forward("ridge", X, ret, 0)
    saved = {"ret": test, "ridge/0": signal}
    results["ridge"] = metrics(signal, np.tanh(signal), test)
    for model in EPOCHS:
        runs = []
        for seed in args.seeds:
            signal, _ = walk_forward(model, X, ret, seed)
            runs.append(metrics(signal, np.tanh(signal), test))
            saved[f"{model}/{seed}"] = signal
        results[model] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        print(model, results[model], flush=True)
    if args.signals:
        Path(args.signals).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.signals, **saved)
    variants = [] if args.skip_online else [
        ("online default", {}),
        ("online new", {"features": "expanded", "spectral_radius": 0.9})]
    for name, kwargs in variants:
        runs = [online(ohlcv, ret, first, s, **kwargs) for s in args.seeds]
        results[name] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        print(name, results[name], flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

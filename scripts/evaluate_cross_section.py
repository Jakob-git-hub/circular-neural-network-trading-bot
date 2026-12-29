"""Rank many assets against each other, using other markets as extra inputs.

Each day a model scores every ETF for its return over the next ``horizon`` days
relative to the others. The portfolio is long the high scores and short the low
ones (dollar neutral, total size 1), with 1/horizon of it renewed each day.

Walk-forward: a model is refitted every two years on all earlier data, leaving a
gap of ``horizon`` days so training targets do not reach into the test period.

    python scripts/fetch_etf_panel.py data/etf_panel.csv
    python scripts/evaluate_cross_section.py data/etf_panel.csv --model circular \
        --horizon 5 --context --out results/circular.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nn_trading.cnn import CircularNeuralNetwork

RETURN_DAYS = (1, 5, 21, 63, 126, 252)
# other markets shown to every asset: (ticker, days)
CONTEXT = [("SPY", 5), ("SPY", 21), ("TLT", 21), ("GLD", 21), ("UUP", 21),
           ("USO", 21), ("HYG", 21), ("EEM", 21)]
FIRST_TEST_YEAR = 2013
REFIT_YEARS = 2


def load(path):
    panel = pd.read_csv(path, parse_dates=["date"])
    close = panel.pivot(index="date", columns="ticker", values="close").dropna()
    volume = panel.pivot(index="date", columns="ticker", values="volume").loc[close.index]
    return close, volume


def across_assets(frame: pd.DataFrame) -> pd.DataFrame:
    """Z-score each day across assets."""
    return frame.sub(frame.mean(axis=1), axis=0).div(frame.std(axis=1) + 1e-12, axis=0)


def build(close, volume, horizon, context):
    """Features [days, assets, k], target [days, assets], and raw next-day returns.

    Row t uses closes up to day t only. The target covers t to t+horizon.
    """
    daily = close.pct_change()
    vol = daily.rolling(21).std()
    frames = [across_assets(close.pct_change(n)) for n in RETURN_DAYS]
    frames += [across_assets(daily.rolling(n).sum() / (vol + 1e-12)) for n in (5, 21)]
    frames.append(across_assets(vol))
    logv = np.log(volume)
    frames.append(across_assets((logv - logv.rolling(63).mean()) / (logv.rolling(63).std() + 1e-12)))
    X = np.stack([f.to_numpy() for f in frames], axis=2)
    if context:
        shared = [close[t].pct_change(n) for t, n in CONTEXT]
        shared.append(daily["SPY"].rolling(21).std())
        common = np.stack([s.to_numpy() for s in shared], axis=1)
        X = np.concatenate(
            [X, np.repeat(common[:, None, :], close.shape[1], axis=1)], axis=2)
    target = across_assets(close.shift(-horizon) / close - 1.0).to_numpy()
    next_day = (close.shift(-1) / close - 1.0).to_numpy()
    return X.astype(np.float32), target.astype(np.float32), next_day


def network(model, n_features):
    if model == "mlp":
        net = torch.nn.Sequential(
            torch.nn.Linear(n_features, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
        return net, lambda x: net(x)[:, 0]
    net = CircularNeuralNetwork(
        n_nodes=128, n_lobes=4, n_features=n_features, steps=8, spectral_radius=0.9)
    return net, lambda x: net(x)["return"]


def fit_predict(model, X_train, y_train, X_test, seed, epochs=5, batch=512):
    """X_train [rows, k], X_test [days, assets, k] -> scores [days, assets]."""
    days, assets, k = X_test.shape
    flat = X_test.reshape(-1, k)
    if model == "ridge":
        w = np.linalg.solve(X_train.T @ X_train + 100.0 * np.eye(k), X_train.T @ y_train)
        return (flat @ w).reshape(days, assets)
    torch.manual_seed(seed)
    net, forward = network(model, k)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt, yt = torch.from_numpy(X_train), torch.from_numpy(y_train)
    for _ in range(epochs):
        for idx in torch.randperm(len(yt)).split(batch):
            loss = ((forward(Xt[idx]) - yt[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if isinstance(net, CircularNeuralNetwork):
                net.constrain_weights()
    with torch.no_grad():
        return forward(torch.from_numpy(flat)).numpy().reshape(days, assets)


def folds(dates, horizon):
    """(train row indices end, test slice) pairs with a ``horizon``-day gap."""
    out = []
    for year in range(FIRST_TEST_YEAR, dates[-1].year + 1, REFIT_YEARS):
        start = dates.searchsorted(pd.Timestamp(year, 1, 1))
        end = dates.searchsorted(pd.Timestamp(year + REFIT_YEARS, 1, 1))
        # the last row has no next day to trade into
        end = min(end, len(dates) - 1)
        out.append((start - horizon, slice(start, end)))
    return out


def walk_forward(model, X, y, dates, horizon, seed):
    """Out-of-sample scores for every test day, [days, assets]."""
    warmup = max(RETURN_DAYS)
    scores = []
    for train_end, test in folds(dates, horizon):
        train = X[warmup:train_end].reshape(-1, X.shape[2])
        mu, sd = train.mean(0), train.std(0) + 1e-8
        scale = lambda a: np.clip((a - mu) / sd, -5.0, 5.0).astype(np.float32)
        scores.append(fit_predict(
            model, scale(train), y[warmup:train_end].reshape(-1), scale(X[test]), seed))
    return np.concatenate(scores)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--model", choices=["ridge", "mlp", "circular"], required=True)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--context", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    close, volume = load(args.csv)
    X, y, _ = build(close, volume, args.horizon, args.context)
    seeds = args.seeds[:1] if args.model == "ridge" else args.seeds
    scores = np.stack([
        walk_forward(args.model, X, y, close.index, args.horizon, s) for s in seeds
    ])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, scores=scores, horizon=args.horizon)
    print("saved", args.out, scores.shape)


if __name__ == "__main__":
    main()

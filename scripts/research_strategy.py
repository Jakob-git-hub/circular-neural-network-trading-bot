"""Research-based indicators, training objectives and portfolios, walk-forward.

Two tasks on a panel of ETFs:
  cs  rank assets against each other (long the top, short the bottom)
  ts  time-series momentum: a position in each asset, scaled by its volatility

Objectives: ``mse`` (forecast the 20-day return), ``rank`` (learning to rank,
Poh et al. 2020; cs only) and ``sharpe`` (maximise the portfolio's Sharpe ratio
after costs, Lim et al. 2019). Networks stop early on the last 15% of each
training window.

    python scripts/fetch_etf_panel.py data/core.csv
    python scripts/research_strategy.py data --task ts --model mlp --loss sharpe \
        --out results/ts_mlp.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

from evaluate_cross_section import build as previous_features
from nn_trading import indicators as ind
from nn_trading.cnn import CircularNeuralNetwork

GROUPS = ("residual", "overnight", "range", "peers")
HOLD_TARGET = 20      # days ahead for the mse and rank targets
TRAIN_COST = 0.0005   # cost charged inside the sharpe objective
TARGET_VOL = 0.10     # annualized, per asset, for time-series positions
BLOCK = 64            # consecutive days per training block


def load_panel(folder, universes):
    """Close and volume for the named universe files, plus macro series."""
    parts = [pd.read_csv(Path(folder) / f"{u}.csv", parse_dates=["date"]) for u in universes]
    panel = pd.concat(parts).drop_duplicates(["date", "ticker"])
    close = panel.pivot(index="date", columns="ticker", values="close").dropna()
    volume = panel.pivot(index="date", columns="ticker", values="volume").loc[close.index]
    read = lambda name, field: (
        pd.read_csv(Path(folder) / f"{name}.csv", parse_dates=["date"])
        .pivot(index="date", columns="ticker", values=field)
        .reindex(close.index).ffill())
    return close, volume, read("core", "close")[list(ind.BETA_TO)], read("macro", "close")


def load_prices(folder, universes, close):
    """Open, high and low on the same dates and columns as ``close``."""
    parts = [pd.read_csv(Path(folder) / f"{u}.csv", parse_dates=["date"]) for u in universes]
    panel = pd.concat(parts).drop_duplicates(["date", "ticker"])
    return {f: panel.pivot(index="date", columns="ticker", values=f)
            .loc[close.index, close.columns] for f in ("open", "high", "low")}


def zscore(frame):
    return frame.sub(frame.mean(axis=1), axis=0).div(frame.std(axis=1) + 1e-12, axis=0)


def extra_frames(groups, close, markets, prices):
    """The engineered feature groups; ``prices`` holds open, high and low."""
    frames = {}
    for group in groups:
        if group == "residual":
            frames.update(ind.residual_features(close, markets["SPY"]))
        elif group == "overnight":
            frames.update(ind.overnight_features(prices["open"], close))
        elif group == "range":
            frames.update(ind.range_features(prices["high"], prices["low"], close))
        elif group == "peers":
            frames.update(ind.peer_features(close))
        else:
            raise ValueError(f"unknown feature group {group}")
    return frames


def make_features(close, volume, markets, macro, kind, groups=(), prices=None):
    """[days, assets, k], raw scale; NaN where history is too short."""
    if kind == "previous":
        return previous_features(close, volume, 20, False)[0]
    frames = ind.asset_features(close, volume, markets, macro["^VIX"])
    frames.update(extra_frames(groups, close, markets, prices))
    layers = [f.to_numpy() for f in frames.values()]
    layers += [zscore(f).to_numpy() for f in frames.values()]
    common = ind.market_features(macro).to_numpy()
    layers += [np.repeat(common[:, [j]], close.shape[1], axis=1)
               for j in range(common.shape[1])]
    return np.stack(layers, axis=2).astype(np.float32)


# how far ahead each kind of target looks, in days
TARGET_DAYS = {"return": (HOLD_TARGET,), "risk": (HOLD_TARGET,), "multi": (5, 20, 60)}


def make_targets(close, task, target="return"):
    """``risk`` ranks return per unit of volatility; ``multi`` averages that
    over several horizons. Both affect the cs task only."""
    vol = ind.ex_ante_vol(close)
    ahead = close.shift(-HOLD_TARGET) / close - 1.0
    if task == "ts":
        y = (ahead / (vol * np.sqrt(HOLD_TARGET))).clip(-5, 5)
    elif target == "return":
        y = zscore(ahead)
    else:
        parts = [zscore((close.shift(-h) / close - 1.0) / (vol * np.sqrt(h)))
                 for h in TARGET_DAYS[target]]
        y = sum(parts) / len(parts)
    next_day = close.shift(-1) / close - 1.0
    return (y.to_numpy().astype(np.float32), next_day.to_numpy().astype(np.float32),
            vol.to_numpy().astype(np.float32))


def weights(scores, vol, task):
    """Scores [days, assets] -> portfolio weights (works inside the loss)."""
    inv = 1.0 / (vol + 1e-4)
    if task == "ts":
        leverage = (TARGET_VOL / np.sqrt(252) * inv).clamp(max=10.0)
        return torch.tanh(scores) * leverage / scores.shape[1]
    s = scores - scores.mean(1, keepdim=True)
    w = s * inv / inv.mean(1, keepdim=True)   # less money in volatile assets
    w = w - w.mean(1, keepdim=True)
    return w / (w.abs().sum(1, keepdim=True) + 1e-8)


def loss_fn(kind, task, scores, y, next_day, vol):
    if kind == "mse":
        return ((scores - y) ** 2).mean()
    if kind == "rank":
        return -(torch.softmax(y, 1) * torch.log_softmax(scores, 1)).sum(1).mean()
    w = weights(scores, vol, task)
    traded = (w[1:] - w[:-1]).abs().sum(1)
    r = (w * next_day).sum(1)[1:] - TRAIN_COST * traded
    return -r.mean() / (r.std() + 1e-8)


def fit_predict(model, loss, task, X, y, next_day, vol, train_end, test, seed,
                max_epochs=20, patience=5):
    """Train on days [252, train_end), return scores for the ``test`` slice."""
    assets, k = X.shape[1], X.shape[2]
    if model in ("ridge", "trees"):
        A, b = X[252:train_end].reshape(-1, k), y[252:train_end].reshape(-1)
        B = X[test].reshape(-1, k)
        if model == "ridge":
            w = np.linalg.solve(A.T @ A + 100.0 * np.eye(k), A.T @ b)
            out = B @ w
        else:
            from sklearn.ensemble import HistGradientBoostingRegressor
            tree = HistGradientBoostingRegressor(
                max_depth=3, learning_rate=0.03, max_iter=200, min_samples_leaf=500,
                l2_regularization=1.0, random_state=seed, early_stopping=False)
            out = tree.fit(A, b).predict(B)
        return out.reshape(-1, assets)

    torch.manual_seed(seed)
    if model == "mlp":
        net = torch.nn.Sequential(
            torch.nn.Linear(k, 64), torch.nn.ReLU(), torch.nn.Dropout(0.2),
            torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
        forward = lambda x: net(x)[..., 0]
    else:
        net = CircularNeuralNetwork(n_nodes=128, n_lobes=4, n_features=k, steps=8,
                                    spectral_radius=0.9)
        forward = lambda x: net(x.reshape(-1, k))["return"].view(x.shape[:-1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    T = [torch.from_numpy(a) for a in (X, y, next_day, vol)]
    batch_loss = lambda s, e: loss_fn(
        loss, task, forward(T[0][s:e]), T[1][s:e], T[2][s:e], T[3][s:e])
    split = int(252 + 0.85 * (train_end - 252))
    best, best_state, waited = np.inf, None, 0
    for _ in range(max_epochs):
        net.train()
        offset = int(torch.randint(BLOCK, ()))
        starts = np.arange(252 + offset, split - HOLD_TARGET - BLOCK, BLOCK)
        for s in starts[torch.randperm(len(starts)).numpy()]:
            value = batch_loss(s, s + BLOCK)
            opt.zero_grad()
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if model == "circular":
                net.constrain_weights()
        net.eval()
        with torch.no_grad():
            val = float(batch_loss(split, train_end))
        if val < best - 1e-4:
            best, waited = val, 0
            best_state = [p.detach().clone() for p in net.parameters()]
        else:
            waited += 1
            if waited >= patience:
                break
    with torch.no_grad():
        for p, saved in zip(net.parameters(), best_state):
            p.copy_(saved)
        net.eval()
        return forward(T[0][test]).numpy()


def walk_forward(model, loss, task, X, y, next_day, vol, dates, first_year, last_year, seed,
                 gap=HOLD_TARGET):
    """Refit every two years on all earlier days; return (scores, first test row)."""
    scores, first = [], None
    stop = min(dates.searchsorted(pd.Timestamp(last_year + 1, 1, 1)), len(dates) - 1)
    for year in range(first_year, last_year + 1, 2):
        start = dates.searchsorted(pd.Timestamp(year, 1, 1))
        end = min(dates.searchsorted(pd.Timestamp(year + 2, 1, 1)), stop)
        first = start if first is None else first
        train_end = start - gap   # targets must not reach the test days
        train = X[252:train_end].reshape(-1, X.shape[2])
        mu, sd = np.nanmean(train, 0), np.nanstd(train, 0) + 1e-8
        Z = np.nan_to_num(np.clip((X[:end] - mu) / sd, -5, 5)).astype(np.float32)
        clean = lambda a: np.nan_to_num(a[:end]).astype(np.float32)
        scores.append(fit_predict(model, loss, task, Z, clean(y), clean(next_day),
                                  clean(vol), train_end, slice(start, end), seed))
    return np.concatenate(scores), first


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--task", choices=["cs", "ts"], required=True)
    ap.add_argument("--model", choices=["ridge", "trees", "mlp", "circular"], required=True)
    ap.add_argument("--loss", choices=["mse", "rank", "sharpe"], default="mse")
    ap.add_argument("--target", choices=list(TARGET_DAYS), default="return")
    ap.add_argument("--features", choices=["research", "previous"], default="research")
    ap.add_argument("--groups", nargs="*", choices=GROUPS, default=[])
    ap.add_argument("--train-universe", nargs="+", default=["core"])
    ap.add_argument("--eval-universe", default="core")
    ap.add_argument("--years", type=int, nargs=2, default=[2013, 2019])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    universes = list(dict.fromkeys(args.train_universe + [args.eval_universe]))
    close, volume, markets, macro = load_panel(args.folder, universes)
    prices = load_prices(args.folder, universes, close) if args.groups else None
    X = make_features(close, volume, markets, macro, args.features, args.groups, prices)
    y, next_day, vol = make_targets(close, args.task, args.target)
    keep = pd.read_csv(Path(args.folder) / f"{args.eval_universe}.csv")["ticker"].unique()
    columns = np.flatnonzero(close.columns.isin(keep))
    seeds = args.seeds[:1] if args.model == "ridge" else args.seeds
    scores = []
    for seed in seeds:
        s, first = walk_forward(args.model, args.loss, args.task, X, y, next_day, vol,
                                close.index, *args.years, seed,
                                gap=max(TARGET_DAYS[args.target]))
        scores.append(s[:, columns])
    n = len(scores[0])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out, scores=np.stack(scores), task=args.task, loss=args.loss,
        next_day=np.nan_to_num(next_day[first:first + n][:, columns]),
        vol=np.nan_to_num(vol[first:first + n][:, columns]),
        dates=close.index[first:first + n].astype("int64").to_numpy())
    print("saved", args.out)


if __name__ == "__main__":
    main()

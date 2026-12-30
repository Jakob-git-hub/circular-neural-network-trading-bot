"""Score the portfolios built from evaluate_cross_section.py outputs.

    python scripts/report_cross_section.py data/etf_panel.csv results/*.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_cross_section import FIRST_TEST_YEAR, load

COSTS_BP = (2, 5, 15)


def weights(scores: np.ndarray, horizon: int) -> np.ndarray:
    """Dollar-neutral weights of total size 1, held for ``horizon`` days."""
    w = scores - scores.mean(axis=1, keepdims=True)
    w = w / (np.abs(w).sum(axis=1, keepdims=True) + 1e-12)
    return pd.DataFrame(w).rolling(horizon, min_periods=1).mean().to_numpy()


def portfolio(w, next_day, cost_bp, delay=0):
    """Daily net returns. ``delay`` trades that many days after the signal."""
    if delay:
        w = np.concatenate([np.zeros((delay, w.shape[1])), w[:-delay]])
    traded = np.abs(np.diff(w, axis=0, prepend=np.zeros((1, w.shape[1])))).sum(1)
    return (w * next_day).sum(1) - cost_bp * 1e-4 * traded


def sharpe(r) -> float:
    return float(np.mean(r) / (np.std(r) + 1e-12) * np.sqrt(252))


def rank_ic(scores, forward, step):
    """Mean daily rank correlation and its t-statistic on non-overlapping days."""
    a = pd.DataFrame(scores).rank(axis=1)
    b = pd.DataFrame(forward).rank(axis=1)
    daily = a.corrwith(b, axis=1).to_numpy()
    daily = daily[np.isfinite(daily)]
    sample = daily[::step]
    t = sample.mean() / (sample.std() / np.sqrt(len(sample)))
    return float(daily.mean()), float(t)


def evaluate(scores, horizon, close, market):
    """``scores`` [days, assets] for the days starting at the first test day."""
    start = close.index.searchsorted(pd.Timestamp(FIRST_TEST_YEAR, 1, 1))
    n = len(scores)
    next_day = (close.shift(-1) / close - 1.0).to_numpy()[start:start + n]
    forward = (close.shift(-horizon) / close - 1.0).to_numpy()[start:start + n]
    ic, t = rank_ic(scores, forward, horizon)
    w = weights(scores, horizon)
    half = n // 2
    row = {"ic": ic, "t": t,
           "gross": sharpe(portfolio(w, next_day, 0))}
    for c in COSTS_BP:
        row[f"net{c}"] = sharpe(portfolio(w, next_day, c))
    row["late5"] = sharpe(portfolio(w, next_day, 5, delay=1))
    net = portfolio(w, next_day, 5)
    row["1st"], row["2nd"] = sharpe(net[:half]), sharpe(net[half:])
    row["spy_corr"] = float(np.corrcoef(net, market[start:start + n])[0, 1])
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()
    close, _ = load(args.csv)
    start = close.index.searchsorted(pd.Timestamp(FIRST_TEST_YEAR, 1, 1))
    market = (close["SPY"].shift(-1) / close["SPY"] - 1.0).to_numpy()

    rows = {}
    for f in args.files:
        data = np.load(f)
        s = data["scores"]  # [seeds, days, assets]
        s = (s - s.mean(2, keepdims=True)) / (s.std(2, keepdims=True) + 1e-12)
        rows[Path(f).stem] = evaluate(s.mean(0), int(data["horizon"]), close, market)
    n = len(s[0])
    rules = {"momentum 12-1": close.shift(21) / close.shift(252) - 1.0,
             "reversal 5d": -close.pct_change(5)}
    for name, signal in rules.items():
        for h in (5, 20):
            rows[f"{name}, {h}"] = evaluate(
                signal.to_numpy()[start:start + n], h, close, market)

    print(f"{close.shape[1]} assets, {close.index[start].date()} to "
          f"{close.index[start + n - 1].date()}; "
          f"SPY buy and hold Sharpe {sharpe(market[start:start + n]):+.2f}\n")
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:+.3f}"))


if __name__ == "__main__":
    main()

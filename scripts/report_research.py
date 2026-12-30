"""Sharpe ratios for research_strategy.py outputs, plus simple benchmarks.

    python scripts/report_research.py results/*.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

from research_strategy import weights

HOLDS = (1, 5, 20)


def returns(scores, data, task, hold, cost_bp):
    """Daily net portfolio returns; positions averaged over ``hold`` days."""
    w = weights(torch.from_numpy(scores.astype(np.float32)),
                torch.from_numpy(data["vol"]), task).numpy()
    w = pd.DataFrame(w).rolling(hold, min_periods=1).mean().to_numpy()
    traded = np.abs(np.diff(w, axis=0, prepend=np.zeros((1, w.shape[1])))).sum(1)
    return (w * data["next_day"]).sum(1) - cost_bp * 1e-4 * traded


def sharpe(r):
    return float(np.mean(r) / (np.std(r) + 1e-12) * np.sqrt(252))


def ensemble(data):
    """Average the seeds after putting them on a common scale."""
    s = data["scores"]
    if str(data["task"]) == "cs":
        s = (s - s.mean(2, keepdims=True)) / (s.std(2, keepdims=True) + 1e-12)
    return s.mean(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--cost", type=float, default=5.0, help="basis points")
    args = ap.parse_args()
    rows = []
    for f in args.files:
        data = np.load(f)
        task, scores = str(data["task"]), ensemble(data)
        for hold in HOLDS:
            rows.append({"run": Path(f).stem, "task": task, "hold": hold,
                         "gross": sharpe(returns(scores, data, task, hold, 0)),
                         "net": sharpe(returns(scores, data, task, hold, args.cost))})
    table = pd.DataFrame(rows)
    print(table.sort_values(["task", "net"], ascending=[True, False])
          .to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    data = np.load(args.files[0])
    always_long = np.full(data["next_day"].shape, 10.0)
    print(f"\nbenchmark, long every asset at equal risk: "
          f"{sharpe(returns(always_long, data, 'ts', 1, args.cost)):+.3f}")


if __name__ == "__main__":
    main()

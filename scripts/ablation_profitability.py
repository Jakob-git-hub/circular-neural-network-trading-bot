"""Ablation study: which changes move the needle on profitability?

Baseline = the notebook configuration (synthetic OHLCV, n_bars=500, seed=42,
n_nodes=256, steps=8, lr=1e-3) with warmup wired in.

Configs:
  0_broken_readout  - reproduce the original bug (readout disconnected:
                      output_lobe matches no lobe -> constant prediction)
  1_fixed           - readout connected to the last lobe (bug fix only)
  2_warmup          - fixed + stay flat for first 50 bars (dead arg now wired)
  3_lr1e-4          - fixed + lower per-bar Adam rate
  4_band0.05        - fixed + no-trade band (skip moves smaller than 0.05)
  5_pnl_loss        - fixed + differentiable net-PnL term in the loss
  6_combo           - warmup + band + lr1e-4 + pnl_loss
  baselines         - buy&hold, sign-momentum, online ridge (RLS) on same data

Usage:
    python scripts/ablation_profitability.py [--seeds 42 7 2024] [--n-bars 500]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nn_trading.backtest import CircularBacktest
from nn_trading.data import FeatureBuilder, synthetic_ohlcv
from nn_trading.readout import ReadoutHead


def run_config(name: str, seed: int, n_bars: int, kwargs: dict,
               run_kwargs: dict | None = None, broken: bool = False,
               predictability: float = 0.05) -> dict:
    ohlcv = synthetic_ohlcv(n_bars=n_bars, seed=seed, drift=0.0002, vol=0.01,
                            predictability=predictability)
    torch.manual_seed(seed)  # reproducible weight init / sprout randomness
    t0 = time.time()
    bt = CircularBacktest(n_nodes=256, n_lobes=4, steps=8,
                          position_scale=1.0, **kwargs)
    if broken:
        # Reproduce the original bug: readout head with an empty node index
        # (Linear(0, 1) -> constant prediction, no gradient to the features).
        ro = ReadoutHead.__new__(ReadoutHead)
        torch.nn.Module.__init__(ro)
        ro.graph = bt.net.graph
        ro.output_lobe = -1
        ro.time_average = False
        ro.register_buffer("output_idx", torch.empty(0, dtype=torch.long))
        ro.return_proj = torch.nn.Linear(0, 1)
        ro.direction_proj = torch.nn.Linear(0, 1)
        bt.net.readout = ro
        groups = (
            list(bt.net.parameters()) if getattr(bt, "bptt", False) else
            (list(bt.net.readout.parameters())
             + list(bt.net.input_proj.parameters())
             + list(bt.net.predictive_coding.parameters()))
        )
        bt.opt = torch.optim.Adam(groups, lr=kwargs.get("lr", 1e-3))
    rows = bt.run(ohlcv, **(run_kwargs or {}))
    elapsed = time.time() - t0

    s = bt.summary()
    return {
        "config": name,
        "seed": seed,
        "total_pnl": s["total_pnl"],
        "gross_pnl": s["gross_pnl"],
        "costs": s["total_costs"],
        "sharpe": s["sharpe"],
        "win_rate": s["win_rate"],
        "ic": s["ic"],
        "mean_abs_pos": s["mean_abs_position"],
        "turnover": float(np.abs(np.diff(np.concatenate([[0.0],
              np.array(bt.positions)]))).sum()),
        "secs": round(elapsed, 1),
    }


def baseline_strategies(seed: int, n_bars: int,
                        predictability: float = 0.05) -> dict[str, float]:
    """Buy&hold, sign-momentum, and online ridge (RLS) on identical data."""
    ohlcv = synthetic_ohlcv(n_bars=n_bars, seed=seed, drift=0.0002, vol=0.01,
                            predictability=predictability)
    close = np.asarray(ohlcv["close"])
    rets = close[1:] / close[:-1] - 1.0
    cost_rate = 0.0015

    bh = rets.sum()

    logc = np.log(close)
    mom_pos = np.array(
        [np.sign(logc[t] - logc[t - 5]) if t >= 5 else 0.0
         for t in range(len(rets))]
    )
    mom_turn = np.abs(np.diff(np.concatenate([[0.0], mom_pos])))
    mom_pnl = float((mom_pos * rets - mom_turn * cost_rate).sum())

    fb = FeatureBuilder()
    X, y = [], []
    for t in range(n_bars - 1):
        row = {k: float(v[t]) for k, v in ohlcv.items()}
        x = fb.update(row)
        if np.all(np.isfinite(x)):
            X.append(x)
            y.append(rets[t])
    X = np.asarray(X)
    y = np.asarray(y)
    d = X.shape[1]
    A = np.eye(d) * 10.0
    b = np.zeros(d)
    preds = np.zeros(len(y))
    for t in range(len(y)):
        xt, yt = X[t], y[t]
        preds[t] = xt @ b
        Ax = A @ xt
        gain = Ax / (1.0 + xt @ Ax)
        b = b + gain * (yt - xt @ b)
        A = A - np.outer(gain, xt) @ A
    pos = np.tanh(preds * 5.0)
    rls_turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
    rls_pnl = float((pos * y - rls_turn * cost_rate).sum())

    ols = np.linalg.lstsq(X, y, rcond=None)
    ols_corr = float(np.corrcoef(X @ ols[0], y)[0, 1]) if len(y) > 2 else 0.0

    return {
        "buy_hold_pnl": float(bh),
        "momentum_pnl": mom_pnl,
        "rls_pnl": rls_pnl,
        "ols_corr": ols_corr,
        "rls_ic": float(np.corrcoef(preds, y)[0, 1]) if len(y) > 2 else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--n-bars", type=int, default=500)
    ap.add_argument("--predictability", type=float, default=0.05)
    ap.add_argument("--configs", nargs="+", default=None,
                    help="subset of config names to run")
    args = ap.parse_args()

    configs = [
        # (name, CircularBacktest kwargs, run() kwargs, reproduce old bug)
        # warmup=0 matches the notebook's *old* behavior (warmup was ignored)
        ("0_broken_readout", {}, {"warmup": 0}, True),
        ("1_fixed", {}, {"warmup": 0}, False),
        ("2_warmup", {}, {"warmup": 50}, False),
        ("3_lr1e-4", {"lr": 1e-4}, {"warmup": 0}, False),
        ("4_band0.05", {"trade_band": 0.05}, {"warmup": 0}, False),
        ("5_pnl_loss", {"pnl_loss_weight": 100.0}, {"warmup": 0}, False),
        ("6_combo", {"lr": 1e-4, "trade_band": 0.05, "pnl_loss_weight": 100.0},
         {"warmup": 50}, False),
        ("7_smooth", {"trade_band": 0.02, "pos_smooth": 0.1},
         {"warmup": 50}, False),
    ]

    results = []
    for seed in args.seeds:
        todo = ([c for c in configs if c[0] in args.configs]
                if args.configs else configs)
        for name, kw, run_kw, broken in todo:
            res = run_config(name, seed, args.n_bars, kw, run_kw, broken,
                             predictability=args.predictability)
            results.append(res)
            print(
                f"{res['config']:>16} seed={seed} pnl={res['total_pnl']:+.5f} "
                f"gross={res['gross_pnl']:+.5f} costs={res['costs']:.5f} "
                f"sharpe={res['sharpe']:+.3f} win={res['win_rate']:.2%} "
                f"ic={res['ic']:+.4f} |pos|={res['mean_abs_pos']:.3f} "
                f"turn={res['turnover']:.2f} ({res['secs']}s)",
                flush=True,
            )
        b = baseline_strategies(seed, args.n_bars, predictability=args.predictability)
        print(f"{'baselines':>16} seed={seed} buy_hold={b['buy_hold_pnl']:+.5f} "
              f"momentum={b['momentum_pnl']:+.5f} rls={b['rls_pnl']:+.5f} "
              f"rls_ic={b['rls_ic']:+.4f} ols_corr={b['ols_corr']:+.4f}",
              flush=True)
        print("-" * 110, flush=True)

    import collections
    agg: dict[str, list] = collections.defaultdict(list)
    for r in results:
        agg[r["config"]].append(r["total_pnl"])
    print("\n=== mean total_pnl across seeds ===")
    for k, v in agg.items():
        print(f"  {k:>16}: {np.mean(v):+.5f}  (std {np.std(v):.5f}, n={len(v)})")


if __name__ == "__main__":
    main()

"""Do slower trading rules rescue the real-data signals from costs?

Reads signals saved by ``evaluate_real.py --signals``. For each model, one
trading rule is chosen on the first half of the test period (best mean net Sharpe
over all markets) and scored on the second half.

    python scripts/reduce_turnover.py results/signals/*.npz
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np

# smoothing: weight of the new target position (1 = none)
SMOOTH = [1.0, 0.3, 0.1, 0.03, 0.01]
# band: ignore position changes smaller than this
BAND = [0.0, 0.1, 0.25, 0.5]
# every: only trade on every k-th bar
EVERY = [1, 5, 20]
RULES = list(itertools.product(SMOOTH, BAND, EVERY))
PLAIN = (1.0, 0.0, 1)


def positions(signal: np.ndarray, rule) -> np.ndarray:
    smooth, band, every = rule
    target = np.tanh(signal)
    out = np.zeros_like(target)
    ema = pos = 0.0
    for t, x in enumerate(target):
        ema += smooth * (x - ema)
        if t % every == 0 and abs(ema - pos) >= band:
            pos = ema
        out[t] = pos
    return out


def sharpe(position, ret, cost, bars_per_year) -> float:
    net = position * ret - cost * np.abs(np.diff(position, prepend=position[:1] * 0))
    return float(net.mean() / (net.std() + 1e-12) * np.sqrt(bars_per_year))


def score(markets, model, rule, half, cost) -> dict:
    """Mean over markets (seeds averaged) on one half of the test period."""
    rows = []
    for data, bars in markets:
        ret = data["ret"]
        cut = len(ret) // 2
        part = slice(None, cut) if half == 0 else slice(cut, None)
        for key in data.files:
            if key.startswith(model + "/"):
                pos = positions(data[key], rule)[part]
                rows.append((
                    sharpe(pos, ret[part], cost, bars),
                    np.abs(np.diff(pos)).mean(),
                    pos.mean(),
                ))
    net, turnover, exposure = np.mean(rows, axis=0)
    return {"net": net, "turnover": turnover, "exposure": exposure}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--cost", type=float, default=0.0015)
    args = ap.parse_args()
    markets = []
    for f in args.files:
        crypto = any(k in Path(f).stem for k in ("BTC", "ETH"))
        markets.append((np.load(f), 365 if crypto else 252))
    models = sorted({k.split("/")[0] for k in markets[0][0].files if "/" in k})

    hold = [sharpe(np.ones(len(d["ret"]) - len(d["ret"]) // 2),
                   d["ret"][len(d["ret"]) // 2:], args.cost, b) for d, b in markets]
    print(f"{len(markets)} markets, cost {args.cost * 1e4:.0f} bp. Second half only.")
    print(f"buy and hold net Sharpe {np.mean(hold):+.3f}\n")
    print(f"{'model':>16} {'plain':>7} {'slowed':>7} {'turnover':>9} "
          f"{'exposure':>9}   rule (smooth, band, every)")
    for model in models:
        best = max(RULES, key=lambda r: score(markets, model, r, 0, args.cost)["net"])
        plain = score(markets, model, PLAIN, 1, args.cost)
        slow = score(markets, model, best, 1, args.cost)
        print(f"{model:>16} {plain['net']:+7.3f} {slow['net']:+7.3f} "
              f"{slow['turnover']:9.3f} {slow['exposure']:+9.3f}   {best}")


if __name__ == "__main__":
    main()

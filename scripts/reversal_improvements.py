"""Two research-based changes to the daily reversal, with fixed settings.

  residual  reverse only the part of a move not explained by the group, using
            each ETF's beta over the previous 60 days (Blitz et al. 2013)
  vix       size the book by yesterday's VIX over its one-year median, at most
            2x (Nagel 2012: reversal pays more when the VIX is high)

Pass rule, set before running: a change is adopted only if it raises the
break-even cost with next-open trading in both periods on the 30 liquid ETFs
AND on 58 ETFs that reversal has never been run on.

    python scripts/reversal_improvements.py <folder with the fetched panels>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent)]

from fast_executable import liquid_mask
from fast_strategies import summarise

VARIANTS = {"current": (False, False), "residual": (True, False),
            "vix": (False, True), "residual + vix": (True, True)}


def book(daily: pd.DataFrame, mask: pd.DataFrame, residual: bool,
         vix: pd.Series | None) -> pd.DataFrame:
    """Weights decided at each day's close."""
    move = daily.where(mask)
    group = move.mean(axis=1)
    if residual:
        var = group.rolling(60, min_periods=40).var()
        beta = daily.rolling(60, min_periods=40).cov(group).div(var, axis=0)
        signal = -(move - beta.shift(1).mul(group, axis=0))
    else:
        signal = -move
    signal = signal.sub(signal.mean(axis=1), axis=0)
    w = signal.div(signal.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    if vix is not None:
        scale = (vix / vix.rolling(252, min_periods=126).median()).shift(1)
        w = w.mul(scale.clip(upper=2.0).fillna(1.0), axis=0)
    return w


def next_open(w: pd.DataFrame, open_: pd.DataFrame):
    held = w.shift(2).fillna(0.0)
    r = open_.pct_change(fill_method=None).fillna(0.0)
    return (held * r).sum(axis=1), held.diff().abs().sum(axis=1)


def load(folder: Path, names):
    panel = pd.concat(pd.read_csv(folder / f"{n}.csv", parse_dates=["date"]) for n in names)
    return [panel.pivot(index="date", columns="ticker", values=f)
            for f in ("close", "open", "volume")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    folder = ap.parse_args().folder
    macro = pd.read_csv(folder / "macro.csv", parse_dates=["date"])
    vix = macro[macro["ticker"] == "^VIX"].set_index("date")["close"]

    for title, names, liquid in [("30 liquid ETFs", ("core", "extra"), True),
                                 ("58 ETFs new to reversal", ("holdout", "fresh"), False)]:
        close, open_, volume = load(folder, names)
        mask = liquid_mask(close, volume) if liquid else close.notna()
        daily = close.pct_change(fill_method=None)
        v = vix.reindex(close.index).ffill()
        rows = {}
        for a, b in [("2008", "2016"), ("2017", "2026")]:
            for name, (residual, scale) in VARIANTS.items():
                g, t = next_open(book(daily, mask, residual, v if scale else None), open_)
                rows[f"{a}-{b} {name}"] = summarise(g[a:b], t[a:b])
        print(f"\n== {title}, traded next open")
        table = pd.DataFrame(rows).T[["sharpe 0bp", "sharpe 1bp", "gross %/yr", "break-even bp"]]
        print(table.to_string(float_format=lambda x: f"{x:+.2f}"))


if __name__ == "__main__":
    main()

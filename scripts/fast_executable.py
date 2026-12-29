"""Daily reversal as it could actually be traded.

Universe: the 30 ETFs with the most dollar volume in the previous year.
Signal: each ETF's move from yesterday's close to 15:30, against the average.
Trade: in the closing auction the same day, hold until the next close.
Only about two years of hourly bars exist, so the standard error of a Sharpe
ratio here is about 0.7. The same universe is also run on long daily data.

    python scripts/fast_executable.py <folder with core.csv and extra.csv>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent)]

from fast_strategies import summarise

TOP = 30


def liquid_mask(close: pd.DataFrame, volume: pd.DataFrame, top: int = TOP) -> pd.DataFrame:
    """True where the ETF was among the ``top`` by dollar volume last year."""
    yearly = (close * volume).groupby(close.index.year).median()
    chosen = yearly.rank(axis=1, ascending=False) <= top
    chosen.index = chosen.index + 1                      # use it the year after
    mask = chosen.reindex(close.index.year).fillna(False).astype(bool)
    mask.index = close.index
    return mask


def reversal_book(signal_move: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    """Weights against each ETF's move relative to the chosen group."""
    move = signal_move.where(mask)
    signal = -move.sub(move.mean(axis=1), axis=0)
    return signal.div(signal.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)


def run(weights: pd.DataFrame, close_returns: pd.DataFrame):
    held = weights.shift(1).fillna(0.0)                  # earns the next day
    return (held * close_returns.fillna(0.0)).sum(axis=1), held.diff().abs().sum(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    panel = pd.concat(pd.read_csv(args.folder / f"{n}.csv", parse_dates=["date"])
                      for n in ("core", "extra"))
    close, open_, volume = (panel.pivot(index="date", columns="ticker", values=f)
                            for f in ("close", "open", "volume"))
    mask = liquid_mask(close, volume)
    daily = close.pct_change(fill_method=None)

    import yfinance as yf

    used = sorted(mask.columns[mask.loc["2023":].any()])
    bars = yf.download(used, period="729d", interval="1h", auto_adjust=True,
                       progress=False, threads=4)
    bars.index = bars.index.tz_convert("America/New_York")
    late = bars[bars.index.strftime("%H:%M") == "15:30"]
    at_1530 = late["Open"].set_axis(late.index.tz_localize(None).normalize())
    last = bars["Close"].groupby(bars.index.tz_localize(None).normalize()).last()
    days = at_1530.index.intersection(daily.index)
    # move since yesterday's close, measured on the hourly prices alone
    move = (at_1530.loc[days] / last.shift(1).loc[days] - 1.0).reindex(columns=close.columns)

    rows = {}
    g, t = run(reversal_book(move, mask.loc[days]), daily.loc[days])
    label = f"{days[0]:%Y-%m} to {days[-1]:%Y-%m}"
    rows[f"{label} signal 15:30, trade close"] = summarise(g.iloc[1:], t.iloc[1:])
    g2, t2 = run(reversal_book(daily.loc[days], mask.loc[days]), daily.loc[days])
    rows[f"{label} signal close (not tradeable)"] = summarise(g2.iloc[1:], t2.iloc[1:])

    w = reversal_book(daily, mask)
    from_open = open_.pct_change(fill_method=None).fillna(0.0)
    for a, b in [("2008", "2016"), ("2017", "2026")]:
        g, t = run(w, daily)
        rows[f"{a}-{b} signal close (not tradeable)"] = summarise(g[a:b], t[a:b])
        held = w.shift(2).fillna(0.0)
        g, t = (held * from_open).sum(axis=1), held.diff().abs().sum(axis=1)
        rows[f"{a}-{b} signal close, trade next open"] = summarise(g[a:b], t[a:b])

    print(f"{len(days)} hourly days, {TOP} ETFs a year")
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:+.2f}"))
    recent = close.iloc[-1][mask.iloc[-1]]
    half = 0.5 * 0.01 / recent * 1e4
    print(f"\nhalf of a one-cent spread on this year's {TOP}: median {half.median():.2f} bp, "
          f"{int((half < 1).sum())} under 1 bp")


if __name__ == "__main__":
    main()

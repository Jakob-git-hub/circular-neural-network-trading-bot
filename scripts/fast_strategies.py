"""Three published short-horizon effects, with fixed settings and trading costs.

  reversal  daily: long yesterday's losers, short its winners (Lehmann 1990)
  overnight hold from the close to the next open (Cooper, Cliff, Gulen 2008)
  intraday  the sign of the move to 10:30 is held over the last half hour
            (Gao, Han, Li, Zhou 2018, here with one-hour bars)

``break-even`` is the cost per unit traded, in basis points, at which the average
return is zero. Borrowing costs for short positions are not included.

    python scripts/fast_strategies.py <folder with core.csv and extra.csv>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LIQUID = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD"]


def reversal(close: pd.DataFrame, delay: int = 0, open_: pd.DataFrame | None = None):
    """Daily gross return and notional traded. Gross exposure is 1.

    With ``open_``, trade at the next open instead of the signal's own close.
    """
    daily = close.pct_change(fill_method=None)
    signal = -daily.sub(daily.mean(axis=1), axis=0)
    w = signal.div(signal.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    if open_ is not None:                    # held from one open to the next
        daily, delay = open_.pct_change(fill_method=None), delay + 1
    held = w.shift(1 + delay).fillna(0.0)
    return (held * daily.fillna(0.0)).sum(axis=1), held.diff().abs().sum(axis=1)


def overnight(open_: pd.DataFrame, close: pd.DataFrame):
    night = (open_ / close.shift(1) - 1.0).mean(axis=1).dropna()
    return night, pd.Series(2.0, index=night.index)     # buy and sell every day


def intraday(bars: pd.DataFrame):
    """One asset. ``bars`` has Open and Close, indexed by New York bar start."""
    day = bars.index.date
    hhmm = bars.index.strftime("%H:%M")
    prior_close = bars["Close"].groupby(day).last().shift(1)
    first = bars[hhmm == "09:30"]
    last = bars[hhmm == "15:30"]                        # absent on half days
    first = pd.Series(first["Close"].to_numpy(), index=first.index.date)
    signal = np.sign(first / prior_close.reindex(first.index) - 1.0)
    move = pd.Series((last["Close"] / last["Open"] - 1.0).to_numpy(), index=last.index.date)
    both = pd.concat([signal, move], axis=1, keys=["s", "m"]).dropna()
    both.index = pd.to_datetime(both.index)
    return both["s"] * both["m"], 2.0 * both["s"].abs()


def summarise(gross: pd.Series, traded: pd.Series) -> dict:
    row = {}
    for bp in (0, 1, 2, 5):
        r = gross - bp * 1e-4 * traded
        row[f"sharpe {bp}bp"] = r.mean() / r.std() * np.sqrt(252)
    row["gross %/yr"] = gross.mean() * 252 * 100
    row["break-even bp"] = gross.mean() / traded.mean() * 1e4
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    panel = pd.concat(pd.read_csv(args.folder / f"{n}.csv", parse_dates=["date"])
                      for n in ("core", "extra"))
    close = panel.pivot(index="date", columns="ticker", values="close")
    open_ = panel.pivot(index="date", columns="ticker", values="open")

    rows = {}
    for a, b in [("2007", "2016"), ("2017", "2026")]:
        for name, (g, t) in [
                ("reversal, all ETFs", reversal(close)),
                ("reversal, all ETFs, 1 day late", reversal(close, 1)),
                ("reversal, all ETFs, next open", reversal(close, open_=open_)),
                ("reversal, 7 liquid", reversal(close[LIQUID])),
                ("reversal, 7 liquid, next open", reversal(close[LIQUID], open_=open_[LIQUID])),
                ("overnight, 7 liquid", overnight(open_[LIQUID], close[LIQUID]))]:
            rows[f"{a}-{b} {name}"] = summarise(g[a:b], t[a:b])

    import yfinance as yf

    pieces = []
    for ticker in LIQUID:
        bars = yf.Ticker(ticker).history(period="729d", interval="1h")
        bars.index = bars.index.tz_convert("America/New_York")
        pieces.append(intraday(bars))
    gross = pd.concat([p[0] for p in pieces], axis=1).mean(axis=1)
    traded = pd.concat([p[1] for p in pieces], axis=1).mean(axis=1)
    rows[f"{gross.index[0]:%Y-%m} to {gross.index[-1]:%Y-%m} intraday, 7 liquid"] = summarise(gross, traded)
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:+.2f}"))


if __name__ == "__main__":
    main()

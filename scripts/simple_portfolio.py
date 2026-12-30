"""The trend-filter portfolio with 10 broad ETFs, rebalanced monthly.

Same rule as improved_portfolio.py: size each ETF to 10% annual volatility and
hold it only if its 12-month return is positive (cf. Faber 2007, who also trades
a handful of asset classes monthly). The list was fixed before any result.

    python scripts/simple_portfolio.py --cache <folder>   # cache of improved_portfolio.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent)]

from improved_portfolio import COST, portfolio, stats

SHORT = ["SPY", "IWM", "EFA", "EEM", "IEF", "TLT", "LQD", "GLD", "DBC", "VNQ"]


def monthly(w: pd.DataFrame) -> pd.DataFrame:
    """Keep the weights set on the last trading day of each month."""
    month = w.index.to_period("M")
    last = pd.Series(month, index=w.index) != pd.Series(month, index=w.index).shift(-1)
    last.iloc[-1] = False          # the final month may not have finished
    return w.where(last, axis=0).ffill().fillna(0.0)


def returns(close, cash, w) -> pd.Series:
    daily = close.pct_change(fill_method=None).sub(cash, axis=0).fillna(0.0)
    held = w.shift(1).fillna(0.0)
    return (held * daily).sum(axis=1) - COST * held.diff().abs().sum(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    cache = Path(ap.parse_args().cache)
    close = pd.read_csv(cache / "close.csv", index_col=0, parse_dates=True)
    bill = pd.read_csv(cache / "bill.csv", index_col=0, parse_dates=True).iloc[:, 0]
    close = close[close["SPY"].notna()]
    cash = bill.reindex(close.index).ffill() / 100.0 / 252.0

    rows = {}
    for name, cols, trend in [("105 ETFs, daily, trend", close.columns, True),
                              ("10 ETFs, monthly, trend", SHORT, True),
                              ("10 ETFs, monthly, no filter", SHORT, False)]:
        part = close[list(cols)]
        w = portfolio(part, cash, trend, False)[1]
        if len(cols) == len(SHORT):
            w = monthly(w)
        rows[name] = (returns(part, cash, w), w)

    for a, b in [("2007", "2012"), ("2013", "2026")]:
        print(f"\n== {a}-{b}")
        table = {}
        for name, (r, w) in rows.items():
            table[name] = stats(r[a:b])
            table[name]["trades/yr x"] = w[a:b].diff().abs().sum().sum() / (len(r[a:b]) / 252)
        print(pd.DataFrame(table).T.to_string(float_format=lambda v: f"{v:+.2f}"))


if __name__ == "__main__":
    main()

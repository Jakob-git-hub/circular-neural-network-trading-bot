"""Rule-based improvements to "hold everything at equal risk". Nothing is fitted.

  base     each ETF sized to 10% annual volatility, averaged
  trend    hold an ETF only if its 12-month return is positive
           (Moskowitz, Ooi, Pedersen 2012)
  voltgt   scale the whole portfolio to 10% volatility using the last month's
           realized volatility, at most 2x (Moreira and Muir 2017)
  both     trend and voltgt

Returns are after 5 bp trading costs and in excess of the 3-month T-bill rate.
The settings are textbook values, fixed before the results were computed.

    python scripts/improved_portfolio.py          # downloads from Yahoo Finance
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent)]

from fetch_etf_panel import EXTRA, HOLDOUT, TICKERS

COST = 0.0005
ASSET_VOL = 0.10
TARGET_VOL = 0.10
MAX_LEVERAGE = 2.0
PERIODS = {"2000-2006 (unused until now)": ("2000-01-01", "2006-12-31"),
           "2007-2012": ("2007-01-01", "2012-12-31"),
           "2013-2026 (seen before)": ("2013-01-01", "2026-12-31")}


def portfolio(close: pd.DataFrame, cash: pd.Series, trend, voltgt: bool,
              classes: dict | None = None):
    """Daily excess returns and weights. Weights at day t use closes up to t.

    ``trend`` is False, True (12-month) or a tuple of lookbacks in days, in which
    case the holding is the share of them with a positive return. ``classes``
    maps ticker to asset class and gives each class the same risk.
    """
    daily = close.pct_change(fill_method=None)
    vol = daily.ewm(span=60, min_periods=60).std() * np.sqrt(252)
    # an ETF joins once it has a year of history
    live = close.notna() & close.shift(252).notna() & (vol > 0)
    w = (ASSET_VOL / vol).clip(upper=10.0).where(live, 0.0)
    if classes is None:
        w = w.div(live.sum(axis=1).clip(lower=1), axis=0).fillna(0.0)
    else:
        label = pd.Series(classes).reindex(close.columns)
        members = live.T.groupby(label).transform("sum").T        # per class
        n_classes = live.T.groupby(label).any().sum()             # classes live
        w = (w / members.where(members > 0)).div(n_classes.clip(lower=1), axis=0).fillna(0.0)
    if trend:
        lookbacks = (252,) if trend is True else trend
        share = sum((close / close.shift(h) - 1.0 > 0).astype(float)
                    for h in lookbacks) / len(lookbacks)
        w = w * share
    if voltgt:
        recent = (w.shift(1) * daily).sum(axis=1).rolling(21).std() * np.sqrt(252)
        gross = w.sum(axis=1).replace(0, np.nan)
        scale = np.minimum(TARGET_VOL / recent, MAX_LEVERAGE / gross)
        w = w.mul(scale.fillna(0.0), axis=0)
    held = w.shift(1).fillna(0.0)          # decided yesterday, earns today
    traded = held.diff().abs().sum(axis=1)
    # cash interest: subtract the T-bill rate on the money that is invested
    excess = daily.sub(cash, axis=0).fillna(0.0)
    return (held * excess).sum(axis=1) - COST * traded, w


def stats(r: pd.Series) -> dict:
    wealth = (1.0 + r).cumprod()
    return {"sharpe": r.mean() / r.std() * np.sqrt(252),
            "return%": (wealth.iloc[-1] ** (252 / len(r)) - 1) * 100,
            "vol%": r.std() * np.sqrt(252) * 100,
            "maxdd%": (wealth / wealth.cummax() - 1).min() * 100}


def download():
    import yfinance as yf

    tickers = list(TICKERS) + EXTRA + HOLDOUT
    close = yf.download(tickers, start="1996-01-01", auto_adjust=True,
                        progress=False, threads=4)["Close"]
    bill = yf.download(["^IRX"], start="1996-01-01", progress=False)["Close"]["^IRX"]
    return close, bill


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", help="folder to keep the downloaded prices in")
    args = ap.parse_args()
    cache = Path(args.cache) if args.cache else None
    if cache and (cache / "close.csv").exists():
        close = pd.read_csv(cache / "close.csv", index_col=0, parse_dates=True)
        bill = pd.read_csv(cache / "bill.csv", index_col=0, parse_dates=True).iloc[:, 0]
    else:
        close, bill = download()
        if cache:
            cache.mkdir(parents=True, exist_ok=True)
            close.to_csv(cache / "close.csv")
            bill.to_csv(cache / "bill.csv")
    close = close[close["SPY"].notna()]
    cash = bill.reindex(close.index).ffill() / 100.0 / 252.0

    variants = {"base": (False, False), "trend": (True, False),
                "voltgt": (False, True), "both": (True, True)}
    results = {n: portfolio(close, cash, *flags)[0] for n, flags in variants.items()}
    spy = close["SPY"].pct_change(fill_method=None) - cash
    results["SPY only"] = spy.fillna(0.0)
    for title, (a, b) in PERIODS.items():
        table = pd.DataFrame({n: stats(r[a:b]) for n, r in results.items()}).T
        count = int(close[a:b].iloc[0].notna().sum()), int(close[a:b].iloc[-1].notna().sum())
        print(f"\n== {title}  ({count[0]} to {count[1]} ETFs)")
        print(table.to_string(float_format=lambda v: f"{v:+.2f}"))


if __name__ == "__main__":
    main()

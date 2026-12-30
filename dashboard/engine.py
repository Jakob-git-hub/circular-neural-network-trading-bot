"""Data and backtests behind the dashboard. Every rule reuses the scripts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

import paper_reversal
import paper_trade
from fast_executable import liquid_mask
from fetch_etf_panel import EXTRA, FRESH, HOLDOUT, TICKERS
from improved_portfolio import portfolio
from reversal_improvements import book
from simple_portfolio import SHORT, monthly

DATA = ROOT / "data"
LAB_ETFS = sorted({*TICKERS, *EXTRA, *HOLDOUT, *FRESH})      # what trading_lab gives a model
STRATEGIES = {
    "hold": ("Hold everything", "Every ETF at equal risk. The benchmark."),
    "trend": ("Trend, 105 ETFs", "Hold an ETF only if it rose over 12 months. Daily."),
    "trend10": ("Trend, 10 ETFs", "The same rule on 10 broad ETFs, rebalanced monthly."),
    "rev_close": ("Reversal at the close", "Fills at the signal's own close: not tradeable."),
    "rev_open": ("Reversal, next open", "Buy losers, sell winners, traded next morning."),
    "rev_vix": ("Reversal sized by VIX", "Next open, larger when the VIX is high."),
}


def download(folder: Path = DATA) -> None:
    import yfinance as yf

    folder.mkdir(parents=True, exist_ok=True)
    tickers = sorted(set(TICKERS) | set(EXTRA) | set(HOLDOUT))
    raw = yf.download(tickers, start="1996-01-01", auto_adjust=True, progress=False, threads=4)
    for field in ("Open", "Close", "Volume"):
        raw[field].to_csv(folder / f"{field.lower()}.csv")
    macro = yf.download(["^IRX", "^VIX"], start="1996-01-01", progress=False)["Close"]
    macro.to_csv(folder / "macro.csv")


class Market:
    """Prices loaded once; strategies are computed once and re-costed on request."""

    def __init__(self, close, open_, volume, bill, vix, core: list[str] | None = None):
        keep = close["SPY"].notna()
        self.close, self.open, self.volume = close[keep], open_[keep], volume[keep]
        self.cash = bill.reindex(self.close.index).ffill().fillna(0.0) / 100.0 / 252.0
        self.vix = vix.reindex(self.close.index).ffill()
        # the liquid universe is drawn from the same ETFs as fast_executable.py
        core = [t for t in (core or list(TICKERS) + EXTRA) if t in self.close.columns]
        self.core = core
        self._runs: dict[str, tuple] = {}

    @classmethod
    def load(cls, folder: Path = DATA) -> "Market":
        read = lambda n: pd.read_csv(folder / f"{n}.csv", index_col=0, parse_dates=True)
        macro = read("macro")
        return cls(read("close"), read("open"), read("volume"), macro["^IRX"], macro["^VIX"])

    def run(self, key: str):
        """(gross daily return, amount traded per day, weights decided each day)."""
        if key not in STRATEGIES:
            raise KeyError(key)
        if key not in self._runs:
            self._runs[key] = self._long(key) if not key.startswith("rev") else self._reversal(key)
        return self._runs[key]

    def _long(self, key):
        cols = [t for t in SHORT if t in self.close.columns] if key == "trend10" \
            else list(self.close.columns)
        close = self.close[cols]
        w = portfolio(close, self.cash, key != "hold", False)[1]
        if key == "trend10":
            w = monthly(w)
        held = w.shift(1).fillna(0.0)
        excess = close.pct_change(fill_method=None).sub(self.cash, axis=0).fillna(0.0)
        return (held * excess).sum(axis=1), held.diff().abs().sum(axis=1), w

    def _reversal(self, key):
        close, open_ = self.close[self.core], self.open[self.core]
        mask = liquid_mask(close, self.volume[self.core])
        w = book(close.pct_change(fill_method=None), mask, False,
                 self.vix if key == "rev_vix" else None)
        if key == "rev_close":
            held, moves = w.shift(1), close.pct_change(fill_method=None)
        else:
            held, moves = w.shift(2), open_.pct_change(fill_method=None)
        held = held.fillna(0.0)
        return (held * moves.fillna(0.0)).sum(axis=1), held.diff().abs().sum(axis=1), w

    def net(self, key: str, cost_bp: float, start: str, end: str) -> pd.Series:
        gross, traded, _ = self.run(key)
        return (gross - cost_bp * 1e-4 * traded)[start:end]


def stats(r: pd.Series, traded: pd.Series) -> dict:
    if len(r) < 2 or r.std() == 0:
        return {"sharpe": None, "annual": None, "vol": None, "drawdown": None, "turnover": None}
    wealth = (1 + r).cumprod()
    return {"sharpe": float(r.mean() / r.std() * np.sqrt(252)),
            "annual": float(wealth.iloc[-1] ** (252 / len(r)) - 1),
            "vol": float(r.std() * np.sqrt(252)),
            "drawdown": float((wealth / wealth.cummax().clip(lower=1) - 1).min()),
            "turnover": float(traded.reindex(r.index).mean() * 252)}


def thin(series: pd.Series, points: int = 600) -> list:
    """About ``points`` values, always keeping the last one, for plotting."""
    step = max(1, len(series) // points)
    keep = series.iloc[::-1].iloc[::step].iloc[::-1]
    return [[str(d.date()), round(float(v), 5)] for d, v in keep.items()]


def overview(market: Market, cost_bp: float, start: str, end: str) -> dict:
    out = []
    for key, (name, note) in STRATEGIES.items():
        r = market.net(key, cost_bp, start, end)
        wealth = (1 + r).cumprod()
        out.append({"id": key, "name": name, "note": note,
                    "stats": stats(r, market.run(key)[1]), "wealth": thin(wealth)})
    return {"through": str(market.close.index[-1].date()), "strategies": out}


def detail(market: Market, key: str, cost_bp: float, start: str, end: str) -> dict:
    r = market.net(key, cost_bp, start, end)
    wealth = (1 + r).cumprod()
    fall = wealth / wealth.cummax().clip(lower=1) - 1
    yearly = (1 + r).groupby(r.index.year).prod() - 1
    weights = market.run(key)[2].iloc[-1]
    weights = weights[weights.abs() > 5e-5]
    weights = weights.reindex(weights.abs().sort_values(ascending=False).index)
    return {"drawdown": thin(fall),
            "yearly": [[int(y), round(float(v), 5)] for y, v in yearly.items()],
            "positions": [[t, round(float(v), 5)] for t, v in weights.items()],
            "as_of": str(market.close.index[-1].date())}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def paper(market: Market, folder: Path = ROOT / "paper_trading") -> dict:
    """The forward records, scored on days finished in the downloaded prices."""
    out = {}
    records = read_jsonl(folder / "reversal.jsonl")
    scored = paper_reversal.score(records, market.close) if records else pd.DataFrame()
    days = []
    for day, row in scored.iterrows():
        days.append([str(day.date()), round(float(row["gross"]), 5),
                     round(float(row["gross"] - 1e-4 * row["traded"]), 5)])
    out["reversal"] = {"records": [{"date": r["date"], "weights": r["weights"]} for r in records],
                       "scored": days}
    entries = read_jsonl(folder / "log.jsonl")
    scored = paper_trade.score(entries, market.close, market.cash) if entries else pd.DataFrame()
    out["trend"] = {"records": entries,
                    "scored": [[str(d.date())] + [round(float(v), 5) for v in row]
                               for d, row in scored.iterrows()],
                    "columns": list(scored.columns)}
    return out

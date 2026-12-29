"""Paper-trading log for the trend-filter portfolio. Places no orders.

``log`` records what the rule holds as of the latest finished trading day, next
to the unfiltered benchmark. ``score`` compares the two on days after each
record was made. Commit the log after each entry so its date can be checked.

    python scripts/paper_trade.py log      # run about once a month
    python scripts/paper_trade.py score
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent)]

from improved_portfolio import COST, download, portfolio

LOG = Path(__file__).resolve().parents[1] / "paper_trading" / "log.jsonl"
STRATEGIES = {"trend": True, "benchmark": False}


def today_utc() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc).date())


def finished_days(close: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    """Drop today's unfinished bar and refuse a badly incomplete download."""
    close = close[close["SPY"].notna() & (close.index < today)]
    missing = close.columns[close.iloc[-1].isna()]
    if len(missing) > 0.05 * close.shape[1]:
        raise SystemExit(f"{len(missing)} tickers have no price on the last day; retry later")
    return close


def make_entry(close: pd.DataFrame, cash: pd.Series, today: pd.Timestamp) -> dict:
    weights = {}
    for name, trend in STRATEGIES.items():
        last = portfolio(close, cash, trend, False)[1].iloc[-1]
        weights[name] = {t: round(float(v), 6) for t, v in last.items() if v > 0}
    return {"logged_on": str(today.date()), "data_through": str(close.index[-1].date()),
            "weights": weights}


def score(entries: list[dict], close: pd.DataFrame, cash: pd.Series) -> pd.DataFrame:
    """Daily excess returns, using each record only after the day it was made."""
    daily = close.pct_change(fill_method=None).sub(cash, axis=0)
    out = {}
    for name in STRATEGIES:
        held = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
        for entry in entries:
            later = close.index[close.index > pd.Timestamp(entry["logged_on"])]
            if len(later):
                row = pd.Series(entry["weights"][name]).reindex(close.columns).fillna(0.0)
                held.loc[later] = row.to_numpy()
        held = held.dropna(how="all")
        traded = held.diff().abs().sum(axis=1)
        traded.iloc[:1] = held.iloc[:1].abs().sum(axis=1)
        out[name] = (held * daily.loc[held.index].fillna(0.0)).sum(axis=1) - COST * traded
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["log", "score"])
    command = ap.parse_args().command
    entries = [json.loads(x) for x in LOG.read_text().splitlines()] if LOG.exists() else []
    close, bill = download()
    close = finished_days(close, today_utc())
    cash = bill.reindex(close.index).ffill() / 100.0 / 252.0

    if command == "log":
        entry = make_entry(close, cash, today_utc())
        if entries and entries[-1]["data_through"] >= entry["data_through"]:
            raise SystemExit(f"already logged through {entries[-1]['data_through']}")
        LOG.parent.mkdir(exist_ok=True)
        with LOG.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        for name, weights in entry["weights"].items():
            top = sorted(weights.items(), key=lambda kv: -kv[1])[:5]
            print(f"{name}: {len(weights)} ETFs, {sum(weights.values()):.0%} invested; "
                  "largest " + ", ".join(f"{t} {v:.1%}" for t, v in top))
        return

    if not entries:
        raise SystemExit("nothing logged yet")
    returns = score(entries, close, cash)
    if returns.empty:
        raise SystemExit("no trading day has finished since the first record")
    wealth = (1.0 + returns).cumprod()
    print(f"{len(returns)} trading days since {returns.index[0].date()} (after costs, above cash)")
    for name in returns:
        fall = (wealth[name] / wealth[name].cummax().clip(lower=1.0) - 1).min()
        print(f"  {name:10} total {wealth[name].iloc[-1] - 1:+.2%}   worst fall {fall:.2%}")
    if len(returns) < 252:
        print("Less than a year of days: too short to tell the two apart.")


if __name__ == "__main__":
    main()

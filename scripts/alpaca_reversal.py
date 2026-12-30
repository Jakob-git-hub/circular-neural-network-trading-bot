"""The 15:30 reversal on Alpaca consolidated data since 2016, with real spreads.

Same rule and yearly 30-ETF universe as fast_executable.py. Fixed before running:
signal from the previous close to 15:30, filled at the close, held to the next
close. 2016-2023 had not been used for this rule. Spreads are sampled on every
63rd trading day. All bars are adjusted for splits and dividends alike.

    python scripts/alpaca_reversal.py <panel folder> --cache <folder>
"""

from __future__ import annotations

import argparse
import sys
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent)]

from alpaca_spreads import BASE, WINDOWS, get_json, half_spread_bp, window_quotes
from fast_executable import liquid_mask, reversal_book
from fast_strategies import summarise
from massive_reversal import evaluate

NAMES = {"t": "time", "o": "open", "c": "close"}


def all_bars(tickers: list[str], timeframe: str, start: str, end: str,
             fetch=get_json) -> pd.DataFrame:
    """Long table of bars, following every page."""
    query = {"symbols": ",".join(tickers), "timeframe": timeframe, "start": start,
             "end": end, "adjustment": "all", "feed": "sip", "limit": 10000}
    rows, token = [], None
    while True:
        extra = {"page_token": token} if token else {}
        page = fetch(f"{BASE}/v2/stocks/bars?{urllib.parse.urlencode(query | extra)}")
        for ticker, found in (page.get("bars") or {}).items():
            rows.extend((ticker, b["t"], b["o"], b["c"]) for b in found)
        token = page.get("next_page_token")
        if not token:
            break
    return pd.DataFrame(rows, columns=["ticker", "time", "open", "close"])


def tables(daily: pd.DataFrame, half_hours: pd.DataFrame):
    """Close by date and the price at 15:30 New York time, one column per ticker."""
    day = pd.to_datetime(daily["time"], utc=True).dt.tz_localize(None).dt.normalize()
    close = daily.assign(date=day).pivot(index="date", columns="ticker", values="close")
    local = pd.to_datetime(half_hours["time"], utc=True).dt.tz_convert("America/New_York")
    late = local.dt.strftime("%H:%M") == "15:30"      # absent on early-close days
    at = half_hours[late].assign(date=local[late].dt.tz_localize(None).dt.normalize())
    return close, at.pivot(index="date", columns="ticker", values="open")


def spread_cost(weights: pd.DataFrame, spreads: pd.DataFrame) -> pd.Series:
    """Daily cost if each ETF's trade pays its own median 15:59 half spread."""
    late = spreads[spreads["window"] == "15:59"]
    bp = late.groupby(["year", "ticker"])["bp"].median().unstack()
    bp = bp.reindex(index=weights.index.year, columns=weights.columns)
    bp = bp.apply(lambda row: row.fillna(row.median()), axis=1).set_axis(weights.index)
    held = weights.shift(1).fillna(0.0)
    return (held.diff().abs() * bp).sum(axis=1) * 1e-4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--start", default="2016-01-04")
    ap.add_argument("--end", default="2026-12-29")
    args = ap.parse_args()
    panel = pd.concat(pd.read_csv(args.folder / f"{n}.csv", parse_dates=["date"])
                      for n in ("core", "extra"))
    y_close, volume = (panel.pivot(index="date", columns="ticker", values=f)
                       for f in ("close", "volume"))
    mask = liquid_mask(y_close, volume)[args.start:args.end]
    tickers = sorted(mask.columns[mask.any()])

    args.cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for name, timeframe in (("daily", "1Day"), ("half", "30Min")):
        path = args.cache / f"{name}.csv"
        if not path.exists():
            all_bars(tickers, timeframe, args.start, args.end).to_csv(path, index=False)
        frames.append(pd.read_csv(path))
    close, at_1530 = tables(*frames)
    print(f"{len(close)} days, {len(tickers)} tickers, "
          f"15:30 price on {len(at_1530)} days")

    mask = mask.reindex(columns=close.columns, fill_value=False)
    gross, traded = evaluate(close, at_1530.reindex(columns=close.columns), mask)
    rows = {str(y): summarise(g, traded[g.index]) for y, g in gross.groupby(gross.index.year)}
    for label, a, b in (("2016-2023 (unused)", "2016", "2023"),
                        ("2024-2026", "2024", "2026"), ("all", "2016", "2026")):
        rows[label] = summarise(gross[a:b], traded[a:b])
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:+.2f}"))

    path = args.cache / "spreads.csv"
    done = set()
    if path.exists():
        done = set(pd.read_csv(path)[["day", "ticker", "window"]].itertuples(index=False, name=None))
    else:
        path.write_text("day,ticker,window,year,bp\n")
    for day in close.index[10::63]:
        held = mask.columns[mask.loc[day]] if day in mask.index else []
        for t in held:
            for window, hm in WINDOWS.items():
                key = (str(day.date()), t, window)
                if key in done:
                    continue
                value = half_spread_bp(window_quotes(t, key[0], *hm))
                with path.open("a") as f:
                    f.write(f"{key[0]},{t},{window},{day.year},{value}\n")
    spreads = pd.read_csv(path)
    per_name = spreads.groupby(["year", "window", "ticker"])["bp"].median()
    print("\nhalf spread in bp: mean over the ETFs of each ETF's median")
    print(per_name.groupby(["year", "window"]).mean().unstack().round(2).to_string())


    # added after the first results: what the measured spreads would have cost
    at = at_1530.reindex(columns=close.columns)
    days = at.index.intersection(close.index).intersection(mask.index)
    move = at.loc[days] / close.shift(1).loc[days] - 1.0
    cost = spread_cost(reversal_book(move, mask.loc[days]), spreads)[gross.index]
    net = gross - cost
    print("\nSharpe after paying each ETF's measured half spread")
    for label, a, b in (("2016-2023", "2016", "2023"), ("2024-2026", "2024", "2026"),
                        ("all", "2016", "2026")):
        r = net[a:b]
        print(f"  {label:10} {r.mean() / r.std() * np.sqrt(252):+.2f}   "
              f"{r.mean() * 252:+.1%} a year   cost {cost[a:b].mean() / traded[a:b].mean() * 1e4:.2f} bp")

if __name__ == "__main__":
    main()

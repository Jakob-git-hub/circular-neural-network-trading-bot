"""Download price bars from Massive (formerly Polygon.io).

The key is read from MASSIVE_API_KEY, or left out so that a proxy can add it.
It is never written to a file or a URL. Bars are adjusted for splits but NOT
for dividends, unlike the Yahoo Finance panels, so do not mix the two.

    python scripts/fetch_massive.py SPY QQQ --span hour --start 2024-01-01 \
        --end 2026-12-28 --out bars.csv
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent)]

from certificates import context

BASE = "https://api.massive.com"
FIELDS = {"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}


def get_json(url: str, tries: int = 6, wait: float = 15.0) -> dict:
    if not url.startswith(BASE + "/"):
        raise ValueError(f"refusing to send the key to {url!r}")
    headers = {"User-Agent": "research-client"}
    if os.environ.get("MASSIVE_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['MASSIVE_API_KEY']}"
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers),
                                        timeout=60, context=context()) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == tries - 1:   # 429: rate limit
                raise
            time.sleep(wait)
    raise RuntimeError("unreachable")


def trading_date(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The session a daily bar belongs to: the UTC date of its time stamp.

    Massive stamps daily bars at 00:00 New York time or at 02:00 UTC, which is
    the previous evening in New York, so the local date can be a day early.
    """
    return index.tz_convert("UTC").tz_localize(None).normalize()


def bars(ticker: str, span: str, start: str, end: str, multiplier: int = 1,
         fetch=get_json) -> pd.DataFrame:
    """All bars of one ticker, indexed by New York bar start (daily: by date)."""
    url = (f"{BASE}/v2/aggs/ticker/{ticker}/range/{multiplier}/{span}/{start}/{end}"
           "?adjusted=true&sort=asc&limit=50000")
    rows = []
    while url:
        page = fetch(url)
        rows.extend(page.get("results") or [])
        url = page.get("next_url")
    if not rows:
        raise SystemExit(f"no bars for {ticker}; check the dates and what your plan includes")
    frame = pd.DataFrame(rows)
    index = pd.to_datetime(frame["t"], unit="ms", utc=True).dt.tz_convert("America/New_York")
    index = pd.DatetimeIndex(index, name="time")
    if span == "day":
        index = trading_date(index)
    return frame.rename(columns=FIELDS)[list(FIELDS.values())].set_axis(index)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tickers", nargs="+")
    ap.add_argument("--span", default="day", choices=["minute", "hour", "day"])
    ap.add_argument("--multiplier", type=int, default=1)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    panel = pd.concat(
        bars(t, args.span, args.start, args.end, args.multiplier).assign(ticker=t)
        for t in args.tickers)
    panel.to_csv(args.out)
    print(f"{args.out}: {len(panel)} bars, {panel.index.min()} to {panel.index.max()}")


if __name__ == "__main__":
    main()

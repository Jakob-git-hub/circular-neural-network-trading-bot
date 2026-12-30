"""Measure real bid/ask spreads from Alpaca's consolidated (SIP) quotes.

Half the quoted spread is the cost of one trade that crosses the market. It is
sampled in the minute after 15:30 and the minute before 16:00 New York time.

Keys are read from APCA_API_KEY_ID and APCA_API_SECRET_KEY when set, otherwise
left for a proxy to add. They are never written to a file or a URL.

    python scripts/alpaca_spreads.py SPY XLE GDX --days 2026-12-21 2026-12-22
"""

from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent)]

from certificates import context

BASE = "https://data.alpaca.markets"
NY = ZoneInfo("America/New_York")
WINDOWS = {"15:30": (15, 30), "15:59": (15, 59)}
HEADERS = {"APCA-API-KEY-ID": "APCA_API_KEY_ID",
           "APCA-API-SECRET-KEY": "APCA_API_SECRET_KEY"}


def get_json(url: str) -> dict:
    if not url.startswith(BASE + "/"):
        raise ValueError(f"refusing to send keys to {url!r}")
    headers = {"User-Agent": "research-client"}
    headers.update({h: os.environ[v] for h, v in HEADERS.items() if os.environ.get(v)})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers),
                                        timeout=60, context=context()) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == 7:        # 429: 200 requests a minute
                raise
            time.sleep(10)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            broken = isinstance(getattr(error, "reason", None), ssl.SSLCertVerificationError)
            if broken or attempt == 7:                   # a dropped connection is retried
                raise
            time.sleep(5)
    raise RuntimeError("unreachable")


def half_spread_bp(quotes: list[dict]) -> float:
    """Median half spread of the valid quotes, in basis points of the mid price."""
    q = np.array([(x["bp"], x["ap"]) for x in quotes], float)
    q = q[(q[:, 0] > 0) & (q[:, 1] >= q[:, 0])] if len(q) else q
    if not len(q):
        return np.nan
    return float(np.median((q[:, 1] - q[:, 0]) / (q[:, 1] + q[:, 0])) * 1e4)


def window_quotes(ticker: str, day: str, hour: int, minute: int, fetch=get_json) -> list:
    """Quotes in one minute; only the first 1,000 are sampled."""
    start = datetime.fromisoformat(day).replace(hour=hour, minute=minute, tzinfo=NY)
    query = urllib.parse.urlencode({
        "start": start.isoformat(), "end": (start + timedelta(seconds=59)).isoformat(),
        "feed": "sip", "limit": 1000})
    return fetch(f"{BASE}/v2/stocks/{ticker}/quotes?{query}").get("quotes") or []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tickers", nargs="+")
    ap.add_argument("--days", nargs="+", required=True)
    args = ap.parse_args()
    rows = {t: {name: np.nanmedian([half_spread_bp(window_quotes(t, d, *hm))
                                    for d in args.days])
                for name, hm in WINDOWS.items()} for t in args.tickers}
    table = pd.DataFrame(rows).T
    print(table.to_string(float_format=lambda v: f"{v:.2f}"))
    print("median across tickers, bp:", table.median().round(2).to_dict())


if __name__ == "__main__":
    main()

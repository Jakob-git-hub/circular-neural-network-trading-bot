"""Download daily adjusted close and volume for a broad set of ETFs.

    pip install yfinance
    python scripts/fetch_etf_panel.py data/etf_panel.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import yfinance as yf

TICKERS = (
    "XLB XLE XLF XLI XLK XLP XLU XLV XLY "                      # US sectors
    "SPY QQQ IWM DIA MDY "                                       # US indices
    "EFA EEM EWA EWC EWD EWG EWH EWI EWJ EWL EWM EWN EWP EWQ "  # countries
    "EWS EWT EWU EWW EWY EWZ "
    "TLT IEF SHY LQD HYG TIP "                                   # bonds
    "GLD SLV USO DBC UNG VNQ "                                   # real assets
    "UUP FXE FXY"                                                # currencies
).split()


def main() -> None:
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "data/etf_panel.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = yf.download(TICKERS, start="2007-01-01", auto_adjust=True,
                      progress=False, threads=4)
    panel = raw[["Close", "Volume"]].stack(level=1, future_stack=True).dropna()
    panel.index.names = ["date", "ticker"]
    panel.columns = [c.lower() for c in panel.columns]
    panel.to_csv(target)
    counts = panel.groupby(level="ticker").size()
    print(f"{len(counts)} of {len(TICKERS)} tickers, {counts.min()}-{counts.max()} days")


if __name__ == "__main__":
    main()

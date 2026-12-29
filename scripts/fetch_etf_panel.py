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


# more assets to learn from
EXTRA = ("XBI XOP XME XRT XHB KBE KRE SMH IBB ITB IYR IYT VGK VPL ILF FXI "
         "IWD IWF IJR VTV VUG AGG DBA DBB GDX FXB FXA FXC").split()
# never used to choose anything: the final check
HOLDOUT = ("IYF IYH IYE IYK IYC IYJ IYM IYW IYZ IDU OIH PPH RSP IWN IWO IJH "
           "VB VO EZU EPP EZA TUR THD ECH FXF SLX MOO PHO").split()
# a second never-used set, for checking the feature engineering
FRESH = ("IGV SOXX IGE IGM FDN PBW DVY SDY VIG RWX IGF IAU DBE DBP PPA ITA IHI "
         "IHF KIE KCE XSD GXC SCZ EFV EFG IWB IWV SHV MBB BWX").split()
# market-wide series: volatility index, 3-month version, 10y and 3m yields
MACRO = "^VIX ^VIX3M ^TNX ^IRX".split()


def download(tickers, target: Path) -> None:
    raw = yf.download(tickers, start="2007-01-01", auto_adjust=True,
                      progress=False, threads=4)
    panel = raw[["Open", "High", "Low", "Close", "Volume"]].stack(level=1, future_stack=True).dropna(
        subset=["Close"])
    panel.index.names = ["date", "ticker"]
    panel.columns = [c.lower() for c in panel.columns]
    panel.to_csv(target)
    counts = panel.groupby(level="ticker").size()
    print(f"{target.name}: {len(counts)} of {len(tickers)} tickers, "
          f"{counts.min()}-{counts.max()} days")


def main() -> None:
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "data/etf_panel.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    download(TICKERS, target)
    for name, tickers in [("extra", EXTRA), ("holdout", HOLDOUT), ("fresh", FRESH),
                          ("macro", MACRO)]:
        download(tickers, target.with_name(f"{name}.csv"))


if __name__ == "__main__":
    main()

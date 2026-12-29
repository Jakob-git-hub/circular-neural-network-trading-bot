"""Research-based portfolio rules, tested once on 1988-1999 mutual funds.

  blend    trend judged over 1, 3 and 12 months (Hurst, Ooi, Pedersen 2017)
  classes  equal risk per asset class (Asness, Frazzini, Pedersen 2012)

Rules and fund list were fixed before any result was computed. Returns are after
5 bp costs and above the T-bill rate. The ETF periods have been seen before.

    python scripts/research_portfolio.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent)]

from improved_portfolio import download, portfolio, stats

# long-lived US mutual funds; picked for their history, so level is flattered
FUNDS = {
    "equity": ("VFINX VWNDX VEXMX FCNTX FMAGX FSPTX FSENX FSPHX FSUTX FSELX "
               "FIDSX VGPMX VWIGX VTRIX").split(),
    "bond": "VBMFX VUSTX VFITX VFISX VWESX VWEHX".split(),
}
ETF_CLASSES = {
    "bond": "TLT IEF SHY LQD HYG TIP AGG".split(),
    "commodity": "GLD SLV USO DBC UNG DBA DBB".split(),
    "currency": "UUP FXE FXY FXB FXA FXC FXF".split(),
}
BLEND = (21, 63, 252)
VARIANTS = {"hold everything": (False, False), "12-month trend": (True, False),
            "blend": (BLEND, False), "classes": (False, True),
            "classes + blend": (BLEND, True)}


def class_map(columns, groups, default="equity") -> dict:
    lookup = {t: name for name, tickers in groups.items() for t in tickers}
    return {t: lookup.get(t, default) for t in columns}


def sharpe_difference(a: np.ndarray, b: np.ndarray, block=63, reps=2000, seed=0):
    """95% interval of Sharpe(a) - Sharpe(b), resampling blocks of days together."""
    rng = np.random.default_rng(seed)
    n = len(a)
    starts = rng.integers(0, n, (reps, n // block + 1))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]
    sr = lambda x: x[idx].mean(1) / x[idx].std(1) * np.sqrt(252)
    return np.percentile(sr(a) - sr(b), [2.5, 97.5])


def run(close, cash, classes, start, end) -> pd.DataFrame:
    rows, base = {}, None
    for name, (trend, by_class) in VARIANTS.items():
        r = portfolio(close, cash, trend, False, classes if by_class else None)[0][start:end]
        row = stats(r)
        if base is None:
            base = r
        else:
            low, high = sharpe_difference(r.to_numpy(), base.to_numpy())
            row["vs hold, 95%"] = f"{low:+.2f} to {high:+.2f}"
        rows[name] = row
    return pd.DataFrame(rows).T.fillna("")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", help="folder holding close.csv from improved_portfolio.py")
    args = ap.parse_args()
    import yfinance as yf

    tickers = [t for group in FUNDS.values() for t in group]
    funds = yf.download(tickers, start="1980-01-01", auto_adjust=True,
                        progress=False, threads=4)["Close"]
    bill = yf.download(["^IRX"], start="1980-01-01", progress=False)["Close"]["^IRX"]
    funds = funds[funds["VFINX"].notna()]
    sets = [("1988-1999 mutual funds (never used)", funds, bill,
             class_map(funds.columns, {"bond": FUNDS["bond"]}), "1988-01-01", "1999-12-31")]
    if args.cache:
        etf = pd.read_csv(Path(args.cache) / "close.csv", index_col=0, parse_dates=True)
        etf_bill = pd.read_csv(Path(args.cache) / "bill.csv", index_col=0,
                               parse_dates=True).iloc[:, 0]
        etf = etf[etf["SPY"].notna()]
        for a, b in [("2000", "2006"), ("2007", "2012"), ("2013", "2026")]:
            sets.append((f"{a}-{b} ETFs (seen before)", etf, etf_bill,
                         class_map(etf.columns, ETF_CLASSES), f"{a}-01-01", f"{b}-12-31"))

    for title, close, rate, classes, start, end in sets:
        cash = rate.reindex(close.index).ffill() / 100.0 / 252.0
        live = close[start:end]
        print(f"\n== {title}: {int(live.iloc[0].notna().sum())} to "
              f"{int(live.iloc[-1].notna().sum())} assets")
        table = run(close, cash, classes, start, end)
        print(table.to_string(float_format=lambda v: f"{v:+.2f}"))


if __name__ == "__main__":
    main()

"""The 15:30 reversal of fast_executable.py, rerun on Massive prices.

Same rule and same 30-ETF universe (chosen from the Yahoo panel's volume of the
year before). Signal: yesterday's close to the price at 15:30. Fill: the official
close, held to the next official close. Prices are not dividend-adjusted. Both
sources are also scored on the days they share.

    python scripts/massive_reversal.py <panel folder> --cache <folder>
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent)]

from fast_executable import liquid_mask, reversal_book, run
from fast_strategies import summarise
from fetch_massive import bars, get_json, trading_date

PAUSE = 12.5            # seconds between requests: the free plan allows 5 a minute


def slow_fetch(url: str) -> dict:
    time.sleep(PAUSE)
    return get_json(url)


def cached(path: Path, make) -> pd.DataFrame:
    if not path.exists():
        make().to_csv(path)
    frame = pd.read_csv(path)
    index = pd.to_datetime(frame["time"], utc=True).dt.tz_convert("America/New_York")
    return frame.drop(columns="time").set_axis(pd.DatetimeIndex(index))


def panels(tickers: list[str], start: str, end: str, cache: Path):
    """Official daily closes and the price at 15:30, one column per ticker."""
    cache.mkdir(parents=True, exist_ok=True)
    close, at_1530 = {}, {}
    for n, t in enumerate(tickers, 1):
        day = cached(cache / f"{t}_day.csv",
                     lambda: bars(t, "day", start, end, fetch=slow_fetch))
        half = cached(cache / f"{t}_30m.csv",
                      lambda: bars(t, "minute", start, end, 30, fetch=slow_fetch))
        late = half[half.index.strftime("%H:%M") == "15:30"]
        close[t] = day["close"].set_axis(trading_date(day.index))
        at_1530[t] = late["open"].set_axis(late.index.tz_localize(None).normalize())
        print(f"{n}/{len(tickers)} {t}: {len(day)} days", flush=True)
    return pd.DataFrame(close), pd.DataFrame(at_1530)


def evaluate(close: pd.DataFrame, at_1530: pd.DataFrame, mask: pd.DataFrame,
             prior: pd.DataFrame | None = None):
    """``close`` earns the returns; ``prior`` must be on the same price basis as
    ``at_1530`` (default: ``close``), or dividend adjustments leak into the signal."""
    days = at_1530.index.intersection(close.index).intersection(mask.index)
    base = close if prior is None else prior.reindex(close.index)[close.columns]
    move = at_1530.loc[days] / base.shift(1).loc[days] - 1.0
    gross, traded = run(reversal_book(move, mask.loc[days, move.columns]),
                        close.pct_change(fill_method=None).loc[days])
    return gross.iloc[1:], traded.iloc[1:]


def yahoo_panels(tickers: list[str]):
    """The same two price tables from Yahoo's hourly bars (about two years)."""
    import yfinance as yf

    bars_ = yf.download(tickers, period="729d", interval="1h", auto_adjust=True,
                        progress=False, threads=4)
    bars_.index = bars_.index.tz_convert("America/New_York").tz_localize(None)
    late = bars_[bars_.index.strftime("%H:%M") == "15:30"]["Open"]
    close = bars_["Close"].groupby(bars_.index.normalize()).last()
    return close, late.set_axis(late.index.normalize())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--start", default="2025-01-02")
    ap.add_argument("--end", default="2026-12-28")
    args = ap.parse_args()
    panel = pd.concat(pd.read_csv(args.folder / f"{n}.csv", parse_dates=["date"])
                      for n in ("core", "extra"))
    y_close, volume = (panel.pivot(index="date", columns="ticker", values=f)
                       for f in ("close", "volume"))
    mask = liquid_mask(y_close, volume)
    tickers = sorted(mask.columns[mask.loc[args.start:args.end].any()])
    close, at_1530 = panels(tickers, args.start, args.end, args.cache)

    y_day = panel.pivot(index="date", columns="ticker", values="close")[tickers]
    y_hourly, y_1530 = yahoo_panels(tickers)
    shared = (at_1530.dropna(how="all").index.intersection(y_1530.index)
              .intersection(y_day.index).intersection(mask.index)
              .intersection(close.index))
    rows = {}
    sources = {"Massive": (close, at_1530, None), "Yahoo": (y_day, y_1530, y_hourly)}
    for name, (c, p, prior) in sources.items():
        gross, traded = evaluate(c.loc[shared], p.reindex(shared)[tickers], mask[tickers],
                                 prior)
        rows[name] = summarise(gross, traded)
    print(f"\n{shared[0]:%Y-%m-%d} to {shared[-1]:%Y-%m-%d}, {len(shared) - 1} shared days, "
          f"{len(tickers)} tickers used")
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:+.2f}"))


if __name__ == "__main__":
    main()

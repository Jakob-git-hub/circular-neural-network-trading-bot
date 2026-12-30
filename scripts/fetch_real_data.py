"""Write real OHLCV CSVs for scripts/evaluate_real.py, without Yahoo Finance.

Sources: Binance's public data bucket (BTC and ETH, daily) and sample data
shipped with the ``arch`` (S&P 500, Nasdaq) and ``backtesting`` (Google,
EUR/USD hourly) packages.

    pip install arch backtesting
    python scripts/fetch_real_data.py data/
"""

from __future__ import annotations

import io
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent)]

from certificates import context

BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
COLUMNS = ["open", "high", "low", "close", "volume"]


def binance_daily(symbol: str, first: int = 2018, last: int = 2025) -> pd.DataFrame:
    frames = []
    for year in range(first, last + 1):
        for month in range(1, 13):
            name = f"{symbol}-1d-{year}-{month:02d}.zip"
            url = f"{BUCKET}/data/spot/monthly/klines/{symbol}/1d/{name}"
            try:
                raw = urllib.request.urlopen(url, timeout=30, context=context()).read()
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    continue
                raise
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                df = pd.read_csv(z.open(z.namelist()[0]), header=None)
            df = df[pd.to_numeric(df[0], errors="coerce").notna()].astype(float)
            # timestamps switched from milliseconds to microseconds in 2025
            ms = df[0].where(df[0] < 1e14, df[0] / 1000)
            out = df[[1, 2, 3, 4, 5]].set_axis(COLUMNS, axis=1)
            out.index = pd.to_datetime(ms, unit="ms")
            frames.append(out)
    return pd.concat(frames).sort_index()


def packaged() -> dict[str, pd.DataFrame]:
    from arch.data import nasdaq, sp500
    from backtesting.test import EURUSD, GOOG

    out = {}
    for name, df in [("SP500", sp500.load()), ("NASDAQ", nasdaq.load()),
                     ("GOOG", GOOG), ("EURUSD_1h", EURUSD)]:
        df = df.rename(columns=str.lower)
        out[name] = df[COLUMNS]
    return out


def main() -> None:
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    target.mkdir(parents=True, exist_ok=True)
    series = packaged()
    for symbol in ("BTCUSDT", "ETHUSDT"):
        series[symbol] = binance_daily(symbol)
    for name, df in series.items():
        df.to_csv(target / f"{name}.csv", index_label="date")
        print(f"{name:>10}: {len(df)} bars, {df.index[0]} to {df.index[-1]}")


if __name__ == "__main__":
    main()

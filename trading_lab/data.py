"""Prices for the lab: downloaded once from Alpaca, then read from disk.

Daily bars for about 500 stocks and 135 ETFs since 2016, plus each day's prices
at 15:00 and 15:30 New York time. The dates are fixed so that every model is
tested on the same days. Works with a free Alpaca plan, which allows 200
requests a minute; the download can be stopped and continued.
"""

from __future__ import annotations

import datetime as dt
import sys
import urllib.error
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

from alpaca_spreads import BASE, get_json, half_spread_bp, window_quotes
from fast_executable import liquid_mask
from transformer import ALL as ETFS
from transformer_big import STOCKS, join

DEFAULT = ROOT / "data" / "lab"
SPREADS = Path(__file__).with_name("spreads.csv")
START, END = "2016-01-04", "2026-12-29"
NY = ZoneInfo("America/New_York")
UNUSED = ("first_half_hour", "early_volume")     # need bars the lab does not fetch


def etf_candidates() -> list[str]:
    from fetch_etf_panel import EXTRA, TICKERS
    return sorted(set(TICKERS) | set(EXTRA))


def _pages(symbols, fetch=get_json, **query):
    query = {"symbols": ",".join(symbols), "feed": "sip", "limit": 10000} | query
    token = None
    while True:
        extra = {"page_token": token} if token else {}
        page = fetch(f"{BASE}/v2/stocks/bars?{urllib.parse.urlencode(query | extra)}")
        for symbol, bars in (page.get("bars") or {}).items():
            for bar in bars:
                yield symbol, bar
        token = page.get("next_page_token")
        if not token:
            return


def _daily(symbols, adjustment) -> list:
    try:
        return [(s, b["t"][:10], b["o"], b["h"], b["l"], b["c"], b["v"]) for s, b in _pages(
            symbols, timeframe="1Day", start=START, end=END, adjustment=adjustment)]
    except urllib.error.HTTPError as error:          # one unknown symbol fails a group
        if error.code not in (400, 422):
            raise
        if len(symbols) == 1:
            return []
        half = len(symbols) // 2
        return _daily(symbols[:half], adjustment) + _daily(symbols[half:], adjustment)


def early_close(day: dt.date) -> bool:
    """13:00 closes: 3 July, the day after Thanksgiving and Christmas Eve."""
    return ((day.month, day.day) in ((7, 3), (12, 24)) and day.weekday() < 4
            or day.month == 11 and day.weekday() == 4 and 23 <= day.day <= 29)


def _afternoon(day: str, symbols, fetch=get_json) -> pd.DataFrame:
    """Unadjusted prices at 15:00 and 15:30 for one day."""
    at = lambda h, m, s=0: dt.datetime.combine(dt.date.fromisoformat(day),
                                               dt.time(h, m, s), NY).isoformat()
    rows = {}
    for symbol, bar in _pages(symbols, fetch, timeframe="30Min", start=at(15, 0),
                              end=at(15, 30, 59), adjustment="raw"):
        time = pd.Timestamp(bar["t"]).tz_convert(NY).strftime("%H:%M")
        if time in ("15:00", "15:30"):
            rows.setdefault(symbol, {})[{"15:00": "p15", "15:30": "p1530"}[time]] = bar["o"]
    out = pd.DataFrame.from_dict(rows, orient="index", columns=["p15", "p1530"])
    return out.rename_axis("ticker").assign(date=day).reset_index()


def download(folder: Path = DEFAULT) -> None:
    try:
        _download(Path(folder))
    except urllib.error.HTTPError as error:
        if error.code not in (401, 403):
            raise
        raise SystemExit("Alpaca refused the keys. Check APCA_API_KEY_ID and "
                         "APCA_API_SECRET_KEY (making a new key can switch off the old one), "
                         "then run this again: finished months are kept.") from None


def _download(folder: Path) -> None:
    (folder / "afternoon").mkdir(parents=True, exist_ok=True)
    for kind in ("all", "raw"):
        path = folder / f"daily_{kind}.csv"
        if not path.exists():
            symbols = sorted(set(ETFS) | set(STOCKS))
            groups = [symbols[i:i + 50] for i in range(0, len(symbols), 50)]
            with ThreadPoolExecutor(4) as pool:
                rows = sum(pool.map(lambda g: _daily(g, kind), groups), [])
            pd.DataFrame(rows, columns=["ticker", "date", "open", "high", "low", "close",
                                        "volume"]).to_csv(path, index=False)
            print(f"daily prices ({kind}): {len({r[0] for r in rows})} symbols", flush=True)
    daily = pd.read_csv(folder / "daily_raw.csv", usecols=["ticker", "date"])
    symbols, days = sorted(daily["ticker"].unique()), pd.Series(sorted(daily["date"].unique()))
    for month, group in days.groupby(days.str[:7]):
        path = folder / "afternoon" / f"{month}.csv"
        if path.exists():
            continue
        wanted = [d for d in group if not early_close(dt.date.fromisoformat(d))]
        with ThreadPoolExecutor(8) as pool:
            parts = list(pool.map(lambda d: _afternoon(d, symbols), wanted))
        pd.concat(parts).to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").rename(path)                # no half-written months
        print(f"afternoon prices: {month}", flush=True)


def load(folder: Path = DEFAULT) -> dict[str, pd.DataFrame]:
    """Tables of dates by tickers. All prices adjusted for splits and dividends."""
    wide = lambda t, c: t.pivot(index="date", columns="ticker", values=c)
    daily, raw = (pd.read_csv(Path(folder) / f"daily_{k}.csv", parse_dates=["date"])
                  for k in ("all", "raw"))
    out = {c: wide(daily, c) for c in ("open", "high", "low", "close")}
    out["day_volume"] = wide(daily, "volume").astype(float)
    late = pd.concat(pd.read_csv(p, parse_dates=["date"])
                     for p in sorted((Path(folder) / "afternoon").glob("*.csv")))
    factor = out["close"] / wide(raw, "close")
    for name in ("p15", "p1530"):
        out[name] = (wide(late, name) * factor).reindex_like(out["close"])
    return out


def as_transformer_data(d: dict, tickers) -> dict:
    """The table names scripts/transformer.py expects, from what the lab has."""
    d = {k: v.reindex(columns=tickers) for k, v in d.items()}
    points = [d["open"], d["p15"], d["p1530"]]
    high = np.maximum(np.maximum(*points[:2]), points[2])
    low = np.minimum(np.minimum(*points[:2]), points[2])
    return d | {"high": high, "low": low, "p10": d["open"], "volume": d["day_volume"] * 0 + 1.0}


def universe(d: dict) -> pd.DataFrame:
    """True where the ETF was among the 30 most traded of the year before."""
    names = [t for t in etf_candidates() if t in d["close"]]
    mask = liquid_mask(d["close"][names], d["day_volume"][names])
    return mask.reindex(columns=d["close"].columns, fill_value=False).astype(bool)


def prepare(folder: Path = DEFAULT) -> None:
    """Build the model inputs once and keep them next to the prices."""
    folder = Path(folder)
    d = load(folder)
    have = d["close"].columns
    etfs = [t for t in ETFS if t in have]
    stocks = [t for t in STOCKS if t in have and t not in etfs]
    x, names, y, valid, n_etf, dates = join(as_transformer_data(d, etfs),
                                            as_transformer_data(d, stocks))
    keep = [i for i, n in enumerate(names) if n not in UNUSED]
    np.save(folder / "x.npy", x[:, :, keep])
    np.savez(folder / "rest.npz", y=y, valid=valid, n_etf=n_etf,
             names=[names[i] for i in keep], tickers=etfs + stocks, dates=dates.to_numpy())
    print(f"{len(dates)} days, {len(etfs)} ETFs, {len(stocks)} stocks, {len(keep)} inputs")


def measure_spreads(folder: Path = DEFAULT, path: Path = SPREADS) -> None:
    """Median half spread in the last minute, on every 63rd trading day."""
    d = load(folder)
    mask = universe(d)
    jobs = [(day, t) for day in mask.index[10::63] if not early_close(day.date())
            for t in mask.columns[mask.loc[day]]]

    def one(job):
        day, t = job
        return (str(day.date()), t, "15:59", day.year,
                half_spread_bp(window_quotes(t, str(day.date()), 15, 59)))

    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(one, jobs))
    pd.DataFrame(rows, columns=["day", "ticker", "window", "year", "bp"]).to_csv(path, index=False)

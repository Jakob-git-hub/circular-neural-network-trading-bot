"""Daily paper run of the reversal strategy in fast_executable.py. No orders.

``log`` must run on a trading day between 15:30 and 15:50 New York time. It
records the weights implied by prices at 15:30, to be filled in that day's
closing auction and held to the next close. ``score`` marks finished records
against the closing prices, also with the book sized by the previous day's VIX
(a shadow variant from reversal_improvements.py; the records do not change).
Commit and push the log straight after each record.

    python scripts/paper_reversal.py log
    python scripts/paper_reversal.py score
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent)]

from fast_executable import TOP, liquid_mask, reversal_book
from fetch_etf_panel import EXTRA, TICKERS

LOG = Path(__file__).resolve().parents[1] / "paper_trading" / "reversal.jsonl"
NY = ZoneInfo("America/New_York")
COSTS_BP = (0, 1, 2)
MAX_MISSING = 3


def in_window(now: datetime) -> bool:
    return now.weekday() < 5 and time(15, 30) <= now.time() <= time(15, 50)


def universe(close: pd.DataFrame, volume: pd.DataFrame, year: int) -> list[str]:
    """The most traded ETFs of the year before ``year``."""
    last = close.index.year == year - 1
    probe = pd.Timestamp(year=year, month=1, day=2)
    c = pd.concat([close[last], close.iloc[-1:].set_axis([probe])])
    v = pd.concat([volume[last], volume.iloc[-1:].set_axis([probe])])
    mask = liquid_mask(c, v).loc[probe]
    return sorted(mask.index[mask])


def make_record(now: datetime, prior_close: pd.Series, at_1530: pd.Series) -> dict:
    names = prior_close.index
    price = at_1530.reindex(names)
    if price.isna().sum() > MAX_MISSING:
        raise SystemExit(f"{int(price.isna().sum())} ETFs have no 15:30 price; not logging")
    move = (price / prior_close - 1.0).to_frame().T
    weights = reversal_book(move, move.notna()).iloc[0]
    return {"date": str(now.date()), "logged_at": now.isoformat(timespec="seconds"),
            "weights": {t: round(float(w), 6) for t, w in weights.items() if w != 0},
            "price_1530": {t: round(float(p), 4) for t, p in price.dropna().items()}}


def score(records: list[dict], close: pd.DataFrame) -> pd.DataFrame:
    """One row per finished record: return to the next close, and amount traded.

    A position carries over only if there is a record on the next trading day;
    otherwise it is closed, and that trade is charged too.
    """
    by_date = {pd.Timestamp(r["date"]): pd.Series(r["weights"]) for r in records}
    days = list(close.index)
    rows = {}
    for day, weights in sorted(by_date.items()):
        if day not in close.index or day == days[-1]:
            continue
        i = days.index(day)
        move = close.iloc[i + 1] / close.iloc[i] - 1.0
        before = by_date.get(days[i - 1]) if i > 0 else None
        previous = before if before is not None else weights * 0
        traded = weights.sub(previous, fill_value=0).abs().sum()
        if days[i + 1] not in by_date:
            traded += weights.abs().sum()
        gross = float((weights * move.reindex(weights.index).fillna(0.0)).sum())
        rows[day] = {"gross": gross, "traded": float(traded)}
    return pd.DataFrame.from_dict(rows, orient="index")


def vix_scale(vix: pd.Series) -> pd.Series:
    """Yesterday's VIX over its one-year median, at most 2 (as in the backtest)."""
    return (vix / vix.rolling(252, min_periods=126).median()).shift(1).clip(upper=2.0).fillna(1.0)


def scaled(records: list[dict], scale: pd.Series) -> list[dict]:
    out = []
    for r in records:
        k = float(scale.get(pd.Timestamp(r["date"]), np.nan))
        if np.isfinite(k):
            out.append({**r, "weights": {t: w * k for t, w in r["weights"].items()}})
    return out


def daily_history(tickers: list[str], start: str):
    import yfinance as yf

    data = yf.download(tickers, start=start, auto_adjust=True, progress=False, threads=4)
    return data["Close"], data["Volume"]


def prices_at_1530(tickers: list[str], day) -> pd.Series:
    import yfinance as yf

    bars = yf.download(tickers, period="1d", interval="5m", auto_adjust=True,
                       progress=False, threads=4)
    bars.index = bars.index.tz_convert(NY)
    wanted = bars[(bars.index.date == day) & (bars.index.strftime("%H:%M") == "15:30")]
    if wanted.empty:
        raise SystemExit("no 15:30 bar today (holiday, early close, or delayed data)")
    return wanted["Open"].iloc[0]


def read_log() -> list[dict]:
    return [json.loads(x) for x in LOG.read_text().splitlines()] if LOG.exists() else []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["log", "score"])
    command = ap.parse_args().command
    records = read_log()
    now = datetime.now(NY)

    if command == "log":
        if not in_window(now):
            raise SystemExit(f"{now:%a %H:%M} New York is outside 15:30-15:50; not logging")
        if records and records[-1]["date"] == str(now.date()):
            raise SystemExit("today is already logged")
        close, volume = daily_history(list(TICKERS) + EXTRA, f"{now.year - 1}-01-01")
        chosen = universe(close, volume, now.year)
        assert len(chosen) == TOP
        prior = close[close.index.date < now.date()].ffill(limit=1).iloc[-1][chosen]
        record = make_record(now, prior, prices_at_1530(chosen, now.date()))
        if not in_window(datetime.now(NY)):
            raise SystemExit("prices arrived after 15:50; not logging")
        LOG.parent.mkdir(exist_ok=True)
        with LOG.open("a") as f:
            f.write(json.dumps(record) + "\n")
        w = pd.Series(record["weights"]).sort_values()
        print(f"logged {record['date']}: {int((w > 0).sum())} long, {int((w < 0).sum())} short")
        print("largest long ", w.tail(3)[::-1].round(3).to_dict())
        print("largest short", w.head(3).round(3).to_dict())
        return

    if not records:
        raise SystemExit("nothing logged yet")
    held = sorted({t for r in records for t in r["weights"]})
    start = pd.Timestamp(records[0]["date"]) - pd.Timedelta(days=10)
    close, _ = daily_history(held, str(start.date()))
    close = close[close.index.date < now.date()]          # finished days only
    vix, _ = daily_history(["^VIX"], str((start - pd.Timedelta(days=500)).date()))
    scale = vix_scale(vix["^VIX"].dropna())
    versions = {"current rule": records, "sized by VIX": scaled(records, scale)}
    for name, version in versions.items():
        report(name, score(version, close), len(records))


def report(name: str, result: pd.DataFrame, logged: int) -> None:
    if result.empty:
        print(f"{name}: no record has a finished next day yet")
        return
    print(f"{name}: {len(result)} scored days of {logged} records")
    for bp in COSTS_BP:
        net = result["gross"] - bp * 1e-4 * result["traded"]
        line = f"  at {bp} bp: total {(1 + net).prod() - 1:+.2%}"
        if len(net) >= 60:
            line += f", Sharpe {net.mean() / net.std() * np.sqrt(252):+.2f}"
        print(line)
    if len(result) < 500:
        print("  Under two years of days: too few to tell this from luck.")


if __name__ == "__main__":
    main()

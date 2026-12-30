"""Runs one model file in its own process. Started by dashboard/models.py."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import traceback
from pathlib import Path

import pandas as pd

from dashboard.models import ROOT
from dashboard.prices import FIELDS, PriceStore


class Data:
    """What ``predict`` receives.

    open, high, low, close, volume   tables of finished days: dates down, symbols across
    price                            the latest price of each symbol
    now                              the current New York time
    close_now                        ``close`` with ``price`` added as today's row
    intraday                         tables p15 and p1530: prices at 15:00 and 15:30 New York on
                                     the last 45 days, today included (only with INTRADAY = True)
    """

    def __init__(self, job: dict):
        frames = PriceStore(job["database"]).frames(job["symbols"], before=job["session"])
        for field in FIELDS:
            setattr(self, field, frames[field])
        self.price = pd.Series(job["prices"], dtype=float).reindex(job["symbols"])
        self.now = pd.Timestamp(job["now"]).tz_convert("America/New_York")
        self.session = pd.Timestamp(job["session"])
        self.intraday = {}
        for name, rows in (job.get("intraday") or {}).items():
            # listed cell by cell, because pandas drops a day that has no prices yet
            self.intraday[name] = pd.DataFrame(
                [[prices.get(s) for s in job["symbols"]] for prices in rows.values()],
                index=pd.to_datetime(list(rows)), columns=job["symbols"], dtype=float)

    @property
    def close_now(self) -> pd.DataFrame:
        return pd.concat([self.close, self.price.to_frame(self.session).T])


def check(values, symbols: list[str]) -> dict[str, float]:
    if isinstance(values, dict):
        values = pd.Series(values, dtype=float)
    if not isinstance(values, pd.Series):
        raise TypeError("predict must return a pandas Series or a dict of symbol: number, "
                        f"not {type(values).__name__}")
    values = values.astype(float).dropna()
    if not values.index.is_unique:
        raise ValueError("predict returned the same symbol twice")
    unknown = sorted(set(map(str, values.index)) - set(symbols))
    if unknown:
        raise ValueError(f"predict returned symbols that are not in SYMBOLS: {', '.join(unknown[:5])}")
    if values.empty:
        raise ValueError("predict returned no numbers (every value is missing)")
    if not all(math.isfinite(v) for v in values):
        raise ValueError("predict returned an infinite number")
    return {str(k): float(v) for k, v in values.items()}


def main() -> None:
    job, answer = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    path = Path(job["file"])
    sys.path[:0] = [str(ROOT / "scripts"), str(path.parent)]
    try:
        spec = importlib.util.spec_from_file_location(f"trading_model_{path.stem}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module          # so that a trained model can be pickled
        spec.loader.exec_module(module)
        result = {"values": check(module.predict(Data(job)), job["symbols"])}
    except Exception as error:
        lines = [f for f in traceback.extract_tb(error.__traceback__) if f.filename == str(path)]
        where = f" ({path.name}, line {lines[-1].lineno})" if lines else ""
        result = {"error": f"{type(error).__name__}: {error}{where}"}
    answer.write_text(json.dumps(result))


if __name__ == "__main__":
    main()

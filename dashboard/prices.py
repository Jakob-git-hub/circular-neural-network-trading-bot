"""Daily prices kept on this computer, topped up from Alpaca."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

NY = ZoneInfo("America/New_York")
FIRST_DAY = "2016-01-04"                        # as far back as Alpaca goes
FIELDS = ("open", "high", "low", "close", "volume")


class PriceStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._open()) as db, db:
            db.execute("create table if not exists bars (symbol text, date text, open real, "
                       "high real, low real, close real, volume real, primary key (symbol, date))")

    def _open(self):
        return sqlite3.connect(self.path, timeout=60)

    def last(self) -> dict[str, tuple[str, float]]:
        """The newest stored day and its close, per symbol."""
        with closing(self._open()) as db:
            return {s: (d, c) for s, d, c in
                    db.execute("select symbol, max(date), close from bars group by symbol")}

    def summary(self) -> list[dict]:
        with closing(self._open()) as db:
            return [{"symbol": s, "days": n, "first": a, "last": b} for s, n, a, b in db.execute(
                "select symbol, count(*), min(date), max(date) from bars group by symbol order by symbol")]

    def update(self, client, symbols: list[str], now: datetime | None = None,
               progress=lambda done, total: None) -> None:
        """Fetch what is missing. Today's bar is left out until the day has ended.

        Prices are adjusted for splits and dividends, so an old series cannot
        simply be extended: if the stored last close no longer matches, that
        symbol is downloaded again in full.
        """
        now = now or datetime.now(NY)
        today = now.date().isoformat()
        finished = now.time() >= time(16, 20)
        end = (now - timedelta(minutes=16)).isoformat(timespec="seconds")   # free plans lag 15 min
        known = self.last()
        by_start: dict[str, list[str]] = {}
        for symbol in symbols:
            by_start.setdefault(known.get(symbol, (FIRST_DAY,))[0], []).append(symbol)
        chunks = [(start, group[i:i + 10]) for start, group in sorted(by_start.items())
                  for i in range(0, len(group), 10)]
        again: list[str] = []
        done = 0
        while chunks:
            start, group = chunks.pop(0)
            rows = [r for r in client.daily_bars(group, start, end)
                    if r[1] < today or (r[1] == today and finished)]
            fetched = {(r[0], r[1]): r[5] for r in rows}
            changed = [s for s in group if start != FIRST_DAY and s in known and
                       abs(fetched.get((s, start), 0) / known[s][1] - 1) > 1e-6]
            with closing(self._open()) as db, db:
                if start == FIRST_DAY:
                    db.executemany("delete from bars where symbol = ?", [(s,) for s in group])
                db.executemany("insert or replace into bars values (?,?,?,?,?,?,?)",
                               [r for r in rows if r[0] not in changed])
            again += changed
            done += 1
            if not chunks and again:
                chunks = [(FIRST_DAY, again[i:i + 10]) for i in range(0, len(again), 10)]
                again = []
            progress(done, done + len(chunks))

    def frames(self, symbols: list[str], before: str) -> dict[str, pd.DataFrame]:
        """One table per field: days down, symbols across, only days before ``before``."""
        marks = ",".join("?" * len(symbols))
        with closing(self._open()) as db:
            table = pd.read_sql_query(
                f"select * from bars where date < ? and symbol in ({marks})",
                db, params=[before, *symbols], parse_dates=["date"])
        return {f: table.pivot(index="date", columns="symbol", values=f).reindex(columns=symbols)
                for f in FIELDS}

"""A test lab for trading models: write a model, the data and the test are ready.

    from trading_lab import Lab
    lab = Lab()                         # downloads the data once if it is missing
    lab.check(model)                    # quick try; does not touch the test years
    lab.test(model, name="My model")    # the standard test, logged pass or fail

``model`` is one of
  * a function taking the number of inputs and returning a PyTorch module, which
    maps (batch, 20 days, inputs) to one score per row;
  * a scikit-learn regressor;
  * a class with ``fit(train, stop, seed)`` and ``predict(part)``. A part has
    ``last()``, ``windows(rows)``, ``y``, ``names`` and ``daily_corr(scores)``;
  * an object with ``predict(data)`` returning a Series of ticker to score, and
    optionally ``fit(data)``. ``data`` ends at 15:30 on the day of the decision.
A model may say what kind of prediction it makes with a class attribute ``output``:
"scores" (the default: higher ones are bought, lower ones sold), "up_down",
"probability", "expected_return" or "weights", and change the rules with
``settings``. The built-in trader, dashboard/positions.py, turns every kind into
positions, here and in paper trading. For rolling-window TensorFlow datasets
see trading_lab/tf_data.py.

The standard test, the same for every model:

  trade     long/short on the 30 most traded ETFs, decided at 15:30 New York time,
            filled at that day's close, held to the next close
  learning  about 135 ETFs and 400 large US stocks, 2016 on. The stock list was
            written down from memory and leans towards survivors, so only the ETFs
            are ever scored
  years     tested on 2019-20, 21-22, 23-24 and 25-26. Each time the model learns
            from the years before, except that the last of them only decides when
            to stop training. Three seeds are averaged (rules need no seeds)
  costs     each ETF's own measured half spread at 15:59. Not included: fees for
            borrowing shares to sell short, and price impact

Pass rule, fixed before any model was run: after costs, the 95% interval of the
Sharpe ratio minus that of the plain daily reversal, on the same days, must lie
above zero. Passing means "worth paper trading", not "proven": these years were
used by several earlier experiments, and trying many models produces lucky
winners. With eight years of data only a large improvement can pass.

For the four standard contenders (trading_lab/models.py), settings were chosen in
advance and not tuned on these years. The circular network is dropped unless its
Sharpe ratio is above those of the trees and the GRU.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from dashboard.positions import positions, read, settings_for

from . import data as store
from .models import SEQ, STANDARD, adapt, is_rule
from .tf_data import latest_windows, part_dataset, rolling_dataset, rolling_windows

FOLDS = (2019, 2021, 2023, 2025)
SEEDS = (0, 1, 2)
RESULTS = store.ROOT / "model_tests" / "results.jsonl"


def trader_rules(model) -> tuple[str, dict]:
    """The kind of prediction a model makes and the full settings for trading it."""
    output, settings = getattr(model, "output", "scores"), getattr(model, "settings", None)
    if not is_rule(model):                    # a network's layers may use these names
        output = output if isinstance(output, str) else "scores"
        settings = settings if isinstance(settings, dict) else None
    return output, settings_for(output, settings)


class Part:
    """Samples of (day, ticker) with their inputs and, for learning, their target."""

    def __init__(self, x, y, pairs, names):
        self.x, self.pairs, self.names = x, pairs, names
        self.y = y[pairs[:, 0], pairs[:, 1]]

    def __len__(self):
        return len(self.pairs)

    def last(self, rows=slice(None)) -> np.ndarray:
        """Inputs of the decision day, (samples, inputs)."""
        p = self.pairs[rows]
        return self.x[p[:, 0], p[:, 1]]

    def windows(self, rows=slice(None)) -> np.ndarray:
        """Inputs of the last 20 days, oldest first, (samples, 20, inputs)."""
        p = self.pairs[rows]
        return self.x[p[:, 0][:, None] - np.arange(SEQ - 1, -1, -1), p[:, 1][:, None]]

    def dataset(self, batch=512, shuffle=True):
        """The windows and targets as a tf.data.Dataset; see trading_lab/tf_data.py."""
        return part_dataset(self, batch, shuffle)

    def daily_corr(self, scores) -> float:
        """Mean over days of the correlation between scores and outcomes."""
        day = self.pairs[:, 0]
        t = pd.DataFrame({"p": np.asarray(scores, float), "y": self.y.astype(float)})
        t -= t.groupby(day).transform("mean")
        s = pd.DataFrame({"py": t.p * t.y, "pp": t.p ** 2, "yy": t.y ** 2}).groupby(day).sum()
        return float((s.py / np.sqrt(s.pp * s.yy)).mean())


def split(y, valid, dates, n_etf, fold):
    """(day, ticker) pairs to learn from, to stop on and to test on.

    A target is the return to the next close, so the last day of the learning
    and stopping years is left out of them.
    """
    years = dates.year.to_numpy()
    ready = valid.copy()
    ready[:SEQ - 1] = False
    last = lambda year: np.flatnonzero(years == year).max()

    def pick(first, final, known, columns):
        ok = ready & ((years >= first) & (years <= final))[:, None]
        if known:
            ok &= np.isfinite(y)
            ok[last(final):] = False
        ok[:, columns:] = False
        return np.argwhere(ok)

    return (pick(2016, fold - 2, True, y.shape[1]), pick(fold - 1, fold - 1, True, n_etf),
            pick(fold, fold + 1, False, n_etf))


def stats(net: pd.Series, traded: pd.Series | None = None) -> dict:
    wealth = (1 + net).cumprod()
    fall = wealth / np.maximum(wealth.cummax(), 1.0) - 1
    return {"sharpe": round(float(net.mean() / net.std() * np.sqrt(252)), 3),
            "annual": round(float(wealth.iloc[-1] ** (252 / len(net)) - 1), 4),
            "drawdown": round(float(fall.min()), 4),
            "turnover": 0.0 if traded is None else round(float(traded.mean() * 252), 1)}


def _train(model, folder, fold, seed, periods=None, label=""):
    """Fit one fold and seed; returns the test pairs and their scores."""
    lab = Lab(folder)
    fit, stop, test = (Part(lab.x, lab.y, p, lab.names) for p in lab.split(fold))
    say = lambda text: print(f"{label} fold {fold} seed {seed} {text}", flush=True)
    trainer = adapt(model)
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    try:
        trainer.fit(fit, stop, seed, say=say)
    except TypeError as error:
        if "say" not in str(error):
            raise
        trainer.fit(fit, stop, seed)
    if periods == "check":
        return stop.daily_corr(trainer.predict(stop))
    return test.pairs, np.asarray(trainer.predict(test), float)


class Lab:
    def __init__(self, folder=store.DEFAULT, results=RESULTS):
        self.folder, self.results = Path(folder), Path(results)
        if not (self.folder / "rest.npz").exists():
            print("Preparing the data. This is needed once and takes about half an hour; "
                  "if it stops, run it again and it continues.", flush=True)
            store.download(self.folder)
            store.prepare(self.folder)
        rest = np.load(self.folder / "rest.npz")
        self.x = np.load(self.folder / "x.npy", mmap_mode="r")
        self.y, self.valid, self.n_etf = rest["y"], rest["valid"], int(rest["n_etf"])
        self.names, self.tickers = list(rest["names"]), list(rest["tickers"])
        self.dates = pd.DatetimeIndex(rest["dates"])
        self._data = None

    @property
    def data(self) -> dict[str, pd.DataFrame]:
        """open, high, low, close, day_volume, p15, p1530: dates by tickers."""
        if self._data is None:
            self._data = store.load(self.folder)
        return self._data

    def split(self, fold):
        return split(self.y, self.valid, self.dates, self.n_etf, fold)

    def parts(self, fold=FOLDS[0]) -> tuple[Part, Part]:
        """The samples to learn from and to stop on, before the test years of ``fold``."""
        return tuple(Part(self.x, self.y, p, self.names) for p in self.split(fold)[:2])

    def _spreads(self) -> pd.DataFrame:
        if not store.SPREADS.exists():
            print("Measuring trading costs once (about 10 minutes).", flush=True)
            store.measure_spreads(self.folder, store.SPREADS)
        return pd.read_csv(store.SPREADS)

    # -------------------------------------------------------------- running

    def check(self, model, fold=FOLDS[0]) -> float:
        """Learn up to 2017 and score 2018: the average daily correlation between
        scores and outcomes (good models here reach only a few hundredths). A model
        with ``predict(data)`` is fitted once, at the start of 2018. Outcomes are
        relative to the other ETFs, so calling everything "up" scores nothing."""
        output, _ = trader_rules(model)
        if is_rule(model):
            total = self._run_rule(model, fold - 1, fold - 1)
            pairs = self.split(fold)[1]
            pairs = pairs[np.isfinite(total[pairs[:, 0], pairs[:, 1]])]
            if not len(pairs):
                raise ValueError("the model made no predictions")
            called = total[pairs[:, 0], pairs[:, 1]]
            score = Part(self.x, self.y, pairs, self.names).daily_corr(called)
            if output in ("up_down", "probability"):
                self._show_hits(pairs, called - (0.5 if output == "probability" else 0))
        else:
            score = _train(model, self.folder, fold, 0, "check", "check")
        print(f"daily correlation in {fold - 1}: {score:+.4f}")
        return score

    def _show_hits(self, pairs, called) -> None:
        close = self.data["close"][self.tickers[:self.n_etf]].to_numpy()
        after = close[pairs[:, 0] + 1, pairs[:, 1]] / close[pairs[:, 0], pairs[:, 1]] - 1
        use = np.isfinite(after) & (after != 0) & (called != 0)
        if use.any():
            right, rose = (called[use] > 0) == (after[use] > 0), after[use] > 0
            print(f"right up/down calls: {right.mean():.1%} "
                  f"(always saying up: {rose.mean():.1%}), {use.sum():,} calls")

    def test(self, model, name, kind=None, notes=None, progress=None, workers=1, save=True,
             show=True) -> dict:
        """The standard test. ``workers`` trains that many folds at the same time."""
        output, settings = trader_rules(model)
        self._spreads()                                 # before hours of training, not after
        if is_rule(model):
            total = self._run_rule(model, progress=progress)
        else:
            from joblib import Parallel, delayed

            jobs = [(f, s) for f in FOLDS for s in SEEDS]
            total = np.zeros((len(self.dates), self.n_etf))
            runs = Parallel(n_jobs=workers, return_as="generator_unordered")(
                delayed(_train)(model, self.folder, f, s, None, name) for f, s in jobs)
            tested = np.zeros(total.shape, bool)
            for done, (pairs, scores) in enumerate(runs, 1):
                scores = read(pd.Series(scores), output).to_numpy()
                total[pairs[:, 0], pairs[:, 1]] += scores / len(SEEDS)
                tested[pairs[:, 0], pairs[:, 1]] = True
                if progress:
                    progress(done, len(jobs))
            total[~tested] = np.nan
            if output == "up_down":                       # what most of the seeds say
                total = np.where(total == 0, np.nan, np.sign(total))
        line = self.score(total, name, kind, notes, output, settings)
        if show:
            self.show(line)
        if save:
            self.results.parent.mkdir(parents=True, exist_ok=True)
            with self.results.open("a") as f:
                f.write(json.dumps(line, allow_nan=False) + "\n")
        return line

    def _view(self, day: int) -> SimpleNamespace:
        """What is known at 15:30 on that day."""
        d, etfs = self.data, self.tickers[:self.n_etf]
        done = {k: d[k][etfs].iloc[:day] for k in ("open", "high", "low", "close")}
        late = {k: d[k][etfs].iloc[:day + 1] for k in ("p15", "p1530")}
        date = self.dates[day].date()
        price = late["p1530"].iloc[-1]
        at = lambda h, m: pd.Timestamp.combine(date, dt.time(h, m)).tz_localize(store.NY)
        return SimpleNamespace(**done, volume=d["day_volume"][etfs].iloc[:day],
                               price=price.dropna(), intraday=late, now=at(15, 30),
                               session=self.dates[day],     # close with today's price added
                               close_now=pd.concat([done["close"], price.to_frame(self.dates[day]).T]))

    def _run_rule(self, model, first=FOLDS[0], final=FOLDS[-1] + 1, progress=None) -> np.ndarray:
        etfs, (output, _) = self.tickers[:self.n_etf], trader_rules(model)
        total = np.full((len(self.dates), self.n_etf), np.nan)
        days = np.flatnonzero((self.dates.year >= first) & (self.dates.year <= final)
                              & self.valid[:, :self.n_etf].any(axis=1))
        fitted = None
        for done, day in enumerate(days, 1):
            view = self._view(day)
            fold = max((f for f in FOLDS if f <= self.dates[day].year), default=0)
            if fold != fitted and hasattr(model, "fit"):
                model.fit(view)
            fitted = fold
            total[day] = read(model.predict(view), output, etfs).to_numpy()
            if progress:
                progress(done, len(days))
        return total

    # -------------------------------------------------------------- scoring

    def score(self, predictions: np.ndarray, name, kind=None, notes=None, output="scores",
              settings=None) -> dict:
        """Let the built-in trader act on predictions (days, ETFs), compare after costs."""
        from alpaca_reversal import spread_cost
        from fast_executable import reversal_book
        from research_portfolio import sharpe_difference

        etfs = self.tickers[:self.n_etf]
        close = self.data["close"][etfs]
        move = self.data["p1530"][etfs] / close.shift(1) - 1
        mask = store.universe(self.data)[etfs] & self.valid[:, :self.n_etf] & move.notna()
        days = close.index[(mask.sum(axis=1) >= 20) & (close.index.year >= FOLDS[0])]
        spreads = self._spreads()
        daily = close.pct_change(fill_method=None).loc[days].fillna(0.0)
        # a day without a trade (early close) is part of the next day's return
        daily = (close.loc[days] / close.loc[days].shift(1) - 1).fillna(daily)

        def outcome(w):
            held = w.shift(1).fillna(0.0)
            gross, traded = (held * daily).sum(axis=1), held.diff().abs().sum(axis=1)
            return tuple(s.iloc[1:] for s in (gross - spread_cost(w, spreads), gross, traded))

        net, gross, traded = outcome(self._weights(predictions, days, mask, output, settings))
        if not net.std() > 0:
            raise ValueError("the model never traded: its predictions are all missing, all equal "
                             "or too small to trade on")
        base, _, base_traded = outcome(reversal_book(move.loc[days], mask.loc[days]))
        spy = daily["SPY"].iloc[1:]
        low, high = map(float, sharpe_difference(net.to_numpy(), base.to_numpy()))
        now = dt.datetime.now()
        about = (f"Sharpe before costs {gross.mean() / gross.std() * np.sqrt(252):.2f}. "
                 f"Correlation with the reversal's daily results {net.corr(base):.2f}. "
                 "Buy and hold is SPY.")
        wealth = (1 + net).cumprod().iloc[::7]
        return {
            "id": f"{re.sub('[^a-z0-9]+', '-', name.lower()).strip('-')}-{now:%Y%m%d-%H%M%S}",
            "name": name, "kind": kind, "output": output,
            "settings": settings_for(output, settings), "tested_on": f"{now:%Y-%m-%d}", "passed": low > 0,
            "reason": "Passes if the 95% interval of its Sharpe ratio minus the daily "
                      "reversal's, after costs, is above zero",
            "period": [f"{net.index[0]:%Y-%m-%d}", f"{net.index[-1]:%Y-%m-%d}"],
            "costs": "Each ETF's measured half spread; no borrowing fees or price impact",
            "stats": stats(net, traded),
            "benchmarks": {"Buy and hold": stats(spy), "Daily reversal": stats(base, base_traded)},
            "versus_reversal": [round(low, 3), round(high, 3)],
            "growth": [[f"{d:%Y-%m-%d}", round(float(v), 4)] for d, v in wealth.items()],
            "model_file": None, "notes": f"{notes} {about}" if notes else about,
        }

    def _weights(self, predictions, days, mask, output, settings) -> pd.DataFrame:
        """The built-in trader's positions among each day's tradable ETFs."""
        etfs = np.array(self.tickers[:self.n_etf])
        table = np.zeros((len(days), len(etfs)))
        for i, day in enumerate(self.dates.get_indexer(days)):
            held = np.flatnonzero(mask.iloc[day].to_numpy())
            today = pd.Series(predictions[day, held], etfs[held])
            table[i, held] = positions(today, output, etfs[held], settings).to_numpy()
        return pd.DataFrame(table, days, etfs)

    @staticmethod
    def show(line: dict) -> None:
        rows = {line["name"]: line["stats"], **line["benchmarks"]}
        table = pd.DataFrame(rows).T
        for c in ("annual", "drawdown"):
            table[c] = (table[c] * 100).map("{:+.1f}%".format)
        print(f"\n{line['name']}: {'PASSED' if line['passed'] else 'did not pass'}  "
              f"({line['period'][0]} to {line['period'][1]}, after costs)")
        print(table.to_string())
        low, high = line["versus_reversal"]
        print(f"Sharpe minus the daily reversal's, 95%: {low:+.2f} to {high:+.2f}")
        print(line["notes"])

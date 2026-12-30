"""One-shot out-of-sample check of recipes chosen on 2013-2019.

The recipes below were fixed, and committed, before any of the results this
script produces had been computed. Do not edit them to improve those results.

    python scripts/final_check.py run  data results/final   # fit (slow)
    python scripts/final_check.py report results/final
"""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

from report_research import ensemble, returns, sharpe

HOLD = 20
# name: (task, model, loss, features, learn from extra assets too)
RECIPES = {
    "trend: MLP, sharpe loss": ("ts", "mlp", "sharpe", "research", True),
    "trend: circular": ("ts", "circular", "mse", "research", False),
    "rank: trees": ("cs", "trees", "mse", "research", True),
    "rank: circular": ("cs", "circular", "mse", "research", False),
    "rank: circular, previous features": ("cs", "circular", "mse", "previous", False),
}
# combination fixed in advance: equal risk in the two best development recipes
COMBO = ("trend: MLP, sharpe loss", "rank: trees")
CHECKS = {"original ETFs, 2020-2026": ("core", (2020, 2026)),
          "held-back ETFs, 2013-2026": ("holdout", (2013, 2026))}


def path(folder, recipe, universe):
    safe = "".join(c if c.isalnum() else "_" for c in recipe)
    return Path(folder) / f"{safe}__{universe}.npz"


def run(data, folder, workers=4):
    def one(job):
        (name, (task, model, loss, features, extra)), (universe, years) = job
        train = [universe] + (["core", "extra"] if extra else [])
        cmd = [sys.executable, str(HERE / "research_strategy.py"), data,
               "--task", task, "--model", model, "--loss", loss,
               "--features", features, "--train-universe", *dict.fromkeys(train),
               "--eval-universe", universe, "--years", *map(str, years),
               "--seeds", "0", "1", "2", "--out", str(path(folder, name, universe))]
        subprocess.run(cmd, check=True)

    jobs = [(r, c) for r in RECIPES.items() for c in CHECKS.values()]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, jobs))


def describe(r, bench, r15):
    beta = np.cov(r, bench)[0, 1] / np.var(bench)
    half = len(r) // 2
    return (f"{sharpe(r):+7.2f} {sharpe(r15):+7.2f} {np.corrcoef(r, bench)[0, 1]:+6.2f} "
            f"{sharpe(r - beta * bench):+7.2f} {sharpe(r[:half]):+6.2f} {sharpe(r[half:]):+6.2f}")


def report(folder):
    for title, (universe, _) in CHECKS.items():
        data = {n: np.load(path(folder, n, universe)) for n in RECIPES}
        first = next(iter(data.values()))
        bench = returns(np.full(first["next_day"].shape, 10.0), first, "ts", 1, 5)
        series = {}
        for name, d in data.items():
            task = str(d["task"])
            series[name] = [returns(ensemble(d), d, task, HOLD, c) for c in (5, 15)]
        series["combined"] = [
            sum(series[n][i] / series[n][i].std() for n in COMBO) for i in (0, 1)]
        print(f"\n== {title}")
        print(f"{'':36}{'5bp':>7} {'15bp':>7} {'corr':>6} {'alpha':>7} {'1st':>6} {'2nd':>6}")
        print(f"{'hold everything, equal risk':36}{sharpe(bench):+7.2f}")
        for name, (r, r15) in series.items():
            print(f"{name:36}{describe(r, bench, r15)}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    else:
        report(sys.argv[2])

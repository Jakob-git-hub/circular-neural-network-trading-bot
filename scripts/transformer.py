"""A time-series transformer for the 15:30 trade, against the plain reversal.

Each sample is the last 20 days of one ETF, with features known at 15:30 on the
last day. The target is its return from that day's close to the next, relative
to the other ETFs. All 135 ETFs train the model; the same 30 liquid ETFs as
fast_executable.py are traded.

Fixed before any training:
  test years 2019-20, 21-22, 23-24, 25-26; the year before each is used only to
  stop training; three seeds averaged; after each ETF's measured half spread it
  must beat the reversal rule on the same days (95% block-bootstrap interval of
  the Sharpe difference above zero) to count as an improvement.

    python scripts/transformer.py fetch  --data <folder>
    python scripts/transformer.py train  --data <folder> --fold 2019 --seed 0
    python scripts/transformer.py report --data <folder> --panel <folder> --spreads <csv>
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent)]

from alpaca_spreads import BASE, get_json
from fetch_etf_panel import EXTRA, FRESH, HOLDOUT, TICKERS

ALL = sorted(set(TICKERS) | set(EXTRA) | set(HOLDOUT) | set(FRESH))
FOLDS = (2019, 2021, 2023, 2025)
SEQ = 20
MIN_VOL = 0.0015     # daily; below this a fund is cash-like and is not learned from
START, END = "2016-01-04", "2026-12-29"


# ---------------------------------------------------------------- data

def pages(tickers, timeframe, start, end, fetch=get_json):
    query = {"symbols": ",".join(tickers), "timeframe": timeframe, "start": start,
             "end": end, "adjustment": "all", "feed": "sip", "limit": 10000}
    rows, token = [], None
    while True:
        extra = {"page_token": token} if token else {}
        page = fetch(f"{BASE}/v2/stocks/bars?{urllib.parse.urlencode(query | extra)}")
        for ticker, found in (page.get("bars") or {}).items():
            rows.extend((ticker, b["t"], b["o"], b["h"], b["l"], b["c"], b["v"]) for b in found)
        token = page.get("next_page_token")
        if not token:
            return pd.DataFrame(rows, columns=["ticker", "time", "o", "h", "l", "c", "v"])


def summarise_day(half: pd.DataFrame) -> pd.DataFrame:
    """One row per ticker and day, using only bars that end by 15:30."""
    local = pd.to_datetime(half["time"], utc=True).dt.tz_convert("America/New_York")
    half = half.assign(date=local.dt.tz_localize(None).dt.normalize(),
                       hhmm=local.dt.strftime("%H:%M"))
    now = half[half["hhmm"] == "15:30"].set_index(["ticker", "date"])["o"]
    seen = half[(half["hhmm"] >= "09:30") & (half["hhmm"] <= "15:00")].sort_values("hhmm")
    g = seen.groupby(["ticker", "date"])
    out = g.agg(open=("o", "first"), high=("h", "max"), low=("l", "min"), volume=("v", "sum"))
    out["p10"] = seen[seen["hhmm"] == "09:30"].set_index(["ticker", "date"])["c"]
    out["p15"] = seen[seen["hhmm"] == "15:00"].set_index(["ticker", "date"])["o"]
    out["p1530"] = now
    return out


def fetch(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)

    def one(i: int) -> None:
        group = ALL[i:i + 5]
        path = folder / f"part{i // 5:02d}.csv"
        if path.exists():
            return
        daily = pages(group, "1Day", START, END)
        daily["date"] = pd.to_datetime(daily["time"], utc=True).dt.tz_localize(None).dt.normalize()
        day = daily.set_index(["ticker", "date"])[["c", "v"]]
        day.columns = ["close", "day_volume"]
        out = summarise_day(pages(group, "30Min", START, END)).join(day, how="outer")
        out.to_csv(path.with_suffix(".tmp"))
        path.with_suffix(".tmp").rename(path)            # no half-written parts
        print(f"{path.name}: {', '.join(group)}", flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, range(0, len(ALL), 5)))


def load(folder: Path) -> dict:
    panel = pd.concat(pd.read_csv(p, parse_dates=["date"]) for p in sorted(folder.glob("part*.csv")))
    return {c: panel.pivot(index="date", columns="ticker", values=c)
            for c in panel.columns if c not in ("ticker", "date")}


# ---------------------------------------------------------------- features

def make_features(d: dict) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    """(days, tickers, features), names, target and a validity mask.

    Row t uses closes up to t-1 and today's prices up to 15:30.
    """
    close = d["close"]
    prior = close.shift(1)
    ret = close.pct_change(fill_method=None)
    vol = ret.ewm(span=60, min_periods=20).std().shift(1)
    scale = lambda x, days=1.0: (x / (vol * np.sqrt(days) + 1e-9)).clip(-8, 8)
    across = lambda x: x.sub(x.mean(axis=1), axis=0)
    now = d["p1530"]
    move = now / prior - 1
    early_volume = d["volume"] / (d["volume"].shift(1).rolling(20, min_periods=5).mean() + 1)
    market = move["SPY"] / (vol["SPY"] + 1e-9)
    f = {
        "move": scale(move), "move_vs_group": across(scale(move)),
        "overnight": scale(d["open"] / prior - 1),
        "first_half_hour": scale(d["p10"] / d["open"] - 1, 1 / 13),
        "session": scale(now / d["open"] - 1),
        "last_half_hour": scale(now / d["p15"] - 1, 1 / 13),
        "range": scale((d["high"] - d["low"]) / prior),
        "place_in_range": (now - d["low"]) / (d["high"] - d["low"] + 1e-9) - 0.5,
        "early_volume": np.log(early_volume.clip(0.1, 10)),
        "into_close": scale(prior / now.shift(1) - 1, 1 / 13),
        "rank_move": move.rank(axis=1, pct=True) - 0.5,
        "vol_level": np.log(vol / vol.rolling(252, min_periods=60).median()),
        "market_move": pd.DataFrame(np.tile(market.to_numpy()[:, None], close.shape[1]),
                                    close.index, close.columns).clip(-8, 8),
    }
    for days in (1, 5, 21, 63, 252):
        past = close.shift(1) / close.shift(1 + days) - 1
        f[f"mom{days}"] = scale(past, days)
        f[f"mom{days}_vs_group"] = across(f[f"mom{days}"])
    names = list(f)
    x = np.stack([f[n].reindex(columns=close.columns).to_numpy(np.float32) for n in names], axis=2)
    ahead = close.shift(-1) / close - 1
    # dividing a cash fund's steady interest by its tiny volatility looks like
    # skill, so such funds have no target
    y = across((ahead / (vol + 1e-9)).where(vol >= MIN_VOL)).clip(-4, 4).to_numpy(np.float32)
    valid = (now.notna() & prior.notna() & vol.notna() & d["open"].notna()).to_numpy()
    return np.nan_to_num(x, posinf=0.0, neginf=0.0), names, y, valid


# ---------------------------------------------------------------- model

def build_model(n_features: int, width: int = 32):
    import torch
    from torch import nn

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(n_features, width)
            self.pos = nn.Parameter(torch.randn(SEQ, width) * 0.02)
            layer = nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0.2,
                                               batch_first=True, activation="gelu",
                                               norm_first=True)
            self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

        def forward(self, x):
            return self.out(self.enc(self.inp(x) + self.pos)[:, -1]).squeeze(-1)

    return Model()


def samples(valid, target, dates, first_year, last_year, need_target=True):
    """(day, ticker) pairs inside the years, with a full window behind them."""
    years = dates.year.to_numpy()
    ok = valid & (np.isfinite(target) if need_target else True)
    ok[:SEQ - 1] = False
    ok &= ((years >= first_year) & (years <= last_year))[:, None]
    return np.argwhere(ok)


def windows(x, pairs):
    days = pairs[:, 0][:, None] - np.arange(SEQ - 1, -1, -1)
    return x[days, pairs[:, 1][:, None]]


def train(folder: Path, fold: int, seed: int, epochs: int = 60, patience: int = 8) -> None:
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = load(folder)
    x, names, y, valid = make_features(data)
    dates = data["close"].index
    fit = samples(valid, y, dates, 2016, fold - 2)
    fit = fit[~((dates[fit[:, 0]].year == fold - 2) & (dates[fit[:, 0]].month == 12)
                & (dates[fit[:, 0]].day > 27))]           # target must not reach the next year
    stop = samples(valid, y, dates, fold - 1, fold - 1)[:]
    stop = stop[stop[:, 0] < stop[:, 0].max()]
    test = samples(valid, y, dates, fold, fold + 1, need_target=False)

    model = build_model(len(names))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    loss_fn = torch.nn.HuberLoss()

    def predict(pairs):
        model.eval()
        with torch.no_grad():
            return np.concatenate([model(torch.from_numpy(windows(x, pairs[i:i + 2048]))).numpy()
                                   for i in range(0, len(pairs), 2048)])

    best, best_score, waited = None, -np.inf, 0
    for epoch in range(epochs):
        started = time.time()
        model.train()
        order = rng.permutation(len(fit))
        total = 0.0
        for i in range(0, len(order), 512):
            pairs = fit[order[i:i + 512]]
            pred = model(torch.from_numpy(windows(x, pairs)))
            loss = loss_fn(pred, torch.from_numpy(y[pairs[:, 0], pairs[:, 1]]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(pairs)
        # stop on the mean daily correlation in the held-back year
        table = pd.DataFrame({"d": stop[:, 0], "p": predict(stop), "y": y[stop[:, 0], stop[:, 1]]})
        score = table.groupby("d")[["p", "y"]].apply(lambda g: g["p"].corr(g["y"])).mean()
        print(f"fold {fold} seed {seed} epoch {epoch:2d} loss {total / len(fit):.4f} "
              f"stop-year corr {score:+.4f} {time.time() - started:.0f}s", flush=True)
        if score > best_score:
            best, best_score, waited = {k: v.clone() for k, v in model.state_dict().items()}, score, 0
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best)
    np.savez(folder / f"pred_{fold}_{seed}.npz", pairs=test, score=predict(test))
    print(f"saved fold {fold} seed {seed}", flush=True)


# ---------------------------------------------------------------- report

def report(folder: Path, panel_folder: Path, spread_file: Path) -> None:
    from alpaca_reversal import spread_cost
    from fast_executable import liquid_mask, reversal_book
    from fast_strategies import summarise
    from research_portfolio import sharpe_difference

    data = load(folder)
    close = data["close"]
    panel = pd.concat(pd.read_csv(panel_folder / f"{n}.csv", parse_dates=["date"])
                      for n in ("core", "extra"))
    y_close, volume = (panel.pivot(index="date", columns="ticker", values=f)
                       for f in ("close", "volume"))
    mask = liquid_mask(y_close, volume).reindex(index=close.index, columns=close.columns,
                                                fill_value=False).astype(bool)
    total = np.zeros(close.shape)
    count = np.zeros(close.shape)
    for path in sorted(folder.glob("pred_*.npz")):
        saved = np.load(path)
        rows, cols = saved["pairs"].T
        total[rows, cols] += saved["score"]
        count[rows, cols] += 1
    score = pd.DataFrame(np.where(count > 0, total / np.maximum(count, 1), np.nan),
                         close.index, close.columns)
    move = data["p1530"] / close.shift(1) - 1
    mask &= move.notna()
    have = score.where(mask).notna().sum(axis=1) >= 20
    days = close.index[have & (close.index.year >= FOLDS[0])]

    # reversal_book buys what is low, so pass minus the forecast
    books = {"reversal rule": reversal_book(move.loc[days], mask.loc[days]),
             "transformer": reversal_book(-score.loc[days], mask.loc[days]),
             }
    books["both, half each"] = (books["reversal rule"] + books["transformer"]) / 2
    spreads = pd.read_csv(spread_file)
    daily = close.pct_change(fill_method=None).loc[days]
    results, table = {}, {}
    for name, w in books.items():
        held = w.shift(1).fillna(0.0)
        gross = (held * daily.fillna(0.0)).sum(axis=1).iloc[1:]
        traded = held.diff().abs().sum(axis=1).iloc[1:]
        net = gross - spread_cost(w, spreads).iloc[1:]
        results[name] = net
        row = summarise(gross, traded)
        row["sharpe measured spread"] = net.mean() / net.std() * np.sqrt(252)
        row["traded/day"] = traded.mean()
        table[name] = row
    print(f"{days[0]:%Y-%m-%d} to {days[-1]:%Y-%m-%d}, {len(days)} days, {len(list(folder.glob('pred_*.npz')))} models")
    print(pd.DataFrame(table).T[["sharpe 0bp", "sharpe 1bp", "sharpe measured spread",
                                 "break-even bp", "traded/day"]].to_string(
        float_format=lambda v: f"{v:+.2f}"))
    base = results["reversal rule"].to_numpy()
    for name in ("transformer", "both, half each"):
        low, high = sharpe_difference(results[name].to_numpy(), base)
        print(f"{name} minus reversal, after spreads, 95%: {low:+.2f} to {high:+.2f}")
    print("\nby two-year block, after measured spreads")
    blocks = pd.DataFrame(results)
    print(blocks.groupby((blocks.index.year - 2019) // 2 * 2 + 2019).apply(
        lambda g: g.mean() / g.std() * np.sqrt(252)).to_string(float_format=lambda v: f"{v:+.2f}"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["fetch", "train", "report"])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--fold", type=int, choices=FOLDS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--panel", type=Path)
    ap.add_argument("--spreads", type=Path)
    a = ap.parse_args()
    if a.command == "fetch":
        fetch(a.data)
    elif a.command == "train":
        train(a.data, a.fold, a.seed)
    else:
        report(a.data, a.panel, a.spreads)


if __name__ == "__main__":
    main()

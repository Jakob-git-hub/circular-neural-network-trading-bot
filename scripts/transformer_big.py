"""The transformer of transformer.py with many stocks and more indicators.

Stocks are used for learning, so that there is far more data; the traded ETFs,
test years, seeds and pass rule are those of transformer.py. Each epoch draws a
new random 400,000 samples. The stock list is large US companies written down
from memory, so it leans towards survivors: do not trust results ON the stocks.

    python scripts/transformer_big.py fetch --data <folder> --etfs <folder>
    python scripts/transformer_big.py train --data <folder> --etfs <folder> --fold 2019 --seed 0
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent)]

import transformer as tf

STOCKS = sorted(set("""
AAPL MSFT AMZN GOOGL GOOG META NVDA BRK.B JPM JNJ V MA PG UNH HD XOM CVX BAC WFC C GS MS
PFE MRK ABBV LLY BMY AMGN GILD TMO ABT DHR MDT SYK BSX ISRG EW BDX ZTS REGN VRTX BIIB CI
CVS HUM ELV MCK CAH COR HCA LH DGX IQV A WAT MTD ILMN IDXX ALGN RMD HOLX BAX ZBH DXCM
KO PEP COST WMT TGT LOW MCD SBUX NKE TJX ROST DG DLTR YUM CMG MAR HLT BKNG EXPE EBAY F GM
TSLA ORLY AZO AAP KMX BBY LEN DHI PHM NVR WHR MHK RL PVH TPR CCL RCL NCLH LVS WYNN MGM
MDLZ KHC GIS K CPB HSY SJM CAG HRL TSN MKC CHD CL KMB CLX EL STZ TAP MNST KDP MO PM ADM SYY KR
INTC AMD QCOM TXN AVGO MU AMAT LRCX KLAC ADI MCHP SWKS QRVO NXPI MRVL ON MPWR TER
CSCO ORCL IBM CRM ADBE NOW INTU SNPS CDNS ADSK ANSS WDAY PANW FTNT CTSH ACN IT GLW HPQ HPE
NTAP STX WDC ANET MSI APH TEL JNPR FFIV AKAM VRSN PYPL FIS FI GPN ADP PAYX BR
NFLX DIS CMCSA CHTR T VZ TMUS WBD FOXA OMC IPG EA TTWO
BA CAT DE GE HON MMM UPS FDX LMT RTX NOC GD LHX TXT HII ITW EMR ETN PH ROK DOV AME CMI PCAR
URI FAST GWW SWK SNA XYL IEX PNR AOS MAS JCI CARR OTIS TT WM RSG CTAS VRSK EFX
UNP CSX NSC ODFL JBHT CHRW EXPD DAL UAL AAL LUV ALK
USB PNC TFC COF AXP DFS SYF BK STT NTRS SCHW BLK TROW BEN IVZ AMP RJF CME ICE NDAQ CBOE
SPGI MCO MSCI MMC AON AJG WTW CB TRV ALL PGR HIG AFL MET PRU PFG LNC AIG L CINF WRB
FITB KEY RF CFG HBAN MTB ZION CMA
SLB HAL BKR OXY COP EOG PXD DVN APA HES MRO FANG MPC PSX VLO KMI WMB OKE EQT CTRA NOV
LIN APD SHW ECL PPG NEM FCX NUE STLD VMC MLM IP PKG WRK AVY SEE BALL CF MOS FMC ALB CE EMN
NEE DUK SO D AEP EXC SRE XEL ED PEG EIX WEC ES DTE ETR FE PPL AEE CMS CNP NI LNT EVRG PNW AES NRG
PLD AMT CCI EQIX DLR PSA EXR SPG O WELL VTR PEAK AVB EQR ESS MAA UDR BXP KIM REG FRT HST SBAC IRM
""".split()))

BATCH, PER_EPOCH, WIDTH = 512, 400_000, 48


# ---------------------------------------------------------------- data

def fetch(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)

    def bars(group, timeframe):
        try:
            return tf.pages(group, timeframe, tf.START, tf.END)
        except urllib.error.HTTPError as error:       # one unknown symbol fails a group
            if error.code not in (400, 422):
                raise
            if len(group) == 1:
                return tf.pages([], timeframe, tf.START, tf.END,
                                fetch=lambda url: {})
            return pd.concat([bars([t], timeframe) for t in group])

    def one(i: int) -> None:
        group = STOCKS[i:i + 5]
        path = folder / f"part{i // 5:03d}.csv"
        if path.exists():
            return
        daily = bars(group, "1Day")
        daily["date"] = pd.to_datetime(daily["time"], utc=True).dt.tz_localize(None).dt.normalize()
        day = daily.set_index(["ticker", "date"])[["c", "v"]]
        day.columns = ["close", "day_volume"]
        out = tf.summarise_day(bars(group, "30Min")).join(day, how="outer")
        out.to_csv(path.with_suffix(".tmp"))
        path.with_suffix(".tmp").rename(path)
        print(f"{path.name}: {', '.join(group)}", flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, range(0, len(STOCKS), 5)))


# ---------------------------------------------------------------- features

def indicators(d: dict) -> dict:
    """Extra classic indicators; all use closes up to yesterday or prices to 15:30."""
    close, now = d["close"], d["p1530"]
    prior = close.shift(1)
    ret = close.pct_change(fill_method=None)
    vol = ret.ewm(span=60, min_periods=20).std().shift(1) + 1e-9
    gain = ret.clip(lower=0).rolling(14).mean()
    loss = (-ret.clip(upper=0)).rolling(14).mean()
    macd = close.ewm(span=12).mean() - close.ewm(span=26).mean()
    mean20, std20 = close.rolling(20).mean(), close.rolling(20).std()
    f = {
        "rsi14": (gain / (gain + loss + 1e-12)).shift(1) - 0.5,
        "macd": ((macd - macd.ewm(span=9).mean()) / close).shift(1) / vol,
        "bollinger": ((close - mean20) / (std20 + 1e-9)).shift(1),
        "vs_high252": (now / close.rolling(252, min_periods=60).max().shift(1) - 1) / (vol * 16),
        "vs_low252": (now / close.rolling(252, min_periods=60).min().shift(1) - 1) / (vol * 16),
        "vol_ratio": np.log(ret.rolling(10).std().shift(1) / vol),
        "max_day21": ret.rolling(21).max().shift(1) / vol,
        "skew63": ret.rolling(63).skew().shift(1),
        "volume_trend": np.log((d["day_volume"].rolling(5).mean()
                                / (d["day_volume"].rolling(63, min_periods=20).mean() + 1)
                                ).clip(0.1, 10)).shift(1),
        "illiquidity": (ret.abs() / (close * d["day_volume"] + 1)).rolling(21).mean()
                       .shift(1).rank(axis=1, pct=True) - 0.5,
        "weekday": pd.DataFrame(np.tile((close.index.dayofweek.to_numpy() - 2)[:, None] / 2,
                                        close.shape[1]), close.index, close.columns),
    }
    for span in (5, 20, 60):
        f[f"vs_mean{span}"] = (now / close.rolling(span).mean().shift(1) - 1) / (vol * np.sqrt(span))
    spy = ret["SPY"]
    beta = ret.rolling(63, min_periods=40).cov(spy).div(spy.rolling(63, min_periods=40).var(), axis=0)
    beta = beta.shift(1).clip(-3, 5)
    f["beta"] = beta - 1
    f["residual_move"] = ((now / prior - 1) - beta.mul(now["SPY"] / prior["SPY"] - 1, axis=0)) / vol
    return f


def features(d: dict):
    """transformer.make_features plus the indicators above, for one group."""
    x, names, y, valid = tf.make_features(d)
    extra = indicators(d)
    more = np.stack([extra[n].reindex(columns=d["close"].columns).to_numpy(np.float32)
                     for n in extra], axis=2)
    more = np.clip(np.nan_to_num(more, posinf=8.0, neginf=-8.0), -8, 8)
    return np.concatenate([x, more], axis=2), names + list(extra), y, valid


def join(etfs: dict, stocks: dict):
    """ETF columns first. Each group is ranked and demeaned only within itself."""
    dates = etfs["close"].index
    stocks = {k: v.reindex(dates) for k, v in stocks.items()}
    with_spy = {k: pd.concat([etfs[k][["SPY"]], v], axis=1) for k, v in stocks.items()}
    a, names, ya, va = features(etfs)
    b, _, yb, vb = features(with_spy)
    return (np.concatenate([a, b[:, 1:]], axis=1), names,
            np.concatenate([ya, yb[:, 1:]], axis=1), np.concatenate([va, vb[:, 1:]], axis=1),
            a.shape[1], dates)


# ---------------------------------------------------------------- training

def train(folder: Path, etf_folder: Path, fold: int, seed: int,
          epochs: int = 40, patience: int = 6) -> None:
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, names, y, valid, n_etf, dates = join(tf.load(etf_folder), tf.load(folder))
    fit = tf.samples(valid, y, dates, 2016, fold - 2)
    fit = fit[~((dates[fit[:, 0]].year == fold - 2) & (dates[fit[:, 0]].month == 12)
                & (dates[fit[:, 0]].day > 27))]
    stop = tf.samples(valid, y, dates, fold - 1, fold - 1)
    stop = stop[(stop[:, 0] < stop[:, 0].max()) & (stop[:, 1] < n_etf)]   # traded names
    test = tf.samples(valid, y, dates, fold, fold + 1, need_target=False)
    test = test[test[:, 1] < n_etf]

    model = tf.build_model(len(names), WIDTH)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    loss_fn = torch.nn.HuberLoss()

    def predict(pairs):
        model.eval()
        with torch.no_grad():
            return np.concatenate([model(torch.from_numpy(tf.windows(x, pairs[i:i + 2048]))).numpy()
                                   for i in range(0, len(pairs), 2048)])

    best, best_score, waited = None, -np.inf, 0
    for epoch in range(epochs):
        started = time.time()
        model.train()
        order = rng.permutation(len(fit))[:PER_EPOCH]
        total = 0.0
        for i in range(0, len(order), BATCH):
            pairs = fit[order[i:i + BATCH]]
            pred = model(torch.from_numpy(tf.windows(x, pairs)))
            loss = loss_fn(pred, torch.from_numpy(y[pairs[:, 0], pairs[:, 1]]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(pairs)
        table = pd.DataFrame({"d": stop[:, 0], "p": predict(stop), "y": y[stop[:, 0], stop[:, 1]]})
        score = table.groupby("d")[["p", "y"]].apply(lambda g: g["p"].corr(g["y"])).mean()
        print(f"fold {fold} seed {seed} epoch {epoch:2d} samples {len(order)} loss "
              f"{total / len(order):.4f} stop-year corr {score:+.4f} "
              f"{time.time() - started:.0f}s", flush=True)
        if score > best_score:
            best, best_score, waited = {k: v.clone() for k, v in model.state_dict().items()}, score, 0
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best)
    out = folder / "out"
    out.mkdir(exist_ok=True)
    np.savez(out / f"pred_{fold}_{seed}.npz", pairs=test, score=predict(test))
    print(f"saved fold {fold} seed {seed}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["fetch", "train"])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--etfs", type=Path, required=True)
    ap.add_argument("--fold", type=int, choices=tf.FOLDS)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.command == "fetch":
        fetch(a.data)
    else:
        train(a.data, a.etfs, a.fold, a.seed)


if __name__ == "__main__":
    main()

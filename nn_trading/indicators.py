"""Indicators from the momentum and asset-pricing literature, for daily panels.

Every function takes [days x assets] frames and row t uses data up to day t only.

Sources: volatility-scaled returns and MACD (Lim, Zohren, Roberts 2019, after
Baz et al. 2015); 52-week high (George and Hwang 2004); liquidity, volatility
and momentum variants (Gu, Kelly, Xiu 2020); same-month seasonality (Keloharju
et al. 2016); long-run reversal (De Bondt and Thaler 1985).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (1, 5, 21, 63, 126, 252)
MACD_SPANS = ((8, 24), (16, 48), (32, 96))
BETA_TO = ("SPY", "TLT", "UUP", "USO")


def ex_ante_vol(close: pd.DataFrame, span: int = 60) -> pd.DataFrame:
    """Exponentially weighted daily volatility."""
    return close.pct_change().ewm(span=span, min_periods=20).std()


def same_month_mean(close: pd.DataFrame) -> pd.DataFrame:
    """Average return of the coming calendar month in earlier years."""
    monthly = close.resample("ME").last().pct_change()
    # value at a month end = mean of NEXT month's return over past years only
    past = pd.concat(
        [monthly.shift(12 * k - 1) for k in range(1, 11)], keys=range(1, 11)
    ).groupby(level=1).mean()
    return past.reindex(close.index, method="ffill")


def asset_features(close, volume, markets: pd.DataFrame, vix: pd.Series) -> dict:
    """Per-asset indicators as a dict of [days x assets] frames.

    ``markets`` holds closes of the tickers in BETA_TO, on the same dates.
    """
    daily = close.pct_change()
    vol = ex_ante_vol(close)
    out = {}
    for h in HORIZONS:
        out[f"ret{h}"] = close.pct_change(h) / (vol * np.sqrt(h) + 1e-12)
    for short, long in MACD_SPANS:
        raw = close.ewm(span=short).mean() - close.ewm(span=long).mean()
        q = raw / (close.rolling(63).std() + 1e-12)
        out[f"macd{short}"] = q / (q.rolling(252, min_periods=126).std() + 1e-12)
    out["high52"] = close / close.rolling(252, min_periods=126).max()
    out["maxret"] = daily.rolling(21).max() / (vol + 1e-12)
    out["downside"] = daily.clip(upper=0).pow(2).rolling(63).mean().pow(0.5) / (vol + 1e-12)
    out["volratio"] = daily.rolling(21).std() / (daily.rolling(252, min_periods=126).std() + 1e-12)
    out["vol"] = vol
    out["reversal"] = close.shift(252) / close.shift(756) - 1.0
    out["season"] = same_month_mean(close)
    dollars = close * volume
    out["illiquid"] = np.log((daily.abs() / (dollars + 1.0)).rolling(21).mean() + 1e-18)
    out["volz"] = ((np.log(volume + 1) - np.log(volume + 1).rolling(63).mean())
                   / (np.log(volume + 1).rolling(63).std() + 1e-12))
    # sensitivity to other markets: this is how they can matter for ranking
    drivers = {t: markets[t].pct_change() for t in BETA_TO}
    drivers["VIX"] = vix.pct_change()
    for name, series in drivers.items():
        cov = daily.rolling(252, min_periods=126).cov(series)
        out[f"beta_{name}"] = cov.div(series.rolling(252, min_periods=126).var(), axis=0)
    return out


def residual_features(close, market: pd.Series) -> dict:
    """Momentum and risk after removing the market (Blitz, Huij, Martens 2011)."""
    daily = close.pct_change()
    m = market.pct_change()
    beta = daily.rolling(252, min_periods=126).cov(m).div(
        m.rolling(252, min_periods=126).var(), axis=0)
    resid = daily - beta.shift(1).mul(m, axis=0)
    std = resid.rolling(126, min_periods=63).std()
    past = resid.shift(21)                       # skip the last month
    return {
        "resmom": past.rolling(231, min_periods=126).sum() / (std * np.sqrt(231) + 1e-12),
        "resmom_short": resid.rolling(21).sum() / (std * np.sqrt(21) + 1e-12),
        "idiovol": std / (daily.rolling(126, min_periods=63).std() + 1e-12),
        "skew": daily.rolling(63).skew(),
    }


def overnight_features(open_, close) -> dict:
    """Returns split into overnight and in-session parts (Lou, Polk, Skouras 2019)."""
    vol = ex_ante_vol(close)
    night = (open_ / close.shift(1) - 1.0).clip(-0.3, 0.3)
    day = (close / open_ - 1.0).clip(-0.3, 0.3)
    out = {}
    for h in (21, 252):
        for name, part in (("night", night), ("day", day)):
            out[f"{name}{h}"] = part.rolling(h, min_periods=h // 2).sum() / (vol * np.sqrt(h) + 1e-12)
    return out


def range_features(high, low, close) -> dict:
    """Information in the daily high-low range (Parkinson 1980)."""
    span = (high - low).clip(lower=0)
    rel = span / close
    location = ((close - low) - (high - close)) / span.where(span > 0)
    parkinson = np.sqrt((np.log(high / low) ** 2).rolling(21).mean() / (4 * np.log(2)))
    return {
        "parkinson": parkinson / (ex_ante_vol(close) + 1e-12),
        "location5": location.clip(-1, 1).fillna(0).rolling(5).mean(),
        "location21": location.clip(-1, 1).fillna(0).rolling(21).mean(),
        "range_now": rel.rolling(5).mean() / (rel.rolling(63).mean() + 1e-12),
    }


def peer_features(close, peers: int = 5) -> dict:
    """Recent moves of the most similar assets (cf. Moskowitz and Grinblatt 1999).

    Similarity is the correlation of the past year, re-estimated every month.
    """
    daily = close.pct_change()
    vol = ex_ante_vol(close)
    moves = {h: (close.pct_change(h) / (vol * np.sqrt(h) + 1e-12)).to_numpy() for h in (5, 21, 252)}
    out = {h: np.full(close.shape, np.nan) for h in moves}
    values = daily.to_numpy()
    for start in range(252, len(close), 21):
        corr = np.corrcoef(np.nan_to_num(values[start - 251:start + 1]).T)
        corr = np.nan_to_num(corr, nan=-1.0)
        np.fill_diagonal(corr, -2.0)
        nearest = np.argsort(-corr, axis=1)[:, :peers]
        block = slice(start, start + 21)
        for h, m in moves.items():
            out[h][block] = m[block][:, nearest].mean(axis=2)
    frame = lambda a: pd.DataFrame(a, index=close.index, columns=close.columns)
    result = {f"peer{h}": frame(out[h]) for h in moves}
    result["vs_peers"] = frame(moves[21] - out[21])
    return result


def market_features(macro: pd.DataFrame) -> pd.DataFrame:
    """Market-wide state from columns ^VIX, ^VIX3M, ^TNX (10y), ^IRX (3m)."""
    vix = macro["^VIX"]
    return pd.DataFrame({
        "vix": np.log(vix),
        "vix_term": vix / macro["^VIX3M"],
        "vix_change": np.log(vix / vix.shift(21)),
        "slope": macro["^TNX"] - macro["^IRX"],
        "rate_change": macro["^TNX"] - macro["^TNX"].shift(63),
    })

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

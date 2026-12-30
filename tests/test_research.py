"""Indicators and objectives must not see the future."""

import numpy as np
import pandas as pd
import torch

from nn_trading import indicators as ind
from scripts.research_strategy import loss_fn, make_features, make_targets, weights


def _panel(days=900, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2010-01-01", periods=days)
    names = ["SPY", "TLT", "UUP", "USO", "AAA"]
    frame = lambda values: pd.DataFrame(values, index=index, columns=names)
    close = frame(100 * np.exp(rng.normal(0, 0.01, (days, 5)).cumsum(0)))
    volume = frame(rng.uniform(1e5, 1e6, (days, 5)))
    macro = pd.DataFrame(rng.uniform(1, 30, (days, 4)), index=index,
                         columns=["^VIX", "^VIX3M", "^TNX", "^IRX"])
    return close, volume, macro


def test_research_features_ignore_the_future():
    close, volume, macro = _panel()
    X = make_features(close, volume, close[list(ind.BETA_TO)], macro, "research")
    later, macro2 = close.copy(), macro.copy()
    noise = np.random.default_rng(1)
    later.iloc[700:] *= noise.uniform(0.5, 2.0, later.iloc[700:].shape)
    macro2.iloc[700:] *= 2.0
    X2 = make_features(later, volume, later[list(ind.BETA_TO)], macro2, "research")
    np.testing.assert_allclose(X[:700], X2[:700], rtol=1e-5, atol=1e-6)
    assert not np.allclose(np.nan_to_num(X[750]), np.nan_to_num(X2[750]))


def test_weights_and_objectives():
    scores = torch.randn(30, 5, requires_grad=True)
    vol = torch.full((30, 5), 0.01)
    w = weights(scores, vol, "cs")
    torch.testing.assert_close(w.sum(1), torch.zeros(30), atol=1e-5, rtol=0)
    torch.testing.assert_close(w.abs().sum(1), torch.ones(30))
    y, next_day, _ = make_targets(_panel()[0], "cs")
    y, next_day = torch.from_numpy(y[100:130]), torch.from_numpy(next_day[100:130])
    for kind, task in [("mse", "cs"), ("rank", "cs"), ("sharpe", "cs"), ("sharpe", "ts")]:
        value = loss_fn(kind, task, scores, y, next_day, vol)
        value.backward()
        assert torch.isfinite(value) and scores.grad.abs().sum() > 0
        scores.grad = None


def test_targets_look_no_further_than_their_horizon():
    from scripts.research_strategy import TARGET_DAYS

    close = _panel()[0]
    later = close.copy()
    later.iloc[500:] *= np.random.default_rng(2).uniform(0.5, 2.0, later.iloc[500:].shape)
    for target, days in TARGET_DAYS.items():
        a = make_targets(close, "cs", target)[0]
        b = make_targets(later, "cs", target)[0]
        cut = 500 - max(days)
        np.testing.assert_array_equal(a[:cut], b[:cut])
        assert not np.allclose(a[cut + 1:500], b[cut + 1:500])


def test_engineered_features_ignore_the_future():
    from scripts.research_strategy import GROUPS, extra_frames

    close = _panel()[0]
    noise = np.random.default_rng(3)
    prices = {"open": close * 1.001, "high": close * 1.01, "low": close * 0.99}
    later = close.copy()
    later.iloc[700:] *= noise.uniform(0.5, 2.0, later.iloc[700:].shape)
    prices2 = {"open": later * 1.001, "high": later * 1.01, "low": later * 0.99}
    a = extra_frames(GROUPS, close, close[list(ind.BETA_TO)], prices)
    b = extra_frames(GROUPS, later, later[list(ind.BETA_TO)], prices2)
    for name in a:
        np.testing.assert_allclose(a[name].iloc[:700], b[name].iloc[:700],
                                   rtol=1e-7, atol=1e-9, err_msg=name)
        assert a[name].iloc[600:700].notna().any().any(), name

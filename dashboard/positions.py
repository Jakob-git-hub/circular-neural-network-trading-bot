"""The built-in trader: from a model's predictions for one day to positions.

A model only predicts. It says which kind of prediction it makes and this file
decides what to hold. Paper trading and the standard test (trading_lab) both use
it, so a model is traded the way it was tested. Needs numpy and pandas only.

    up_down          True/False, "up"/"down" or 1/-1
    probability      the chance of rising, 0 to 1
    expected_return  the return it expects, as a fraction: 0.01 is 1%
    scores           any number, higher is better than lower
    weights          the share of the budget itself, negative to sell short

A symbol that is missing, or whose value is missing, has no prediction and gets
no position. Nothing here needs volatility or yesterday's positions.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

OUTPUTS = ("up_down", "probability", "expected_return", "scores", "weights")
STYLES = ("long_only", "long_short", "proportional")
FALLS = ("short", "cash")
SETTINGS = {
    "falls": "short",           # what to do with an expected fall: sell short, or stay in cash
    "buy_above": 0.0,           # buy only above this
    "short_below": 0.0,         # sell short only below this
    "max_weight": 0.25,         # largest share of the budget in one symbol
    "style": "proportional",    # scores only: all by size, or the best (and worst) ``count``
    "count": 5,
}
# What differs by kind. 0.0002 is about what buying and selling an ETF costs.
# Half the budget is the most that proportional scores can ever put in one symbol.
DEFAULTS = {
    "up_down": {},
    "probability": {"buy_above": 0.5, "short_below": 0.5},
    "expected_return": {"buy_above": 0.0002, "short_below": -0.0002},
    "scores": {"max_weight": 0.5},
    "weights": {},
}
WORDS = {"up": 1.0, "down": -1.0}


def known(output) -> str:
    if output not in OUTPUTS:
        raise ValueError(f"{output!r} is not a kind of prediction. Use one of: {', '.join(OUTPUTS)}")
    return output


def settings_for(output: str, given: dict | None = None) -> dict:
    """The rules for this kind of prediction, with the model's own on top."""
    given = given or {}
    unknown = sorted(set(given) - set(SETTINGS))
    if unknown:
        raise ValueError(f"unknown setting: {unknown[0]}. Use: {', '.join(SETTINGS)}")
    s = {**SETTINGS, **DEFAULTS[known(output)], **given}
    try:
        s["count"] = int(s["count"])
        for key in ("buy_above", "short_below", "max_weight"):
            s[key] = float(s[key])
    except (TypeError, ValueError, OverflowError):
        raise ValueError("every setting needs a number")
    for ok, message in (
            (s["style"] in STYLES, "unknown way of picking trades"),
            (s["falls"] in FALLS, 'falls must be "short" or "cash"'),
            (1 <= s["count"] <= 500, "the number of positions must be 1 to 500"),
            (0.01 <= s["max_weight"] <= 1, "the largest position must be 1% to 100%"),
            (all(abs(s[k]) < 1e9 for k in ("buy_above", "short_below")), "threshold too large"),
            (s["short_below"] <= s["buy_above"], "'short below' cannot be higher than 'buy above'"),
            (output != "probability" or 0 <= s["short_below"] <= 0.5 <= s["buy_above"] <= 1,
             "for a probability, buy above 50% or more and sell short below 50% or less"),
            (output != "expected_return" or s["short_below"] <= 0 <= s["buy_above"],
             "for an expected return, buy above 0 or more and sell short below 0 or less")):
        if not ok:
            raise ValueError(message)
    return s


def _number(symbol, value, output: str) -> float:
    """One prediction as a number; nan means no prediction."""
    if value is None or value is pd.NA or value is pd.NaT:
        return math.nan
    word, yes_no = isinstance(value, str), isinstance(value, (bool, np.bool_))
    if output == "up_down":
        if word and value.strip().lower() in WORDS:
            return WORDS[value.strip().lower()]
        if yes_no:
            return 1.0 if value else -1.0
        if not word:
            try:
                number = float(value)
            except (TypeError, ValueError):
                number = None
            if number is not None and (number in (1.0, -1.0) or math.isnan(number)):
                return number
            if number == 0:
                raise ValueError(f'{symbol} is 0, which could mean "down" or "no prediction". Return '
                                 'True or False, "up" or "down", or 1 or -1, and leave a symbol out '
                                 "if there is no prediction")
            if number is not None and 0 < number < 1:
                raise ValueError(f'{symbol} is {value}. If that is the chance of rising, set the '
                                 'output to "probability"')
        raise ValueError(f'{symbol} is {value!r}. An up_down prediction is True or False, "up" or '
                         '"down", or 1 or -1')
    if yes_no or (word and value.strip().lower() in WORDS):
        raise ValueError(f'{symbol} is {value!r}, but the output is "{output}". For predictions like '
                         'this, set the output to "up_down"')
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{symbol} is {value!r}, but {output} needs a number")
    if math.isinf(number):
        raise ValueError(f"{symbol} is an infinite number")
    if output == "probability" and not (0 <= number <= 1 or math.isnan(number)):
        raise ValueError(f"{symbol} is {number:g}, but a probability is between 0 and 1. "
                         "Write 57% as 0.57")
    if output == "expected_return" and abs(number) > 0.2:
        raise ValueError(f"{symbol} is {number:g}, which would be a return of {number:.0%}. "
                         "Write 1% as 0.01")
    return number


def read(prediction, output: str = "scores", tradable=None) -> pd.Series:
    """The prediction checked and as numbers (up is 1, down is -1), nan where there is none.

    With ``tradable`` the result has exactly those symbols, in that order.
    """
    known(output)
    if isinstance(prediction, dict):
        prediction = pd.Series(prediction, dtype=object)
    if not isinstance(prediction, pd.Series):
        raise TypeError("predict must return a pandas Series or a dict of symbol to prediction, "
                        f"not {type(prediction).__name__}")
    if not prediction.index.is_unique:
        raise ValueError("predict returned the same symbol twice")
    values = prediction.to_numpy()
    if values.dtype.kind == "f" and output in ("scores", "weights") and not np.isinf(values).any():
        numbers = pd.Series(values.astype(float), prediction.index)
    else:
        numbers = pd.Series([_number(s, v, output) for s, v in zip(prediction.index, values)],
                            prediction.index, dtype=float)
    return numbers if tradable is None else numbers.reindex(list(tradable))


def positions(prediction, output: str = "scores", tradable=None, settings: dict | None = None) -> pd.Series:
    """Share of the budget per symbol. Absolute values add up to at most 1; the rest is cash.

    up_down          every symbol gets the same share, 1/len(tradable): up is bought, down is
                     sold short. If all are up, everything is bought; "falls": "cash" holds
                     cash instead of selling short
    probability      the further from 50%, the larger the position
    expected_return  the larger the expected return, the larger the position; ignored between
                     the two thresholds, because trading would cost more than it brings
    scores           bought above the day's average and sold short below it, sized by the distance
    weights          taken as they are, scaled down if they add up to more than the budget

    ``tradable`` lists the symbols that may be held; predictions for others are ignored.
    """
    s = settings_for(output, settings)
    x = read(prediction, output, tradable)
    v = x.to_numpy()
    there = ~np.isnan(v)
    w = np.zeros(len(v))
    if output == "weights":
        w[there] = v[there]
    elif output == "up_down":
        w[there] = v[there] / len(v)
    elif output in ("probability", "expected_return"):
        middle = 0.5 if output == "probability" else 0.0
        chosen = there & ((v > s["buy_above"]) | (v < s["short_below"]))
        w[chosen] = v[chosen] - middle
    elif s["style"] == "proportional" and there.any():
        w[there] = v[there] - v[there].mean()
    elif there.any():
        order = sorted(np.flatnonzero(there), key=lambda i: (-v[i], str(x.index[i])))
        longs = [i for i in order if v[i] > s["buy_above"]][:s["count"]]
        # dividing by count, not by how many qualified, keeps cash when few do
        side = 0.5 if s["style"] == "long_short" else 1.0
        w[longs] = side / s["count"]
        if s["style"] == "long_short":
            shorts = [i for i in reversed(order) if v[i] < s["short_below"] and i not in longs]
            w[shorts[:s["count"]]] = -side / s["count"]
    if output in ("up_down", "probability", "expected_return") and s["falls"] == "cash":
        w[w < 0] = 0.0
    gross = np.abs(w).sum()
    by_size = output in ("probability", "expected_return") or \
        (output == "scores" and s["style"] == "proportional")
    if gross > 1 or (by_size and gross > 1e-12):
        w = w / gross
    return pd.Series(np.clip(w, -s["max_weight"], s["max_weight"]), x.index)

"""The 15:30 reversal of scripts/fast_executable.py, on live prices."""

import pandas as pd

from fast_executable import liquid_mask, reversal_book

NAME = "ETF reversal, 15:30"
DESCRIPTION = ("Buys the day's losers and shorts its winners among the 30 most traded ETFs. "
               "Meant for about 15:30 New York, filled at the close. Its edge is unproven.")
OUTPUT = "weights"
DEFAULTS = {"when": "close", "budget": 50000}


def predict(data):
    # last year's most traded ETFs, as in scripts/paper_reversal.py
    year = data.session.year
    probe = pd.Timestamp(year=year, month=1, day=2)
    last = data.close.index.year == year - 1
    close = pd.concat([data.close[last], data.close.iloc[-1:].set_axis([probe])])
    volume = pd.concat([data.volume[last], data.volume.iloc[-1:].set_axis([probe])])
    mask = liquid_mask(close, volume).loc[probe]
    names = sorted(mask.index[mask])
    move = (data.price[names] / data.close[names].ffill(limit=1).iloc[-1] - 1).to_frame().T
    if move.isna().sum(axis=1).iloc[0] > 3:
        raise ValueError("more than 3 ETFs have no price today")
    return reversal_book(move, move.notna()).iloc[0]

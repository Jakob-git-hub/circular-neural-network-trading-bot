"""The 15:30 reversal of scripts/fast_executable.py, on live prices."""

from dashboard.notebook_model import book, most_traded

NAME = "ETF reversal, 15:30"
DESCRIPTION = ("Buys the day's losers and shorts its winners among the 30 most traded ETFs. "
               "Meant for about 15:30 New York, filled at the close. Its edge is unproven.")
OUTPUT = "weights"
DEFAULTS = {"when": "close", "budget": 50000}


def predict(data):
    move = data.price / data.close.ffill(limit=1).iloc[-1] - 1
    if move[most_traded(data)].isna().sum() > 3:
        raise ValueError("more than 3 ETFs have no price today")
    return book(-move, data)

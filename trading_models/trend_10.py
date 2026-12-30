"""The 12-month trend rule of scripts/simple_portfolio.py on 10 broad ETFs."""

import pandas as pd

from improved_portfolio import portfolio

NAME = "Trend, 10 ETFs"
DESCRIPTION = ("Holds a broad ETF only if it rose over 12 months, sized by risk. "
               "Slow: once a month is enough.")
OUTPUT = "weights"
SYMBOLS = "SPY IWM EFA EEM IEF TLT LQD GLD DBC VNQ"


def predict(data):
    close = data.close_now
    # the cash rate only affects this function's returns, not its weights
    return portfolio(close, pd.Series(0.0, close.index), True, False)[1].iloc[-1]

"""How to connect a prediction model to the dashboard.

1. Copy this file in the same folder, or use "Add a model" in the dashboard.
2. Fill in predict(). It appears in the dashboard's list straight away.

The dashboard turns what predict() returns into trades, using the budget and
rules you set there. This file never has to know about orders.
"""

import pandas as pd

NAME = "My model"
DESCRIPTION = "One line on what it does."

# "scores":  higher means you expect it to do better. The dashboard picks the trades.
# "weights": the share of the budget to hold in each symbol; negative sells short.
OUTPUT = "scores"

# Which symbols to load. Delete this line to get the project's 77 ETFs.
SYMBOLS = "SPY QQQ IWM EFA EEM TLT IEF GLD"


def predict(data) -> pd.Series:
    """Return one number per symbol. Leave a symbol out if there is no opinion.

    data.close, data.open, data.high, data.low, data.volume
        tables of finished days since 2016: dates down, symbols across
    data.price      the latest price of each symbol
    data.close_now  data.close with the latest price added as today's row
    data.now        the current New York time
    data.intraday   {"p15": table, "p1530": table}, the prices at 15:00 and 15:30 on
                    the last 45 days; only if this file has a line  INTRADAY = True

    For a trained network, keep its weights next to this file and load them here:

        import torch
        from pathlib import Path
        net = MyNet()
        net.load_state_dict(torch.load(Path(__file__).with_name("my_net.pt")))
        net.eval()

    Install what it needs once with:  .venv/bin/pip install torch
    """
    # Placeholder: the return over the last 20 days. Replace it with your model.
    return data.close_now.iloc[-1] / data.close_now.iloc[-21] - 1

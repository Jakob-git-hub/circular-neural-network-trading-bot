"""The lab's prices as rolling-window TensorFlow datasets. TensorFlow is optional:

    pip install tensorflow "numpy<2.5"

The numpy limit is needed because TensorFlow 2.22 does not start with 2.6.

    from trading_lab import rolling_dataset, latest_windows

    class MyModel:
        def fit(self, data):                      # only the history up to the refit
            self.net = make_keras_model()         # input shape (20, 1)
            self.net.fit(rolling_dataset(data), epochs=3)

        def predict(self, data):
            tickers, x = latest_windows(data)
            return pd.Series(self.net.predict(x)[:, 0], tickers)

Any dataset can be kept on disk: ``dataset.save("data/my_windows")``, and later
``tf.data.Dataset.load("data/my_windows")``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BEFORE_TESTS = "2018-12-31"


def tensorflow():
    try:
        import tensorflow
    except (ImportError, AttributeError) as error:         # AttributeError: numpy too new
        raise ImportError('TensorFlow is missing or does not fit your numpy. Run: '
                          'pip install tensorflow "numpy<2.5", then restart the '
                          f'notebook kernel. ({error})') from error
    return tensorflow


def _moves(close: pd.DataFrame) -> pd.DataFrame:
    return close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)


def rolling_windows(data, days: int = 20, end: str | None = None):
    """Numpy arrays: ``days`` daily moves per window, oldest first, shape (windows,
    days, 1), and the next day's move, shape (windows,). In order of date.

    ``data`` is what fit(data) receives, ``lab.data`` or a table of closing
    prices. ``lab.data`` is cut before the test years unless ``end`` says otherwise.
    """
    if isinstance(data, dict):
        close = data["close"]
        if end is None:
            end = BEFORE_TESTS
            print(f"Using prices up to {end}: later years are the test. Pass end= to change it.")
    else:
        close = data if isinstance(data, pd.DataFrame) else data.close
    moves = _moves(close.loc[:end] if end else close).to_numpy(np.float32)
    if len(moves) <= days:
        raise ValueError(f"windows of {days} days need more than {len(moves)} days of prices")
    runs = np.lib.stride_tricks.sliding_window_view(moves, days + 1, axis=0)
    runs = runs.reshape(-1, days + 1)                      # day by day, ticker by ticker
    runs = runs[np.isfinite(runs).all(axis=1)]
    return runs[:, :days, None].copy(), runs[:, days].copy()


def rolling_dataset(data, days: int = 20, batch: int = 512, shuffle: bool = True,
                    end: str | None = None):
    """``rolling_windows`` as a batched tf.data.Dataset, reshuffled every epoch.

    Use ``shuffle=False`` to keep the order of dates, for example to split off
    the latest part for validation.
    """
    tf = tensorflow()
    x, y = rolling_windows(data, days, end)
    made = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        made = made.shuffle(len(x))
    return made.batch(batch).prefetch(tf.data.AUTOTUNE)


def latest_windows(data, days: int = 20):
    """Tickers and their newest window for predict(data), ending with today's move
    so far (yesterday's close to the current price)."""
    moves = _moves(data.close_now.iloc[-days - 1:]).iloc[1:]
    moves = moves.loc[:, np.isfinite(moves).all()]
    if len(moves) < days:
        raise ValueError(f"windows of {days} days need more history")
    return moves.columns, moves.to_numpy(np.float32).T[:, :, None]


def part_dataset(part, batch: int = 512, shuffle: bool = True):
    """All of the lab's inputs for a Part, shape (batch, 20, inputs), and targets.

    Windows are cut as they are needed, because all of them at once would take
    several gigabytes. The same is true on disk if you save it.
    """
    tf = tensorflow()

    def batches():
        order = np.random.permutation(len(part)) if shuffle else np.arange(len(part))
        for i in range(0, len(order), batch):
            rows = order[i:i + batch]
            yield part.windows(rows).astype(np.float32), part.y[rows].astype(np.float32)

    days, inputs = part.windows(np.arange(1)).shape[1:]
    made = tf.data.Dataset.from_generator(batches, output_signature=(
        tf.TensorSpec((None, days, inputs), tf.float32), tf.TensorSpec((None,), tf.float32)))
    count = -(-len(part) // batch)
    return made.apply(tf.data.experimental.assert_cardinality(count)).prefetch(tf.data.AUTOTUNE)

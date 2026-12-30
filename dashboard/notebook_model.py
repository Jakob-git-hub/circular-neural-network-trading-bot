"""Runs a model that was exported from a notebook, training it when needed.

Its scores become the same positions as in the standard test (trading_lab): long
and short the 30 most traded ETFs, in proportion to the score.
"""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import pandas as pd

from dashboard.models import ROOT

FITTED = ROOT / "data" / "trading" / "fitted"
REFIT_DAYS = 730                                # the standard test refits every two years


def most_traded(data) -> list[str]:
    """The 30 ETFs with the most dollar volume last year, as in scripts/paper_reversal.py."""
    from fast_executable import liquid_mask
    from fetch_etf_panel import EXTRA, TICKERS

    names = [t for t in list(TICKERS) + EXTRA if t in data.close.columns]
    year, probe = data.session.year, pd.Timestamp(year=data.session.year, month=1, day=2)
    last = data.close.index.year == year - 1
    close, volume = (pd.concat([t.loc[last, names], t[names].iloc[-1:].set_axis([probe])])
                     for t in (data.close, data.volume))
    mask = liquid_mask(close, volume).loc[probe]
    return sorted(mask.index[mask])


def book(scores, data) -> pd.Series:
    """Weights from scores; higher is bought."""
    from fast_executable import reversal_book

    names = most_traded(data)
    scores = pd.Series(scores, dtype=float).reindex(names).where(data.price.reindex(names).notna())
    low_is_bought = -scores.to_frame().T
    return reversal_book(low_is_bought, low_is_bought.notna()).iloc[0]


def live(model_class, data, file: str, folder: Path = FITTED):
    """Weights from ``model_class().predict(data)``; a model with fit(data) is trained first and kept.

    It is trained again after two years, or when the file has changed.
    """
    model = model_class()
    if hasattr(model, "fit"):
        path = folder / f"{Path(file).stem}.pickle"
        code = hashlib.sha256(Path(file).read_bytes()).hexdigest()
        saved = pickle.loads(path.read_bytes()) if path.exists() else None    # written below only
        age = None if saved is None else (data.session - pd.Timestamp(saved["session"])).days
        if saved and saved["code"] == code and 0 <= age < REFIT_DAYS:
            model.__dict__.update(saved["state"])
        else:
            print("training the model on all data until today")
            model.fit(data)
            folder.mkdir(parents=True, exist_ok=True)
            draft = path.with_suffix(".tmp")
            draft.write_bytes(pickle.dumps({"code": code, "session": str(data.session.date()),
                                            "state": model.__dict__}))
            draft.replace(path)
    return book(model.predict(data), data)

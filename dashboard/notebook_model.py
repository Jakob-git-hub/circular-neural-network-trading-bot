"""Runs a model that was exported from a notebook, training it when needed.

Its predictions become the same positions as in the standard test (trading_lab):
dashboard/positions.py decides on the 30 most traded ETFs, with the kind of
prediction and the settings that the model's class names.
"""

from __future__ import annotations

import contextlib
import hashlib
import pickle
import sys
from pathlib import Path

import pandas as pd

from dashboard.models import ROOT
from dashboard.positions import positions, read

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


def book(prediction, data, output: str = "scores", settings: dict | None = None) -> pd.Series:
    """Weights for the most traded ETFs that have a price today."""
    names = [t for t in most_traded(data) if data.price.get(t, float("nan")) > 0]
    weights = positions(prediction, output, names, settings)
    seen = read(prediction, output, names).dropna()
    weights.attrs["prediction"] = {"output": output, "values": {k: float(v) for k, v in seen.items()}}
    return weights


def own_objects(model_class):
    """Lets Keras rebuild the layers, models and losses that the notebook cell defines."""
    keras, module = sys.modules.get("keras"), sys.modules.get(model_class.__module__)
    if keras is None or module is None:
        return contextlib.nullcontext()
    return keras.utils.custom_object_scope(
        {name: value for name, value in vars(module).items() if callable(value)})


def restore(model, path: Path, code: str, session) -> bool:
    """Put back what an earlier fit learned. False if the model has to be trained."""
    if not path.exists():
        return False
    try:
        with own_objects(type(model)):
            saved = pickle.loads(path.read_bytes())                  # written by keep() only
    except Exception as error:
        print(f"the trained model could not be loaded: {type(error).__name__}: {str(error)[:200]}")
        return False
    if saved["code"] != code or not 0 <= (session - pd.Timestamp(saved["session"])).days < REFIT_DAYS:
        return False
    model.__dict__.update(saved["state"])
    return True


def keep(model, path: Path, code: str, session) -> None:
    """Save what fit learned. A model that cannot be saved still trades."""
    try:
        data = pickle.dumps({"code": code, "session": str(session.date()), "state": model.__dict__})
    except Exception as error:
        print("the trained model could not be saved, so it is trained again every time: "
              f"{type(error).__name__}: {str(error)[:200]}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(".tmp")
    draft.write_bytes(data)
    draft.replace(path)


def live(model_class, data, file: str, folder: Path = FITTED):
    """Weights from ``model_class().predict(data)``; a model with fit(data) is trained first and kept.

    It is trained again after two years, or when the file has changed.
    """
    model = model_class()
    if hasattr(model, "fit"):
        path = folder / f"{Path(file).stem}.pickle"
        code = hashlib.sha256(Path(file).read_bytes()).hexdigest()
        if not restore(model, path, code, data.session):
            print("training the model on all data until today")
            model.fit(data)
            keep(model, path, code, data.session)
    return book(model.predict(data), data, getattr(model, "output", "scores"),
                getattr(model, "settings", None))

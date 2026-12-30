"""Run the standard contenders:  python -m trading_lab gru trees --workers 4"""

import argparse

from . import Lab
from .models import STANDARD

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("models", nargs="+", choices=list(STANDARD))
ap.add_argument("--workers", type=int, default=1)
a = ap.parse_args()
lab = Lab()
for key in a.models:
    kind, make = STANDARD[key]
    lab.test(make(), name=f"{kind}, stocks and ETFs", kind=kind, workers=a.workers)

"""Reads model_tests/results.jsonl: one JSON line per tested model, failures included.

Required: id, name, tested_on, passed, stats {sharpe, annual, drawdown, turnover}.
Optional: kind, reason, period [start, end], costs, benchmarks {name: stats},
versus_reversal [low, high], growth [[date, wealth], ...], model_file, notes.
Returns are after costs and written as fractions; unknown numbers are null.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from dashboard.models import FOLDER, ROOT, ModelError, slug

FILE = ROOT / "model_tests" / "results.jsonl"
STATS = ("sharpe", "annual", "drawdown", "turnover")


def _number(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{value!r} is not a number")
    return float(value)


def _stats(given: dict) -> dict:
    return {k: _number(given.get(k)) for k in STATS}


def _clean(row: dict, folder: Path) -> dict:
    out = {k: str(row[k]) for k in ("id", "name", "tested_on")}
    if not isinstance(row["passed"], bool):
        raise ValueError("passed must be true or false")
    out.update(passed=row["passed"], stats=_stats(row["stats"]))
    for key in ("kind", "reason", "costs", "notes", "model_file"):
        out[key] = None if row.get(key) is None else str(row[key])
    out["benchmarks"] = {str(n): _stats(s) for n, s in (row.get("benchmarks") or {}).items()}
    out["period"] = [str(d) for d in row["period"]] if row.get("period") else None
    low_high = row.get("versus_reversal")
    out["versus_reversal"] = [_number(v) for v in low_high] if low_high else None
    out["growth"] = [[str(d), _number(v)] for d, v in row["growth"]] if row.get("growth") else None
    name = Path(out["model_file"]).name if out["model_file"] else None
    if name is None:                            # a notebook model that was exported by name
        try:
            name = f"{slug(out['name'])}.py"
        except ModelError:
            pass
    out["connected"] = Path(name).stem if name and (folder / name).is_file() else None
    return out


def read(file: Path = FILE, folder: Path = FOLDER) -> dict:
    """Newest first. A line that cannot be read is reported, not hidden."""
    results, problems = [], []
    lines = file.read_text(encoding="utf-8").splitlines() if file.exists() else []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            results.append(_clean(json.loads(line), folder))
        except (KeyError, ValueError, TypeError, AttributeError) as error:
            what = f"{error} is missing" if isinstance(error, KeyError) else str(error)
            problems.append(f"Line {number} of {file.name} could not be read: {what}")
    return {"results": results[::-1], "problems": problems}


def latest(file: Path = FILE, folder: Path = FOLDER) -> dict[str, dict]:
    """The newest verdict per connected model file."""
    out: dict[str, dict] = {}
    for r in read(file, folder)["results"]:
        if r["connected"]:
            out.setdefault(f"{r['connected']}.py", {"passed": r["passed"], "tested_on": r["tested_on"]})
    return out

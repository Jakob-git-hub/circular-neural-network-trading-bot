"""Finding the model files in trading_models/ and running one safely.

A model is one Python file with a ``predict(data)`` function. It runs in its own
process, so edits take effect at once and a crash cannot take the dashboard down.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from dashboard.positions import OUTPUTS

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "trading_models"
TIMEOUT = 300
TRAIN_TIMEOUT = 3600                             # a run that may have to train first


class ModelError(Exception):
    """Something the author of a model file can fix; the message says what."""


def read(path: Path, standard: list[str]) -> dict:
    """What a model file says about itself, without running it."""
    info = {"id": path.stem, "file": path.name, "name": path.stem.replace("_", " ").capitalize(),
            "description": "", "output": "scores", "symbols": list(standard), "defaults": {},
            "intraday": False, "trains": False,
            "error": None}
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        functions = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        for node in tree.body:
            if not (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)):
                continue
            key = node.targets[0].id
            if key in ("NAME", "DESCRIPTION", "OUTPUT", "SYMBOLS", "DEFAULTS", "INTRADAY", "TRAINS"):
                try:
                    info[key.lower()] = ast.literal_eval(node.value)
                except ValueError:
                    raise ModelError(f"{key} must be written out as a plain value")
        if "predict" not in functions:
            raise ModelError("the file has no predict(data) function")
        if info["output"] not in OUTPUTS:
            raise ModelError(f"OUTPUT must be one of: {', '.join(OUTPUTS)}")
        if isinstance(info["symbols"], str):
            info["symbols"] = info["symbols"].split()
        info["symbols"] = sorted({str(s).upper() for s in info["symbols"]})
        if not info["symbols"]:
            raise ModelError("SYMBOLS is empty")
        if not isinstance(info["defaults"], dict):
            raise ModelError("DEFAULTS must be a dictionary")
    except SyntaxError as error:
        info["error"] = f"syntax error on line {error.lineno}: {error.msg}"
    except (ModelError, OSError, UnicodeDecodeError) as error:
        info["error"] = str(error)
    if info["error"]:
        info.update(symbols=[], defaults={})
    return info


def find(standard: list[str], folder: Path = FOLDER) -> list[dict]:
    """Every model file. Names starting with an underscore are skipped."""
    return [read(p, standard) for p in sorted(folder.glob("*.py")) if not p.name.startswith("_")]


def slug(name: str) -> str:
    """A file name for a model's name."""
    out = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    if not out or not out[0].isalpha() or len(out) > 50:
        raise ModelError("start the name with a letter, and use letters and numbers")
    return out


def create(name: str, folder: Path = FOLDER) -> str:
    """Copy the template to a new file named after the model, and return its id."""
    path = folder / f"{slug(name)}.py"
    text = (folder / "_template.py").read_text(encoding="utf-8")
    text = text.replace('NAME = "My model"', f"NAME = {json.dumps(name.strip())}")
    try:
        with path.open("x", encoding="utf-8") as f:
            f.write(text)
    except FileExistsError:
        raise ModelError(f"{path.name} already exists")
    return path.stem


def run(model: dict, database: Path, session: str, now: str, prices: dict[str, float],
        folder: Path = FOLDER, timeout: int | None = None, intraday: dict | None = None) -> tuple[dict, str]:
    """({"values": number per symbol, "prediction": see run_model}, what the model printed)."""
    if model["error"]:
        raise ModelError(model["error"])
    timeout = timeout or (TRAIN_TIMEOUT if model["trains"] else TIMEOUT)
    with tempfile.TemporaryDirectory() as tmp:
        job, answer = Path(tmp) / "job.json", Path(tmp) / "answer.json"
        job.write_text(json.dumps({
            "file": str(folder / model["file"]), "database": str(database), "session": session,
            "now": now, "symbols": model["symbols"], "output": model["output"], "prices": prices, "intraday": intraday}))
        env = {k: v for k, v in os.environ.items() if not k.startswith("APCA_")}
        try:
            done = subprocess.run([sys.executable, "-m", "dashboard.run_model", str(job), str(answer)],
                                  cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise ModelError(f"the model took longer than {timeout} seconds")
        printed = (done.stdout + done.stderr)[-4000:]
        if not answer.exists():
            raise ModelError("the model stopped without an answer. " + printed[-1500:])
        result = json.loads(answer.read_text())
    if "error" in result:
        raise ModelError(result["error"])
    return result, printed

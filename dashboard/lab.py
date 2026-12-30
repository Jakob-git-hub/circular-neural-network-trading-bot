"""The test lab: notebooks with the data ready, opened in Jupyter on this computer.

The data and the standard test come from the ``trading_lab`` package. This file
sets up Jupyter, creates notebooks, and turns a notebook's model into a file that
the Trade tab can use.
"""

from __future__ import annotations

import ast
import atexit
import importlib
import importlib.util
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from dashboard import models
from dashboard.models import ROOT, ModelError
from dashboard.positions import OUTPUTS

NOTEBOOKS = ROOT / "notebooks"
NEEDS = Path(__file__).with_name("requirements-lab.txt")
MARK = "# MODEL"
EXPORTED = '"""Exported from notebooks/'


class LabError(Exception):
    """Something the person can act on; the message says what."""


def cell_source(cell: dict) -> str:
    source = cell.get("source", "")
    return source if isinstance(source, str) else "".join(source)


def model_cell(path: Path) -> str:
    """The notebook cell that starts with # MODEL, checked for a usable class."""
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    found = [cell_source(c) for c in cells
             if c["cell_type"] == "code" and cell_source(c).lstrip().startswith(MARK)]
    if len(found) != 1:
        raise LabError(f"the notebook needs exactly one cell that starts with {MARK}; "
                       f"it has {len(found)}")
    try:
        tree = ast.parse(found[0])
    except SyntaxError as error:
        raise LabError(f"the {MARK} cell has a syntax error on line {error.lineno}: {error.msg}")
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Model"]
    if not classes:
        raise LabError(f"the {MARK} cell needs a class called Model")
    methods = {n.name: n for n in classes[-1].body if isinstance(n, ast.FunctionDef)}
    if "predict" not in methods or [a.arg for a in methods["predict"].args.args][1:] != ["data"]:
        raise LabError("only a Model with predict(self, data) can be traded so far. PyTorch and "
                       "scikit-learn models can be tested, but not traded from here yet")
    for node in classes[-1].body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "output":
            kind = getattr(node.value, "value", None)
            if kind not in OUTPUTS:
                raise LabError(f"the Model's output must be one of: {', '.join(OUTPUTS)}")
    return found[0]


def export(notebook: str, symbols: list[str], folder: Path = NOTEBOOKS,
           target: Path = models.FOLDER) -> str:
    """Write trading_models/<notebook>.py from the notebook's model cell. Returns the id."""
    path = find(notebook, folder)
    slug, source = path.stem, model_cell(path)
    trains = any(isinstance(n, ast.FunctionDef) and n.name == "fit"
                 for c in ast.parse(source).body if isinstance(c, ast.ClassDef) and c.name == "Model"
                 for n in c.body)
    out = target / f"{slug}.py"
    if out.exists() and not out.read_text(encoding="utf-8").startswith(EXPORTED):
        raise LabError(f"trading_models/{out.name} exists and was not made from a notebook, "
                       "so it was left as it is. Rename the notebook")
    title = title_of(path)
    out.write_text(
        f'{EXPORTED}{path.name}. Change it there and export again."""\n\n'
        "from dashboard.notebook_model import live\n\n"
        f"NAME = {json.dumps(title, ensure_ascii=False)}\n"
        f'DESCRIPTION = "From the notebook {path.name}."\n'
        'OUTPUT = "weights"\n'
        'DEFAULTS = {"when": "close", "budget": 50000, "max_weight": 0.5}\n'
        f"SYMBOLS = {json.dumps(' '.join(symbols))}\n"
        f"INTRADAY = {'intraday' in source}\n"            # takes some 20 seconds, so only if used
        f"TRAINS = {trains}\n\n"
        f"{source.rstrip()}\n\n\n"
        "def predict(data):\n    return live(Model, data, __file__)\n", encoding="utf-8")
    problem = models.read(out, ["SPY"])["error"]
    if problem:
        out.unlink()
        raise LabError(problem)
    return slug


def find(name: str, folder: Path = NOTEBOOKS) -> Path:
    for path in folder.glob("*.ipynb"):
        if path.name == name and not name.startswith("_"):
            return path
    raise LabError("there is no such notebook")


def title_of(path: Path) -> str:
    try:
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
            first = cell_source(cell).strip().split("\n")[0]
            if cell["cell_type"] == "markdown" and first.startswith("# "):
                return first[2:].strip()
    except (ValueError, KeyError, OSError):
        pass
    return path.stem.replace("_", " ").capitalize()


def create(name: str, folder: Path = NOTEBOOKS) -> str:
    slug, title = models.slug(name), " ".join(name.split())
    book = json.loads((folder / "_start.ipynb").read_text(encoding="utf-8"))
    for cell in book["cells"]:
        inside = json.dumps(title, ensure_ascii=False) if cell["cell_type"] == "code" else title
        old = '"My model"' if cell["cell_type"] == "code" else "My model"
        cell["source"] = cell_source(cell).replace(old, inside)
    try:
        with (folder / f"{slug}.ipynb").open("x", encoding="utf-8") as f:
            json.dump(book, f, indent=1, ensure_ascii=False)
    except FileExistsError:
        raise LabError(f"notebooks/{slug}.ipynb already exists")
    return f"{slug}.ipynb"


class Workspace:
    """Starts Jupyter when it is first needed and keeps it for later notebooks."""

    def __init__(self, keys=lambda: None, symbols=(), folder: Path = NOTEBOOKS, python: str = sys.executable):
        self.keys, self.symbols = keys, sorted(symbols)
        self.folder, self.python = folder, python
        self._lock = threading.Lock()
        self._jupyter = None
        self._url = self._token = ""
        self.setup = {"running": False, "error": None}

    @staticmethod
    def missing() -> list[str]:
        importlib.invalidate_caches()
        return [m for m in ("jupyterlab", "matplotlib", "sklearn", "torch", "trading_lab")
                if importlib.util.find_spec(m) is None]

    def status(self, results: list[dict]) -> dict:
        missing = self.missing()
        newest = {}
        for r in results:
            newest.setdefault(r["name"], {"passed": r["passed"], "tested_on": r["tested_on"]})
        books = [{"file": p.name, "name": title_of(p), "changed": p.stat().st_mtime,
                  "result": newest.get(title_of(p)),
                  "traded": (models.FOLDER / f"{p.stem}.py").exists()}
                 for p in self.folder.glob("*.ipynb") if not p.name.startswith("_")]
        return {"ready": not [m for m in missing if m != "trading_lab"],
                "test_ready": "trading_lab" not in missing, "setup": dict(self.setup),
                "running": self._alive(),
                "notebooks": sorted(books, key=lambda b: -b["changed"])}

    def install(self) -> None:
        if sys.prefix == sys.base_prefix:
            raise LabError("start the dashboard with start.command first, or run: "
                           "pip install -r dashboard/requirements-lab.txt")
        with self._lock:
            if self.setup["running"]:
                return
            self.setup = {"running": True, "error": None}

        def work():
            try:
                done = subprocess.run([self.python, "-m", "pip", "install", "-q", "-r", str(NEEDS)],
                                      capture_output=True, text=True)
                error = None if done.returncode == 0 else (done.stderr.strip()[-500:] or "pip failed")
            except OSError as problem:
                error = str(problem)
            self.setup = {"running": False, "error": error}

        threading.Thread(target=work, daemon=True).start()

    def _alive(self) -> bool:
        return self._jupyter is not None and self._jupyter.poll() is None

    def open(self, name: str) -> str:
        """The address of a notebook, starting Jupyter if needed."""
        path = find(name, self.folder)
        with self._lock:
            if not self._alive():
                self._start()
            return (f"{self._url}/lab/tree/{urllib.parse.quote(path.name)}"
                    f"?token={self._token}")

    def _start(self) -> None:
        if importlib.util.find_spec("jupyterlab") is None:
            raise LabError("set up the lab first")
        ip = os.environ.get("JUPYTER_IP", "127.0.0.1")           # both are set in the Docker image
        port = int(os.environ.get("JUPYTER_PORT", 0))
        if not port:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
        self._token, self._url = secrets.token_urlsafe(24), f"http://127.0.0.1:{port}"
        private = ROOT / "data" / "jupyter"              # not the person's own Jupyter settings
        private.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "JUPYTER_TOKEN": self._token, "JUPYTER_CONFIG_DIR": str(private),
               "JUPYTER_PREFER_ENV_PATH": "1", "PYTHONPATH": str(ROOT)}
        pair = self.keys()
        if pair:
            env["APCA_API_KEY_ID"], env["APCA_API_SECRET_KEY"] = pair
        log = (private / "log.txt").open("w")
        self._jupyter = subprocess.Popen(
            [self.python, "-m", "jupyter", "lab", "--no-browser", f"--ServerApp.ip={ip}",
             f"--ServerApp.port={port}", "--ServerApp.port_retries=0",
             f"--ServerApp.root_dir={self.folder}"],
            cwd=ROOT, env=env, stdout=log, stderr=log, stdin=subprocess.DEVNULL)
        log.close()
        atexit.register(self.stop)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        request = urllib.request.Request(f"{self._url}/api/status",
                                         headers={"Authorization": f"token {self._token}"})
        for _ in range(120):
            if not self._alive():
                break
            try:
                with opener.open(request, timeout=2):
                    return
            except OSError:
                time.sleep(0.5)
        self.stop()
        raise LabError("Jupyter did not start. Its messages are in data/jupyter/log.txt")

    def stop(self) -> None:
        if self._alive():
            self._jupyter.terminate()
            try:
                self._jupyter.wait(10)
            except subprocess.TimeoutExpired:
                self._jupyter.kill()
        self._jupyter = None

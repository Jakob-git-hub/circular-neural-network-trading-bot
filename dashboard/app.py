"""The local dashboard: trade models on an Alpaca paper account, and study strategies.

    python -m dashboard.app          # then open http://127.0.0.1:8050

It listens on this computer only. Orders go to Alpaca's paper account and nowhere
else. The backtests use their own prices from Yahoo Finance, fetched on request
from the Backtests tab or with --download.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlparse

from dashboard import engine, lab, model_tests, models
from dashboard.alpaca import AlpacaError
from dashboard.trader import FLAT, Refused, Trader

PAGE = Path(__file__).with_name("index.html")
SCRIPTS = ("/trade.js", "/lab.js")
MAX_BODY = 20_000


class Backtests:
    """The backtest prices, loaded in the background because they take a while."""

    def __init__(self, market=None):
        self.market, self.message = market, "The backtest prices have not been downloaded yet."
        self.busy = False

    def start(self, download: bool) -> None:
        if self.busy or (not download and not (engine.DATA / "macro.csv").exists()):
            return
        self.busy = True
        self.message = ("Downloading prices from Yahoo Finance. This takes a few minutes."
                        if download else "Loading the backtest prices.")

        def work():
            try:
                if download:
                    engine.download()
                self.market = engine.Market.load()
            except Exception as error:
                self.message = f"That did not work: {error}"
            finally:
                self.busy = False

        threading.Thread(target=work, daemon=True).start()


def params(query: dict) -> tuple[float, str, str]:
    """Cost and period from the query string, refusing anything unexpected."""
    cost = float(query.get("cost", ["1"])[0])
    start = query.get("start", ["2008-01-01"])[0]
    end = query.get("end", ["2099-12-31"])[0]
    date = re.compile(r"\d{4}-\d{2}-\d{2}")
    if not 0 <= cost <= 100 or not date.fullmatch(start) or not date.fullmatch(end):
        raise ValueError("bad cost or date")
    return cost, start, end


def respond(market, path: str, query: dict):
    """(status, content type, body) for one GET of the research pages."""
    if path == "/":
        return 200, "text/html; charset=utf-8", PAGE.read_bytes()
    if path in SCRIPTS:
        return 200, "text/javascript; charset=utf-8", PAGE.with_name(path[1:]).read_bytes()
    try:
        if path == "/api/overview":
            data = engine.overview(market, *params(query))
        elif path == "/api/strategy":
            data = engine.detail(market, query.get("id", [""])[0], *params(query))
        elif path == "/api/paper":
            data = engine.paper(market)
        elif path == "/api/tests":
            data = model_tests.read()
        elif path == "/api/notes":
            data = {"text": (engine.ROOT / "docs" / "REPO_OVERVIEW.md").read_text(encoding="utf-8")}
        else:
            return 404, "application/json", b'{"error": "not found"}'
    except (KeyError, ValueError) as error:
        return 400, "application/json", json.dumps({"error": str(error)}).encode()
    return 200, "application/json", json.dumps(data, allow_nan=False).encode()


def trade_get(trader: Trader, path: str, query: dict):
    if path == "/api/trade/status":
        return trader.status()
    if path == "/api/trade/models":
        tests = model_tests.latest()
        found = [{**m, "test": tests.get(m["file"])} for m in trader.models()]
        return {"models": found, "folder": str(trader.model_folder)}
    if path == "/api/trade/equity":
        return {"points": trader.equity(query.get("period", ["1M"])[0])}
    if path == "/api/trade/history":
        return {"entries": trader.history()}
    if path == "/api/trade/prices":
        return {"symbols": trader.store.summary(), "wanted": trader.symbols()}
    return None


def trade_post(trader: Trader, path: str, body: dict):
    text = lambda key: str(body.get(key) or "")
    if path == "/api/trade/connect":
        trader.connect(text("key"), text("secret"))
        return {"ok": True}
    if path == "/api/trade/disconnect":
        trader.disconnect()
        return {"ok": True}
    if path == "/api/trade/rules":
        return {"rules": trader.set_rules(text("model"), dict(body.get("rules") or {}))}
    if path == "/api/trade/decide":
        return trader.decide(FLAT if body.get("flat") else text("model"))
    if path == "/api/trade/send":
        return trader.send(text("decision"))
    if path == "/api/trade/cancel":
        return {"cancelled": trader.cancel_open()}
    if path == "/api/trade/auto":
        return trader.set_auto(body.get("on") is True, text("model"), body.get("minutes"))
    if path == "/api/trade/download":
        trader.start_download()
        return {"ok": True}
    if path == "/api/trade/new-model":
        return {"id": models.create(text("name"), trader.model_folder)}
    return None


def lab_get(space: lab.Workspace, path: str):
    return space.status(model_tests.read()["results"]) if path == "/api/lab/status" else None


def lab_post(space: lab.Workspace, path: str, body: dict):
    name = str(body.get("name") or "")
    if path == "/api/lab/setup":
        space.install()
        return {"ok": True}
    if path == "/api/lab/new":
        return {"file": lab.create(name, space.folder)}
    if path == "/api/lab/open":
        return {"url": space.open(name)}
    if path == "/api/lab/export":
        return {"id": lab.export(name, space.symbols, space.folder)}
    return None


def serve(market, port: int, trader: Trader | None = None,
          space: lab.Workspace | None = None, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    """``market`` is an engine.Market, a Backtests holder or None."""
    lock = Lock()
    backtests = market if isinstance(market, Backtests) else Backtests(market)
    token = secrets.token_urlsafe(24)

    class Handler(BaseHTTPRequestHandler):
        def _local(self) -> bool:
            # a web page on another site must not be able to read through DNS tricks
            if self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost"):
                return True
            self.send_error(403)
            return False

        def _reply(self, status: int, kind: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data) -> None:
            self._reply(status, "application/json", json.dumps(data, allow_nan=False).encode())

        def _part(self, part, work, *args) -> None:
            if part is None:
                self._json(404, {"error": "this part is not set up"})
                return
            try:
                data = work(part, *args)
            except (Refused, models.ModelError, lab.LabError, ValueError, TypeError) as error:
                self._json(400, {"error": str(error)})
            except AlpacaError as error:
                self._json(502, {"error": f"Alpaca: {error}"})
            except Exception as error:
                self._json(500, {"error": f"{type(error).__name__}: {error}"})
            else:
                self._json(200, data) if data is not None else self._json(404, {"error": "not found"})

        def do_GET(self):
            url = urlparse(self.path)
            if not self._local():
                return
            query = parse_qs(url.query)
            if url.path.startswith("/api/trade/"):
                self._part(trader, trade_get, url.path, query)
                return
            if url.path.startswith("/api/lab/"):
                self._part(space, lab_get, url.path)
                return
            if backtests.market is None and url.path in ("/api/overview", "/api/strategy", "/api/paper"):
                self._json(409, {"error": backtests.message, "busy": backtests.busy})
                return
            with lock:
                status, kind, body = respond(backtests.market, url.path, query)
            if url.path == "/":
                body = body.replace(b"__TOKEN__", token.encode())
            self._reply(status, kind, body)

        def do_POST(self):
            if not self._local():
                return
            # only the page served above knows the token, so other sites cannot trade
            if not secrets.compare_digest(self.headers.get("X-Token", "").encode(), token.encode()):
                self._json(403, {"error": "reload this page: the dashboard was restarted"})
                return
            try:
                size = int(self.headers.get("Content-Length") or 0)
                if not 0 <= size <= MAX_BODY:
                    raise ValueError
                body = json.loads(self.rfile.read(size) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                self._json(400, {"error": "bad request"})
                return
            path = urlparse(self.path).path
            if path == "/api/backtests/download":
                backtests.start(download=True)
                self._json(200, {"ok": True})
                return
            if path.startswith("/api/lab/"):
                self._part(space, lab_post, path, body)
                return
            self._part(trader, trade_post, path, body)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--download", action="store_true", help="fetch fresh backtest prices")
    ap.add_argument("--open", action="store_true", help="open the page in the browser")
    args = ap.parse_args()
    trader = Trader(engine.DATA / "trading", list(engine.TICKERS) + engine.EXTRA)
    backtests = Backtests()
    try:
        server = serve(backtests, args.port, trader, lab.Workspace(lambda: trader.keys, engine.LAB_ETFS),
                       os.environ.get("DASHBOARD_HOST", "127.0.0.1"))   # set in the Docker image
    except OSError:
        raise SystemExit(f"port {args.port} is in use: the dashboard may already be running at "
                         f"http://127.0.0.1:{args.port}")
    backtests.start(args.download)
    threading.Thread(target=trader.auto_loop, daemon=True).start()
    url = f"http://127.0.0.1:{args.port}"
    print(f"dashboard on {url}  (Ctrl+C to stop)", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

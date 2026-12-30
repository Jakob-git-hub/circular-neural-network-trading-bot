"""A local dashboard for every strategy in the project.

    python -m dashboard.app --download   # first time, or to refresh prices
    python -m dashboard.app              # then open http://127.0.0.1:8050

It listens on this computer only, places no orders and needs no API keys.
"""

from __future__ import annotations

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlparse

from dashboard import engine

PAGE = Path(__file__).with_name("index.html")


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
    """(status, content type, body) for one GET."""
    if path == "/":
        return 200, "text/html; charset=utf-8", PAGE.read_bytes()
    try:
        if path == "/api/overview":
            data = engine.overview(market, *params(query))
        elif path == "/api/strategy":
            data = engine.detail(market, query.get("id", [""])[0], *params(query))
        elif path == "/api/paper":
            data = engine.paper(market)
        elif path == "/api/notes":
            data = {"text": (engine.ROOT / "docs" / "REPO_OVERVIEW.md").read_text()}
        else:
            return 404, "application/json", b'{"error": "not found"}'
    except (KeyError, ValueError) as error:
        return 400, "application/json", json.dumps({"error": str(error)}).encode()
    return 200, "application/json", json.dumps(data, allow_nan=False).encode()


def serve(market, port: int) -> ThreadingHTTPServer:
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            # a web page on another site must not be able to read through DNS tricks
            if self.headers.get("Host", "").split(":")[0] not in ("127.0.0.1", "localhost"):
                self.send_error(403)
                return
            with lock:
                status, kind, body = respond(market, url.path, parse_qs(url.query))
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--download", action="store_true", help="fetch fresh prices first")
    args = ap.parse_args()
    if args.download or not (engine.DATA / "close.csv").exists():
        print("downloading prices from Yahoo Finance (a few minutes)...")
        engine.download()
    server = serve(engine.Market.load(), args.port)
    print(f"dashboard on http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

"""A small client for Alpaca's PAPER account and its market data.

The live trading address is deliberately absent: nothing here can reach a real
money account. Keys travel only in headers, only to the two hosts below.
"""

from __future__ import annotations

import json
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request

PAPER = "https://paper-api.alpaca.markets"
DATA = "https://data.alpaca.markets"


class AlpacaError(Exception):
    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):          # a redirect would carry the keys along
        return None


def _context() -> ssl.SSLContext:
    context = ssl.create_default_context()
    try:                                        # python.org builds on a Mac have no certificates
        import certifi
        context.load_verify_locations(certifi.where())
    except ImportError:
        pass
    return context


_opener = None


def http_send(method: str, url: str, headers: dict, body: bytes | None) -> tuple[int, bytes]:
    """(status, body). Status 0 means that no answer arrived."""
    global _opener
    if _opener is None:
        _opener = urllib.request.build_opener(
            _NoRedirect(), urllib.request.HTTPSHandler(context=_context()))
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with _opener.open(request, timeout=30) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()
    except OSError as error:                    # URLError, timeouts, dropped connections
        return 0, str(error).encode()


class Alpaca:
    def __init__(self, key: str = "", secret: str = "", send=http_send, wait=time.sleep):
        self._headers = {"User-Agent": "paper-dashboard", "Content-Type": "application/json"}
        if key and secret:
            self._headers.update({"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})
        self._send, self._wait = send, wait

    def _call(self, method: str, base: str, path: str, query: dict | None = None, body=None):
        url = base + path + ("?" + urllib.parse.urlencode(query) if query else "")
        payload = None if body is None else json.dumps(body).encode()
        for attempt in range(6):
            status, raw = self._send(method, url, self._headers, payload)
            # 429 means "not accepted, slow down", so it is safe for orders too.
            # Any other failure is repeated only for reads.
            again = status == 429 or (method == "GET" and (status == 0 or status >= 500))
            if not again or attempt == 5:
                break
            self._wait(min(2 ** attempt, 15))
        if 200 <= status < 300:
            return json.loads(raw) if raw else None
        if status == 0:
            raise AlpacaError(f"could not reach Alpaca ({raw.decode(errors='replace')[:200]})", 0)
        try:
            message = json.loads(raw).get("message") or str(status)
        except (ValueError, AttributeError):
            text = raw.decode(errors="replace")
            message = text[:200] or str(status)
            if status == 401:               # the price service answers with a web page
                message = ("it did not accept your key. If you made a new key, open Prices "
                           "and connection below, disconnect Alpaca and paste the new one. "
                           "Otherwise try again in a minute")
            elif "<html" in text.lower():
                message = f"its server answered with error {status}. Try again in a minute"
        raise AlpacaError(message, status)

    # ------------------------------------------------------------ paper account

    def account(self) -> dict:
        return self._call("GET", PAPER, "/v2/account")

    def clock(self) -> dict:
        return self._call("GET", PAPER, "/v2/clock")

    def calendar(self, start: str, end: str) -> list[dict]:
        return self._call("GET", PAPER, "/v2/calendar", {"start": start, "end": end})

    def positions(self) -> list[dict]:
        return self._call("GET", PAPER, "/v2/positions")

    def orders(self, status: str = "open", limit: int = 500) -> list[dict]:
        return self._call("GET", PAPER, "/v2/orders", {"status": status, "limit": limit})

    def asset(self, symbol: str) -> dict:
        return self._call("GET", PAPER, "/v2/assets/" + urllib.parse.quote(symbol, safe=""))

    def equity_history(self, period: str) -> dict:
        return self._call("GET", PAPER, "/v2/account/portfolio/history",
                          {"period": period, "timeframe": "1D"})

    def cancel_order(self, order_id: str) -> None:
        self._call("DELETE", PAPER, "/v2/orders/" + urllib.parse.quote(order_id, safe=""))

    def submit(self, symbol: str, side: str, qty: float, tif: str, client_id: str) -> dict:
        """One market order. If the answer is lost, ask whether it arrived; never resend."""
        order = {"symbol": symbol, "side": side, "qty": str(int(qty) if qty == int(qty) else qty),
                 "type": "market", "time_in_force": tif, "client_order_id": client_id}
        try:
            return self._call("POST", PAPER, "/v2/orders", body=order)
        except AlpacaError as error:
            if error.status != 0 and error.status < 500:
                raise
            self._wait(1)
            try:
                return self._call("GET", PAPER, "/v2/orders:by_client_order_id",
                                  {"client_order_id": client_id})
            except AlpacaError as lookup:
                if lookup.status == 404:
                    raise error
                raise AlpacaError("no answer from Alpaca, and it is unknown whether this order "
                                  "arrived; check the order list", 0)

    # ------------------------------------------------------------ market data

    def daily_bars(self, symbols: list[str], start: str, end: str):
        """Yield (symbol, date, open, high, low, close, volume), adjusted, all pages."""
        for symbol, b in self._bars(symbols, "1Day", start, end):
            # stamped at midnight New York, which is the same UTC date
            yield symbol, b["t"][:10], b["o"], b["h"], b["l"], b["c"], b["v"]

    def half_hours(self, symbols: list[str], start: str, end: str):
        """Yield (symbol, start of the bar in UTC, open), adjusted."""
        for symbol, b in self._bars(symbols, "30Min", start, end):
            yield symbol, b["t"], b["o"]

    def _bars(self, symbols: list[str], timeframe: str, start: str, end: str):
        query = {"symbols": ",".join(symbols), "timeframe": timeframe, "start": start, "end": end,
                 "adjustment": "all", "feed": "sip", "limit": 10000}
        while True:
            page = self._call("GET", DATA, "/v2/stocks/bars", query)
            for symbol, bars in (page.get("bars") or {}).items():
                for b in bars:
                    yield symbol, b
            if not page.get("next_page_token"):
                return
            query["page_token"] = page["next_page_token"]

    def latest_trades(self, symbols: list[str]) -> dict[str, dict]:
        """Last trade per symbol. IEX is the real-time feed that a free account has."""
        out: dict[str, dict] = {}
        for i in range(0, len(symbols), 100):
            page = self._call("GET", DATA, "/v2/stocks/trades/latest",
                              {"symbols": ",".join(symbols[i:i + 100]), "feed": "iex"})
            out.update(page.get("trades") or {})
        return out

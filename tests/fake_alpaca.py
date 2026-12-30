"""A stand-in for Alpaca, with its rules that matter here. No network.

Orders fill at once unless they are for the closing auction. As at Alpaca, an
order that would cross from long to short is refused, and so is a repeated
client order id.
"""

import json
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs, urlparse

from dashboard.alpaca import DATA, PAPER, Alpaca
from dashboard.prices import NY


class FakeAlpaca:
    def __init__(self, now: datetime, closes: dict, days: list[str]):
        """``closes``: symbol to a list of closes, one per finished day in ``days``."""
        self.now, self.closes, self.days = now, closes, days
        self.price = {s: c[-1] for s, c in closes.items()}
        self.trade_time = {}
        self.open, self.cash = True, 100_000.0
        self.held, self.orders, self.calls = {}, [], []
        self.unshortable, self.lose_answer, self.hold_fills = set(), False, False
        self.close_hour = 16

    def client(self, key="PKTEST", secret="s"):
        return Alpaca(key, secret, send=self.send, wait=lambda s: None)

    def value(self):
        return sum(q * self.price[s] for s, q in self.held.items())

    def send(self, method, url, headers, body):
        u = urlparse(url)
        query = {k: v[0] for k, v in parse_qs(u.query).items()}
        base = f"{u.scheme}://{u.netloc}"
        assert base in (PAPER, DATA), "keys must never go anywhere else"
        self.calls.append((method, u.path))
        if headers.get("APCA-API-KEY-ID") != "PKTEST":
            return 401, b'{"message": "unauthorized."}'
        status, data = self.data(u.path, query) if base == DATA else \
            self.paper(method, u.path, query, json.loads(body) if body else None)
        return status, json.dumps(data).encode() if data is not None else b""

    # ---- market data
    def data(self, path, q):
        symbols = q["symbols"].split(",")
        if path == "/v2/stocks/bars":
            rows = [(s, d, c) for s in symbols if s in self.closes
                    for d, c in zip(self.days, self.closes[s]) if d >= q["start"][:10]]
            if q["timeframe"] == "30Min":                     # 55 at 15:00 and 66 at 15:30
                return 200, {"next_page_token": None, "bars": {
                    s: [{"t": f"{datetime.fromisoformat(d + clock).replace(tzinfo=NY).astimezone(timezone.utc):%Y-%m-%dT%H:%M:%SZ}",
                         "o": o} for d in self.days if d == q["start"][:10]
                        for clock, o in (("T14:30", 44), ("T15:00", 55), ("T15:30", 66))]
                    for s in symbols if s in self.closes}}
            at = int(q.get("page_token", 0))
            bars = {}
            for s, d, c in rows[at:at + 500]:                 # small pages, to test paging
                bars.setdefault(s, []).append({"t": d + "T05:00:00Z", "o": c, "h": c, "l": c,
                                               "c": c, "v": 1e6})
            return 200, {"bars": bars, "next_page_token": str(at + 500) if at + 500 < len(rows) else None}
        if path == "/v2/stocks/trades/latest":
            stamp = lambda s: self.trade_time.get(s, self.now).astimezone(timezone.utc)
            return 200, {"trades": {s: {"t": f"{stamp(s):%Y-%m-%dT%H:%M:%S}.123456789Z",
                                        "p": self.price[s]} for s in symbols if s in self.price}}
        return 404, {"message": "not found"}

    # ---- the paper account
    def paper(self, method, path, q, body):
        if path == "/v2/account":
            long = sum(max(0, n * self.price[s]) for s, n in self.held.items())
            return 200, {"equity": str(self.cash + self.value()), "last_equity": "100000",
                         "cash": str(self.cash), "long_market_value": str(long),
                         "short_market_value": str(self.value() - long), "trading_blocked": False}
        if path == "/v2/clock":
            close = self.now.replace(hour=self.close_hour, minute=0, second=0, microsecond=0)
            return 200, {"is_open": self.open, "next_close": close.isoformat(),
                         "next_open": (close + timedelta(hours=17)).isoformat()}
        if path == "/v2/calendar":
            days = self.days + [self.now.date().isoformat()]
            return 200, [{"date": d} for d in days if q["start"] <= d <= q["end"]]
        if path == "/v2/positions":
            return 200, [{"symbol": s, "qty": str(n), "side": "long" if n > 0 else "short",
                          "avg_entry_price": str(self.price[s]), "current_price": str(self.price[s]),
                          "market_value": str(n * self.price[s]), "unrealized_pl": "0"}
                         for s, n in self.held.items()]
        if path == "/v2/account/portfolio/history":
            end = self.now.timestamp()
            return 200, {"timestamp": [int(end - 86400 * i) for i in range(20, 0, -1)],
                         "equity": [0, 0] + [100000 + 37 * i * (-1) ** i for i in range(18)]}
        if path.startswith("/v2/assets/"):
            easy = path.rsplit("/", 1)[1] not in self.unshortable
            return 200, {"shortable": easy, "easy_to_borrow": easy}
        if path == "/v2/orders:by_client_order_id":
            found = [o for o in self.orders if o["client_order_id"] == q["client_order_id"]]
            return (200, found[0]) if found else (404, {"message": "order not found"})
        if path == "/v2/orders" and method == "GET":
            return 200, [o for o in reversed(self.orders) if q["status"] == "all" or o["status"] == "accepted"]
        if path == "/v2/orders":
            return self.order(body)
        if method == "DELETE":
            for o in self.orders:
                if o["id"] == path.rsplit("/", 1)[1]:
                    o["status"] = "canceled"
            return 204, None
        return 404, {"message": "not found"}

    def order(self, b):
        symbol, qty = b["symbol"], float(b["qty"])
        change = qty if b["side"] == "buy" else -qty
        now = self.held.get(symbol, 0)
        if any(o["client_order_id"] == b["client_order_id"] for o in self.orders):
            return 422, {"message": "client_order_id must be unique"}
        if now * (now + change) < 0:
            return 403, {"message": "insufficient qty available for order"}
        if b["time_in_force"] == "cls" and qty != int(qty):
            return 422, {"message": "fractional orders must be DAY orders"}
        order = {**b, "id": f"id{len(self.orders)}", "submitted_at": self.now.isoformat(),
                 "status": "accepted", "filled_qty": "0", "filled_avg_price": None}
        self.orders.append(order)
        if b["time_in_force"] == "day" and not self.hold_fills:
            self.fill(order)
        if self.lose_answer:
            return 0, None
        return 200, order

    def fill(self, order):
        change = float(order["qty"]) * (1 if order["side"] == "buy" else -1)
        symbol = order["symbol"]
        self.cash -= change * self.price[symbol]
        self.held[symbol] = self.held.get(symbol, 0) + change
        if self.held[symbol] == 0:
            del self.held[symbol]
        order.update(status="filled", filled_qty=order["qty"], filled_avg_price=str(self.price[symbol]))

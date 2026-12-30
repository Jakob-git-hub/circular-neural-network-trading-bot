"""Connects the pieces: keys, prices, models, decisions and the paper account."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

from dashboard import models
from dashboard.alpaca import Alpaca, AlpacaError
from dashboard.decide import clean_rules, plan, trading
from dashboard.models import ModelError
from dashboard.positions import positions
from dashboard.prices import NY, PriceStore

DECISION_MINUTES = 10           # a preview older than this must be made again
CLOSE_CUTOFF = 10               # Alpaca takes no closing-auction orders after 15:50
FLAT = "close-everything"


class Refused(Exception):
    """The request makes no sense right now; the message says why."""


def new_york() -> datetime:
    return datetime.now(NY)


def number(value) -> float:
    return float(value or 0)


def signed(position: dict) -> float:
    quantity = number(position["qty"])
    return -abs(quantity) if position.get("side") == "short" else quantity


def one_sided(output: str, values: dict, weights: dict) -> list[str]:
    """A warning when every prediction points the same way, which is a bet on the whole market."""
    if output in ("scores", "weights") or len(values) < 2:
        return []
    if not weights:
        return ["No prediction is strong enough to trade under these rules, so the plan is to hold cash."]
    sides = {w > 0 for w in weights.values()}
    if sides == {True}:
        return ["The plan only buys, so it rises and falls with the whole market."]
    if sides == {False}:
        return ["The plan only sells short, so it loses money when the whole market rises."]
    return []


class Trader:
    def __init__(self, folder: Path, standard: list[str], connect=Alpaca, now=new_york,
                 model_folder: Path = models.FOLDER, wait=time.sleep):
        self.folder, self.standard = Path(folder), sorted(standard)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.store = PriceStore(self.folder / "prices.db")
        self.model_folder, self._connect, self._now, self._wait = model_folder, connect, now, wait
        self._busy = threading.Lock()           # one decision, send or download at a time
        self._guard = threading.RLock()         # around the settings
        self._decisions: dict[str, dict] = {}
        self._assets: dict[tuple[str, str], bool] = {}
        self.download = {"running": False, "done": 0, "total": 0, "error": None}
        self.state = {"rules": {}, "managed": [], "auto": {"on": False, "model": None, "minutes": 28,
                                                           "last": None}}
        if (self.folder / "state.json").exists():
            self.state.update(json.loads((self.folder / "state.json").read_text()))
        self.client = self.keys = None
        key, secret = os.environ.get("APCA_API_KEY_ID"), os.environ.get("APCA_API_SECRET_KEY")
        if not (key and secret) and self._keys.exists():
            saved = json.loads(self._keys.read_text())
            key, secret = saved["key"], saved["secret"]
        if key and secret:
            self.client, self.keys = self._connect(key, secret), (key, secret)

    # ------------------------------------------------------------ files

    @property
    def _keys(self) -> Path:
        return self.folder / "keys.json"

    def _write(self, path: Path, data) -> None:
        draft = path.with_suffix(".tmp")
        draft.unlink(missing_ok=True)
        with os.fdopen(os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            json.dump(data, f, indent=1)
        os.replace(draft, path)

    def _save(self) -> None:
        with self._guard:
            self._write(self.folder / "state.json", self.state)

    def _record(self, entry: dict) -> None:
        with self._guard, (self.folder / "history.jsonl").open("a") as f:
            f.write(json.dumps({"time": self._now().isoformat(timespec="seconds"), **entry}) + "\n")

    def history(self, limit: int = 30) -> list[dict]:
        path = self.folder / "history.jsonl"
        lines = path.read_text().splitlines()[-limit:] if path.exists() else []
        return [json.loads(x) for x in reversed(lines)]

    # ------------------------------------------------------------ connection

    def connect(self, key: str, secret: str) -> None:
        key, secret = key.strip(), secret.strip()
        if not key or not secret or not (key + secret).isascii() or any(c.isspace() for c in key + secret):
            raise Refused("paste both the key and the secret")
        if key.startswith("AK"):
            raise Refused("this is a live-account key. Switch Alpaca to the paper account and "
                          "make a key there; those start with PK")
        client = self._connect(key, secret)
        try:
            client.account()
        except AlpacaError as error:
            if error.status in (401, 403):
                raise Refused("Alpaca did not accept this key and secret for the paper account")
            raise
        self._write(self._keys, {"key": key, "secret": secret})
        self.client, self.keys = client, (key, secret)

    def disconnect(self) -> None:
        self.set_auto(False)
        self._keys.unlink(missing_ok=True)
        self.client = self.keys = None

    def _need(self):
        if self.client is None:
            raise Refused("connect your Alpaca paper account first")
        return self.client

    # ------------------------------------------------------------ what the page shows

    def status(self) -> dict:
        out = {"connected": self.client is not None, "auto": self.state["auto"],
               "download": dict(self.download), "managed": self.state["managed"]}
        if self.client is None:
            return out
        account, clock = self.client.account(), self.client.clock()
        orders = self.client.orders("all", 200)     # before the positions, see _forget
        positions = self.client.positions()
        self._forget(orders, positions)
        out["managed"] = self.state["managed"]
        out["market"] = {"open": clock["is_open"], "opens": clock["next_open"],
                         "closes": clock["next_close"]}
        long, short = number(account.get("long_market_value")), number(account.get("short_market_value"))
        out["account"] = {"equity": number(account["equity"]), "cash": number(account["cash"]),
                          "today": number(account["equity"]) - number(account["last_equity"]),
                          "last_equity": number(account["last_equity"]),
                          "long": long, "short": abs(short),
                          "blocked": bool(account.get("trading_blocked") or account.get("account_blocked"))}
        out["positions"] = [{"symbol": p["symbol"], "qty": signed(p),
                             "entry": number(p.get("avg_entry_price")),
                             "price": number(p.get("current_price")),
                             "value": number(p.get("market_value")),
                             "profit": number(p.get("unrealized_pl")),
                             "ours": p["symbol"] in self.state["managed"]} for p in positions]
        out["orders"] = [{"id": o["id"], "symbol": o["symbol"], "side": o["side"],
                          "qty": number(o.get("qty")), "filled": number(o.get("filled_qty")),
                          "price": number(o.get("filled_avg_price")), "status": o["status"],
                          "at_close": o.get("time_in_force") == "cls", "time": o["submitted_at"],
                          "ours": self._ours(o), "open": self._is_open(o)} for o in orders[:60]]
        return out

    def _forget(self, orders: list[dict], positions: list[dict]) -> None:
        """Drop symbols that are fully closed, so a later purchase by hand stays yours."""
        if not self._busy.acquire(blocking=False):
            return                              # orders may be going out right now
        try:
            alive = {p["symbol"] for p in positions} | {o["symbol"] for o in orders if self._is_open(o)}
            left = [s for s in self.state["managed"] if s in alive]
            if left != self.state["managed"]:
                self.state["managed"] = left
                self._save()
        finally:
            self._busy.release()

    @staticmethod
    def _ours(order: dict) -> bool:
        return str(order.get("client_order_id", "")).startswith("dash-")

    @staticmethod
    def _is_open(order: dict) -> bool:
        return order["status"] not in ("filled", "canceled", "expired", "rejected", "replaced",
                                       "done_for_day")

    def equity(self, period: str) -> list:
        if period not in ("1M", "3M", "1A"):
            raise Refused("unknown period")
        raw = self._need().equity_history(period)
        rows = [[datetime.fromtimestamp(t, NY).date().isoformat(), round(number(v), 2)]
                for t, v in zip(raw.get("timestamp") or [], raw.get("equity") or [])]
        first = next((i for i, r in enumerate(rows) if r[1] > 0), len(rows))    # before opening: 0
        return rows[first:]

    def models(self) -> list[dict]:
        out = []
        for model in models.find(self.standard, self.model_folder):
            try:
                model["rules"] = self._rules(model)
            except ValueError as error:
                model["error"], model["rules"] = model["error"] or f"DEFAULTS: {error}", clean_rules({})
            out.append(model)
        return out

    def _model(self, key: str) -> dict:
        for model in self.models():
            if model["id"] == key:
                return model
        raise Refused("there is no such model")

    def _rules(self, model: dict) -> dict:
        saved = dict(self.state["rules"].get(model["id"], {}))
        # rules for another kind of prediction mean something else, so they are dropped
        kind = saved.pop("output", model["output"] if model["output"] in ("scores", "weights") else None)
        return clean_rules(saved if kind == model["output"] else {}, model["defaults"], model["output"])

    def set_rules(self, key: str, rules: dict) -> dict:
        model = self._model(key)
        rules = clean_rules(rules, model["defaults"], model["output"])
        with self._guard:
            self.state["rules"][key] = {**rules, "output": model["output"]}
            self._save()
        return rules

    # ------------------------------------------------------------ prices

    def symbols(self) -> list[str]:
        wanted = set(self.standard) | {"SPY"}
        for model in models.find(self.standard, self.model_folder):
            wanted |= set(model["symbols"])
        return sorted(wanted)

    def start_download(self) -> None:
        self._need()
        if not self._busy.acquire(blocking=False):
            raise Refused("another task is still running")
        self.download = {"running": True, "done": 0, "total": 0, "error": None}

        def work():
            try:
                self._update(self.symbols())
            except Exception as error:
                self.download["error"] = str(error)
            finally:
                self.download["running"] = False
                self._busy.release()

        threading.Thread(target=work, daemon=True).start()

    def _update(self, symbols: list[str]) -> None:
        self.store.update(self._need(), symbols, self._now(),
                          lambda done, total: self.download.update(done=done, total=total))

    # ------------------------------------------------------------ decide

    def decide(self, key: str) -> dict:
        """Run a model and work out the orders. Sends nothing."""
        self._need()
        if not self._busy.acquire(blocking=False):
            raise Refused("another task is still running")
        try:
            return self._decide(key)
        finally:
            self._busy.release()

    def _decide(self, key: str) -> dict:
        client = self._need()
        flat = key == FLAT
        managed = set(self.state["managed"])
        held = {p["symbol"]: signed(p) for p in client.positions()}
        notes, values, printed, output = [], {}, "", "weights"
        if flat:
            name, rules, symbols = "Close everything", clean_rules({}), []
            weights = {}
        else:
            model = self._model(key)
            name, rules, output, symbols = model["name"], model["rules"], model["output"], model["symbols"]
            if model["error"]:
                raise ModelError(model["error"])
        wanted = sorted(set(symbols) | {"SPY"} | (managed & set(held)))
        trades = client.latest_trades(wanted)
        if "SPY" not in trades:
            raise Refused("Alpaca returned no current prices")
        day = lambda t: datetime.fromisoformat(t["t"][:19] + "+00:00").astimezone(NY)
        session = day(trades["SPY"]).date().isoformat()
        prices = {s: float(t["p"]) for s, t in trades.items()
                  if day(t).date().isoformat() == session and t["p"] > 0}
        if not flat:
            self._fresh(symbols, session)
            current = {s: p for s, p in prices.items() if s in symbols}
            answer, printed = models.run(
                model, self.store.path, session, self._now().isoformat(), current, self.model_folder,
                intraday=self._intraday(symbols, session, current) if model["intraday"] else None)
            values = answer["values"]
            able = [s for s in symbols if s in prices or s in values]
            weights = {s: float(w) for s, w in positions(values, output, able, trading(rules)).items()
                       if abs(w) > 1e-9}
            # a weights model has already chosen; a missing score could have been the best one
            missing = [s for s in symbols if s not in prices and
                       (output != "weights" or weights.get(s) or s in held)]
            if missing:
                notes.append(f"No trade yet today, so no price: {', '.join(missing)}")
            newest = day(trades["SPY"])
            late = [s for s in weights if s in prices and newest - day(trades[s]) > timedelta(minutes=15)]
            if late:
                notes.append("Last trade on the free feed is over 15 minutes older than SPY's: "
                             + ", ".join(sorted(late)))
        budget = rules["budget"]
        equity = number(client.account()["equity"])
        if not flat and budget > equity:
            notes.append(f"The budget is larger than the account, so ${equity:,.0f} is used.")
            budget = equity
        result = plan(weights, prices, budget, held, managed, self._shortable)
        capped = [s for s, w in weights.items() if abs(abs(w) - rules["max_weight"]) < 1e-12
                  and rules["max_weight"] < 1]
        if capped and output != "scores":
            notes.append(f"Cut to the largest allowed position: {', '.join(capped)}")
        if not flat and answer["prediction"]:       # from a notebook: show what it predicted
            output, values = answer["prediction"]["output"], answer["prediction"]["values"]
        notes += one_sided(output, values, weights)
        for row in result["rows"]:
            row["value"] = values.get(row["symbol"])
        decision = {"id": uuid.uuid4().hex[:12], "model": key, "name": name, "output": output,
                    "when": rules["when"], "session": session,
                    "made": self._now().isoformat(timespec="seconds"),
                    "rows": result["rows"], "orders": result["orders"], "held": held,
                    "notes": notes + result["notes"], "printed": printed, "sent": False,
                    "scores": sorted(values.items(), key=lambda kv: -kv[1])}
        self._decisions = {k: d for k, d in list(self._decisions.items())[-20:]}
        self._decisions[decision["id"]] = decision
        return decision

    def _fresh(self, symbols: list[str], session: str) -> None:
        """Every model must see all days up to the one before ``session``."""
        start = (datetime.fromisoformat(session) - timedelta(days=12)).date().isoformat()
        days = [d["date"] for d in self._need().calendar(start, session) if d["date"] < session]
        need = days[-1]
        behind = lambda: [s for s in symbols if self.store.last().get(s, ("",))[0] < need]
        late = behind()
        if late:
            self._update(sorted(set(late)))
            late = behind()
        if len(late) > 0.05 * len(symbols):
            raise Refused(f"no prices up to {need} for {', '.join(late[:8])}. Check the symbols "
                          "or try again in a few minutes")

    def _intraday(self, symbols: list[str], session: str, prices: dict[str, float]) -> dict:
        """Prices at 15:00 and 15:30 on the last 45 days. Today's 15:30 is the current price."""
        client = self._need()
        start = (datetime.fromisoformat(session) - timedelta(days=80)).date().isoformat()
        days = [d["date"] for d in client.calendar(start, session) if d["date"] <= session][-45:]
        delayed = self._now() - timedelta(minutes=16)            # free plans lag 15 minutes

        def afternoon(day):                     # asking for whole days would be ten times slower
            at = datetime.fromisoformat(f"{day}T15:00").replace(tzinfo=NY)
            end = min(at + timedelta(minutes=30, seconds=59), delayed)
            if end <= at:
                return []
            return list(client.half_hours(symbols, at.isoformat(), end.isoformat(timespec="seconds")))

        out: dict[str, dict] = {name: {d: {} for d in days} for name in ("p15", "p1530")}
        with ThreadPoolExecutor(6) as pool:
            for day, rows in zip(days, pool.map(afternoon, days)):
                for symbol, stamp, price in rows:
                    at = datetime.fromisoformat(stamp[:19] + "+00:00").astimezone(NY)
                    name = {(15, 0): "p15", (15, 30): "p1530"}.get((at.hour, at.minute))
                    if name:
                        out[name][day][symbol] = price
        out["p1530"][session] = dict(prices)
        return out

    def _shortable(self, symbol: str) -> bool:
        key = (symbol, self._now().date().isoformat())
        if key not in self._assets:
            try:
                asset = self._need().asset(symbol)
                self._assets[key] = bool(asset.get("shortable") and asset.get("easy_to_borrow"))
            except AlpacaError as error:
                if error.status != 404:
                    raise
                self._assets[key] = False
        return self._assets[key]

    # ------------------------------------------------------------ send

    def send(self, decision_id: str, by: str = "you") -> dict:
        """Send a previewed decision to the paper account, once."""
        if not self._busy.acquire(blocking=False):
            raise Refused("another task is still running")
        try:
            return self._send(decision_id, by)
        finally:
            self._busy.release()

    def _minutes_left(self, clock: dict) -> float:
        return (datetime.fromisoformat(clock["next_close"]) - self._now()).total_seconds() / 60

    def _send(self, decision_id: str, by: str) -> dict:
        client = self._need()
        decision = self._decisions.get(decision_id)
        if decision is None:
            raise Refused("this preview is gone. Preview the trades again")
        if decision["sent"]:
            raise Refused("these orders were already sent")
        if not decision["orders"]:
            raise Refused("there is nothing to trade")
        age = self._now() - datetime.fromisoformat(decision["made"])
        if age > timedelta(minutes=DECISION_MINUTES):
            raise Refused("this preview is over 10 minutes old. Preview the trades again")
        clock = client.clock()
        if not clock["is_open"]:
            raise Refused("the US market is closed, so no orders were sent")
        if decision["session"] != self._now().date().isoformat():
            raise Refused("the prices are from an earlier day. Preview the trades again")
        at_close = decision["when"] == "close"
        if at_close and self._minutes_left(clock) <= CLOSE_CUTOFF:
            raise Refused("Alpaca takes no closing-auction orders in the last 10 minutes")
        touched = {o["symbol"] for o in decision["orders"]}
        waiting = sorted({o["symbol"] for o in client.orders("open")} & touched)
        if waiting:
            raise Refused(f"orders are still open for {', '.join(waiting[:8])}. "
                          "Cancel them or wait until they fill")
        held = {p["symbol"]: signed(p) for p in client.positions()}
        if any(abs(held.get(s, 0) - decision["held"].get(s, 0)) > 1e-9 for s in touched):
            raise Refused("your positions changed since the preview. Preview the trades again")

        # from here on orders go out, so this decision can never be used again
        decision["sent"] = True
        with self._guard:
            self.state["managed"] = sorted(set(self.state["managed"]) | touched)
            self._save()
        results, failed = [], set()
        for i, order in enumerate(decision["orders"]):
            result = {**order, "ok": False, "message": ""}
            results.append(result)
            symbol = order["symbol"]
            if order["kind"] == "reopen" and (symbol in failed or not self._flat(symbol)):
                result["message"] = "not sent: the old position had not closed yet"
                continue
            # the auction takes whole shares only; closing before a flip must fill right away
            auction = at_close and order["kind"] != "close" and order["qty"] == int(order["qty"])
            try:
                answer = client.submit(symbol, order["side"], order["qty"], "cls" if auction else "day",
                                       f"dash-{decision_id}-{i}")
                result.update(ok=answer["status"] != "rejected", message=answer["status"])
            except AlpacaError as error:
                result["message"] = str(error)
            if not result["ok"]:
                failed.add(symbol)
        good = sum(r["ok"] for r in results)
        self._record({"model": decision["name"], "by": by, "sent": good, "failed": len(results) - good,
                      "decision": decision_id, "scores": decision["scores"], "orders": results})
        return {"results": results, "sent": good, "failed": len(results) - good}

    def _flat(self, symbol: str, tries: int = 20) -> bool:
        for _ in range(tries):
            if all(p["symbol"] != symbol for p in self._need().positions()):
                return True
            self._wait(1)
        return False

    def cancel_open(self) -> int:
        """Cancel this dashboard's open orders. Others are left alone."""
        client = self._need()
        mine = [o for o in client.orders("open") if self._ours(o)]
        for order in mine:
            try:
                client.cancel_order(order["id"])
            except AlpacaError as error:
                if error.status not in (404, 422):       # filled or cancelled in the meantime
                    raise
        return len(mine)

    # ------------------------------------------------------------ automatic trading

    def set_auto(self, on: bool, key: str | None = None, minutes: int | None = None) -> dict:
        auto = dict(self.state["auto"])
        if on:
            self._need()
            model = self._model(key or "")
            if model["error"]:
                raise Refused(model["error"])
            minutes = int(minutes if minutes is not None else auto["minutes"])
            if not 15 <= minutes <= 380:
                raise Refused("choose 15 to 380 minutes before the close")
            auto.update(model=key, minutes=minutes)
        auto["on"] = bool(on)
        with self._guard:
            self.state["auto"] = auto
            self._save()
        return auto

    def auto_step(self) -> str | None:
        """Called every few seconds. Trades at most once a day, in a 5-minute window."""
        auto = self.state["auto"]
        today = self._now().date().isoformat()
        if not auto["on"] or self.client is None or auto["last"] == today \
                or self._busy.locked():
            return None
        clock = self.client.clock()
        left = self._minutes_left(clock)
        if not clock["is_open"] or not auto["minutes"] - 5 <= left <= auto["minutes"]:
            return None
        with self._guard:                       # before trying, so a crash cannot trade twice
            self.state["auto"] = {**self.state["auto"], "last": today}
            self._save()
        try:
            decision = self.decide(auto["model"])
            if not self.state["auto"]["on"]:    # switched off while the model was running
                return None
            if decision["orders"]:
                self.send(decision["id"], by="automatic")
                return "sent"
            self._record({"model": decision["name"], "by": "automatic", "sent": 0, "failed": 0,
                          "orders": [], "message": "nothing to change"})
            return "nothing"
        except Exception as error:
            self._record({"model": auto["model"], "by": "automatic", "sent": 0, "failed": 0,
                          "orders": [], "message": f"no trades: {error}"})
            return "failed"

    def auto_loop(self) -> None:
        while True:
            try:
                self.auto_step()
            except Exception as error:          # Alpaca unreachable: try again shortly
                print(f"automatic trading: {error}", flush=True)
            time.sleep(15)

"""From a model file to paper orders, against a simulated Alpaca."""

import json
import stat
import subprocess
import threading
import urllib.error
import urllib.request
from datetime import datetime, timedelta

import pandas as pd
import pytest

from dashboard import alpaca, app, models
from dashboard.alpaca import AlpacaError
from dashboard.decide import clean_rules, plan, target_weights
from dashboard.prices import NY
from dashboard.trader import FLAT, Refused, Trader
from tests.fake_alpaca import FakeAlpaca

NAMES = ["SPY", "AAA", "BBB", "CCC", "DDD"]
MODEL = """
NAME = "Test"
SYMBOLS = "SPY AAA BBB CCC DDD"
def predict(data):
    print("rows", len(data.close))
    return {scores}
"""


@pytest.fixture
def world(tmp_path, monkeypatch):
    for name in ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)

    class World:
        now = datetime(2026, 12, 30, 15, 32, tzinfo=NY)

        def model(self, scores, name="test", extra=""):
            (tmp_path / "models" / f"{name}.py").write_text(MODEL.replace("{scores}", repr(scores)) + extra)

        def go(self, **rules):
            if rules:
                self.trader.set_rules("test", {"count": 2, "max_weight": 0.5, **rules})
            return self.trader.decide("test")

        def move(self, **delta):
            self.now += timedelta(**delta)
            self.fake.now = self.now

    w = World()
    days = [str(d.date()) for d in pd.bdate_range(end="2026-12-29", periods=300)]
    w.fake = FakeAlpaca(w.now, {s: [100.0 + i] * 300 for i, s in enumerate(NAMES)}, days)
    (tmp_path / "models").mkdir()
    w.trader = Trader(tmp_path / "state", NAMES, connect=w.fake.client, now=lambda: w.now,
                      model_folder=tmp_path / "models", wait=lambda s: None)
    w.trader.connect("PKTEST", "s")
    w.folder = tmp_path
    w.model({"AAA": 3.0, "BBB": 2.0, "CCC": 1.0, "DDD": -1.0})
    w.trader.set_rules("test", {"count": 2, "max_weight": 0.5})
    return w


# ---------------------------------------------------------------- arithmetic

def test_scores_become_weights():
    scores = {"A": 3.0, "B": 2.0, "C": -1.0, "D": -4.0}
    weigh = lambda **r: target_weights(scores, "scores", clean_rules({"max_weight": 1, **r}))
    assert weigh(style="long_only", count=1) == {"A": 1.0}
    assert weigh(style="long_only", count=4) == {"A": 0.25, "B": 0.25}       # the rest stays cash
    assert weigh(style="long_short", count=1) == {"A": 0.5, "D": -0.5}
    assert weigh(style="long_only", count=2, buy_above=2.5) == {"A": 0.5}
    w = weigh(style="proportional")
    assert sum(w.values()) == pytest.approx(0) and sum(map(abs, w.values())) == pytest.approx(1)


def test_weights_never_exceed_the_budget_or_the_cap():
    rules = clean_rules({"max_weight": 0.3})
    w = target_weights({"A": 2.0, "B": -1.0, "C": 1.0}, "weights", rules)
    assert w == {"A": 0.3, "B": -0.25, "C": 0.25}


@pytest.mark.parametrize("bad", [{"count": 0}, {"budget": 5}, {"max_weight": 2}, {"budget": "nan"},
                                 {"style": "x"}, {"when": "later"}, {"other": 1}, {"budget": None},
                                 {"buy_above": -1, "short_below": 0}])
def test_bad_rules_are_refused(bad):
    with pytest.raises(ValueError):
        clean_rules(bad)


def test_plan_uses_whole_shares_and_splits_a_flip():
    p = plan({"A": 0.5, "B": -0.5}, {"A": 30, "B": 30}, 1000, {"B": 10, "MINE": 5}, {"B"})
    assert [(o["symbol"], o["side"], o["qty"], o["kind"]) for o in p["orders"]] == [
        ("B", "sell", 10, "close"), ("A", "buy", 16, "open"), ("B", "sell", 16, "reopen")]
    assert "MINE" in p["notes"][0]


def test_plan_leaves_unpriced_and_unshortable_symbols():
    p = plan({"A": 0.5, "B": -0.5}, {"B": 10}, 1000, {"A": 7}, {"A"}, shortable=lambda s: False)
    assert p["orders"] == [] and all(r["note"] for r in p["rows"])


# ---------------------------------------------------------------- the whole path

def test_preview_then_send_then_nothing_left_to_do(world):
    d = world.go(budget=10_000)
    assert world.fake.orders == []                                   # a preview sends nothing
    assert {(o["symbol"], o["side"], o["qty"]) for o in d["orders"]} == {("AAA", "buy", 49), ("BBB", "buy", 49)}
    assert "rows 300" in d["printed"]
    result = world.trader.send(d["id"])
    assert result["sent"] == 2 and world.fake.held == {"AAA": 49, "BBB": 49}
    with pytest.raises(Refused, match="already sent"):
        world.trader.send(d["id"])
    assert world.go()["orders"] == []
    assert world.trader.history()[0]["sent"] == 2


def test_changed_scores_flip_a_position(world):
    world.trader.send(world.go(style="long_short", budget=10_000)["id"])
    assert world.fake.held["DDD"] < 0 < world.fake.held["AAA"]
    world.model({"AAA": -3.0, "DDD": 3.0})
    result = world.trader.send(world.go()["id"])
    assert result["failed"] == 0 and world.fake.held["DDD"] > 0 > world.fake.held["AAA"]
    assert "BBB" not in world.fake.held                              # no longer wanted


def test_a_flip_waits_for_the_old_position_to_close(world):
    world.trader.send(world.go(style="long_short", budget=10_000)["id"])
    world.model({"AAA": -3.0, "DDD": 3.0})
    d = world.go()
    world.fake.hold_fills = True
    result = world.trader.send(d["id"])
    assert [r["message"] for r in result["results"] if r["kind"] == "reopen"] == \
        ["not sent: the old position had not closed yet"] * 2


def test_closing_auction_orders_and_their_deadline(world):
    d = world.go(when="close")
    world.trader.send(d["id"])
    assert {o["time_in_force"] for o in world.fake.orders} == {"cls"} and not world.fake.held
    with pytest.raises(Refused, match="still open"):                 # a second run cannot double up
        world.trader.send(world.go()["id"])
    assert world.trader.cancel_open() == 2
    world.move(minutes=19)
    with pytest.raises(Refused, match="last 10 minutes"):
        world.trader.send(world.go()["id"])


def test_sending_is_refused_when_it_would_be_wrong(world):
    d = world.go()
    world.fake.open = False
    with pytest.raises(Refused, match="closed"):
        world.trader.send(d["id"])
    world.fake.open = True
    world.fake.held["AAA"] = 5
    with pytest.raises(Refused, match="positions changed"):
        world.trader.send(d["id"])
    world.move(minutes=11)
    with pytest.raises(Refused, match="10 minutes old"):
        world.trader.send(d["id"])
    assert world.fake.orders == []


def test_other_positions_are_left_alone(world):
    world.fake.held["XYZ"], world.fake.price["XYZ"] = 5, 10.0
    world.trader.send(world.go()["id"])
    d = world.trader.decide(FLAT)
    assert {o["symbol"] for o in d["orders"]} == {"AAA", "BBB"}
    world.trader.send(d["id"])
    assert world.fake.held == {"XYZ": 5}
    assert world.trader.status()["managed"] == []                    # later purchases by hand stay yours


def test_a_lost_answer_does_not_send_twice(world):
    d = world.go()
    world.fake.lose_answer = True
    assert world.trader.send(d["id"])["sent"] == 2
    assert len(world.fake.orders) == 2


def test_the_budget_is_capped_at_the_account(world):
    d = world.go(budget=1_000_000)
    assert sum(o["value"] for o in d["orders"]) <= 100_000


def test_a_symbol_without_a_price_today_is_not_traded(world):
    world.trader.send(world.go()["id"])
    world.fake.trade_time["AAA"] = world.now - timedelta(days=1)
    d = world.go()
    assert "AAA" not in {o["symbol"] for o in d["orders"]} and "AAA" in d["notes"][0]


# ---------------------------------------------------------------- prices

def test_prices_grow_and_are_replaced_after_a_split(world):
    world.go()
    assert world.trader.store.last()["AAA"] == ("2026-12-29", 101.0)
    world.fake.days.append("2026-12-30")
    for s, c in world.fake.closes.items():
        c.append(c[-1])
    world.fake.closes["AAA"] = [c / 2 for c in world.fake.closes["AAA"]]
    world.fake.price["AAA"] /= 2
    world.now = world.fake.now = datetime(2026, 12, 31, 12, tzinfo=NY)
    world.go()
    frames = world.trader.store.frames(["AAA", "BBB"], "2026-12-31")
    assert len(frames["close"]) == 301
    assert (frames["close"]["AAA"] == 50.5).all() and (frames["close"]["BBB"] == 102).all()


def test_the_model_never_sees_todays_unfinished_bar(world):
    world.fake.days.append("2026-12-30")
    for c in world.fake.closes.values():
        c.append(999.0)
    assert "rows 300" in world.go()["printed"]
    assert world.trader.store.last()["AAA"][0] == "2026-12-29"


# ---------------------------------------------------------------- models

@pytest.mark.parametrize("text,message", [
    ("def predict(data)\n", "syntax error on line 1"),
    ("x = 1\n", "no predict"),
    ("SYMBOLS = 'SPY'\ndef predict(data):\n    return 1/0\n", "ZeroDivisionError.*line 3"),
    ("SYMBOLS = 'SPY'\ndef predict(data):\n    return {'ZZZ': 1}\n", "not in SYMBOLS: ZZZ"),
    ("SYMBOLS = 'SPY'\ndef predict(data):\n    return {'SPY': float('nan')}\n", "no numbers"),
    ("SYMBOLS = 'SPY'\ndef predict(data):\n    return 5\n", "must return"),
    ("SYMBOLS = 'SPY'\nimport os\ndef predict(data):\n    os._exit(3)\n", "without an answer"),
])
def test_a_broken_model_explains_itself_and_trades_nothing(world, text, message):
    (world.folder / "models" / "test.py").write_text(text)
    with pytest.raises(models.ModelError, match=message):
        world.trader.decide("test")
    assert world.fake.orders == []


def test_the_template_works_and_is_not_overwritten(world):
    template = models.FOLDER / "_template.py"
    (world.folder / "models" / "_template.py").write_text(template.read_text())
    slug = models.create('My "best" net', world.folder / "models")
    found = {m["id"]: m for m in world.trader.models()}
    assert slug == "my_best_net" and found[slug]["name"] == 'My "best" net' and not found[slug]["error"]
    with pytest.raises(models.ModelError, match="already exists"):
        models.create("my best net", world.folder / "models")
    with pytest.raises(models.ModelError):
        models.create("../../x", world.folder / "models") and models.create("", world.folder / "models")


def test_the_included_models_are_valid():
    found = models.find(["SPY"])
    assert {m["id"] for m in found} >= {"reversal_1530", "trend_10"} and not any(m["error"] for m in found)
    for m in found:
        clean_rules({}, m["defaults"])


# ---------------------------------------------------------------- automatic trading

def test_automatic_trading_runs_once_in_its_window(world):
    world.trader.set_auto(True, "test", 28)
    world.move(minutes=-5)
    assert world.trader.auto_step() is None                          # too early
    world.move(minutes=6)
    assert world.trader.auto_step() == "sent" and world.trader.auto_step() is None
    assert len(world.fake.orders) == 2 and world.trader.history()[0]["by"] == "automatic"


def test_automatic_trading_follows_an_early_close_and_can_be_off(world):
    world.fake.close_hour = 13
    world.now = world.fake.now = datetime(2026, 12, 30, 12, 34, tzinfo=NY)
    assert world.trader.auto_step() is None and world.fake.orders == []
    world.trader.set_auto(True, "test", 28)
    assert world.trader.auto_step() == "sent"


def test_a_failing_model_is_logged_and_not_traded(world):
    world.trader.set_auto(True, "test", 28)
    world.model({}, extra="def predict(data):\n    raise RuntimeError('no weights file')\n")
    assert world.trader.auto_step() == "failed" and world.fake.orders == []
    assert "no weights file" in world.trader.history()[0]["message"]


# ---------------------------------------------------------------- keys and the web server

def test_keys_stay_private_and_paper_only(world):
    path = world.folder / "state" / "keys.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with pytest.raises(Refused, match="live-account"):
        world.trader.connect("AKLIVE", "s")
    with pytest.raises(Refused, match="did not accept"):
        world.trader.connect("PKWRONG", "s")
    assert json.loads(path.read_text())["key"] == "PKTEST"           # a failed try changes nothing
    ignored = subprocess.run(["git", "check-ignore", "data/trading/keys.json"], cwd=models.ROOT,
                             capture_output=True)
    assert ignored.returncode == 0
    code = "".join(p.read_text() for p in (models.ROOT / "dashboard").glob("*.py"))
    assert "//api.alpaca" not in code


def test_orders_are_not_repeated_after_a_server_error():
    calls = []

    def send(method, url, headers, body):
        calls.append(method)
        return (500, b"{}") if method == "POST" else (404, b"{}")

    with pytest.raises(AlpacaError):
        alpaca.Alpaca("PK", "s", send=send, wait=lambda s: None).submit("SPY", "buy", 1, "day", "x")
    assert calls.count("POST") == 1


def test_the_server_needs_the_page_token_to_change_anything(world):
    server = app.serve(None, 0, world.trader)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(path, body, token):
        request = urllib.request.Request(url + path, json.dumps(body).encode(), {"X-Token": token})
        try:
            with opener.open(request, timeout=60) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as error:
            return error.code, json.load(error)

    page = opener.open(url, timeout=10).read().decode()
    token = page.split('name="token" content="')[1].split('"')[0]
    assert post("/api/trade/decide", {"model": "test"}, "wrong")[0] == 403
    status, decision = post("/api/trade/decide", {"model": "test"}, token)
    assert status == 200 and decision["orders"]
    assert post("/api/trade/send", {"decision": decision["id"]}, token)[1]["failed"] == 0
    assert post("/api/trade/send", {"decision": decision["id"]}, token)[0] == 400
    for path in ("status", "models", "equity", "history", "prices"):
        body = opener.open(f"{url}/api/trade/{path}", timeout=10).read().decode()
        assert json.loads(body) and "PKTEST" not in body
    with pytest.raises(urllib.error.HTTPError) as error:             # no backtest prices yet
        opener.open(url + "/api/overview", timeout=10)
    assert error.value.code == 409
    server.shutdown()


# ---------------------------------------------------------------- model test results

def test_results_list_failures_and_report_bad_lines(tmp_path):
    from dashboard import model_tests

    (tmp_path / "gru.py").write_text("")
    good = {"id": "1", "name": "GRU", "tested_on": "2027-01-02", "passed": False,
            "stats": {"sharpe": 0.1, "annual": None}, "model_file": "gru.py",
            "growth": [["2026-01-02", 1.0]], "versus_reversal": [-0.2, 0.3]}
    lines = [json.dumps(good), "{oops", json.dumps({"id": "2"}),
             json.dumps({**good, "id": "3", "stats": {"sharpe": float("nan")}}),
             json.dumps({**good, "id": "4", "passed": True, "model_file": "../../gone.py"})]
    file = tmp_path / "results.jsonl"
    file.write_text("\n".join(lines))
    found = model_tests.read(file, tmp_path)
    assert [r["id"] for r in found["results"]] == ["4", "1"] and len(found["problems"]) == 3
    assert [r["connected"] for r in found["results"]] == [None, "gru"]
    assert model_tests.latest(file, tmp_path) == {"gru.py": {"passed": False, "tested_on": "2027-01-02"}}
    assert model_tests.read(tmp_path / "none")["results"] == []

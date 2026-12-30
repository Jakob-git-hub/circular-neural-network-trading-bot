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
from dashboard.decide import clean_rules, plan, trading
from dashboard.positions import positions
from dashboard.prices import NY
from dashboard.trader import FLAT, Refused, Trader
from tests.fake_alpaca import FakeAlpaca

NAMES = ["SPY", "EEM", "GLD", "QQQ", "TLT"]
MODEL = """
NAME = "Test"
SYMBOLS = "SPY EEM GLD QQQ TLT"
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
    w.model({"EEM": 3.0, "GLD": 2.0, "QQQ": 1.0, "TLT": -1.0})
    w.trader.set_rules("test", {"count": 2, "max_weight": 0.5})
    return w


# ---------------------------------------------------------------- arithmetic

def target_weights(values, output, rules):
    return {s: w for s, w in positions(values, output, settings=trading(rules)).items() if w}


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
    assert {(o["symbol"], o["side"], o["qty"]) for o in d["orders"]} == {("EEM", "buy", 49), ("GLD", "buy", 49)}
    assert "rows 300" in d["printed"]
    result = world.trader.send(d["id"])
    assert result["sent"] == 2 and world.fake.held == {"EEM": 49, "GLD": 49}
    with pytest.raises(Refused, match="already sent"):
        world.trader.send(d["id"])
    assert world.go()["orders"] == []
    assert world.trader.history()[0]["sent"] == 2


def test_changed_scores_flip_a_position(world):
    world.trader.send(world.go(style="long_short", budget=10_000)["id"])
    assert world.fake.held["TLT"] < 0 < world.fake.held["EEM"]
    world.model({"EEM": -3.0, "TLT": 3.0})
    result = world.trader.send(world.go()["id"])
    assert result["failed"] == 0 and world.fake.held["TLT"] > 0 > world.fake.held["EEM"]
    assert "GLD" not in world.fake.held                              # no longer wanted


def test_a_flip_waits_for_the_old_position_to_close(world):
    world.trader.send(world.go(style="long_short", budget=10_000)["id"])
    world.model({"EEM": -3.0, "TLT": 3.0})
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
    world.fake.held["EEM"] = 5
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
    assert {o["symbol"] for o in d["orders"]} == {"EEM", "GLD"}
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
    world.fake.trade_time["EEM"] = world.now - timedelta(days=1)
    d = world.go()
    assert "EEM" not in {o["symbol"] for o in d["orders"]} and "EEM" in d["notes"][0]


# ---------------------------------------------------------------- prices

def test_prices_grow_and_are_replaced_after_a_split(world):
    world.go()
    assert world.trader.store.last()["EEM"] == ("2026-12-29", 101.0)
    world.fake.days.append("2026-12-30")
    for s, c in world.fake.closes.items():
        c.append(c[-1])
    world.fake.closes["EEM"] = [c / 2 for c in world.fake.closes["EEM"]]
    world.fake.price["EEM"] /= 2
    world.now = world.fake.now = datetime(2026, 12, 31, 12, tzinfo=NY)
    world.go()
    frames = world.trader.store.frames(["EEM", "GLD"], "2026-12-31")
    assert len(frames["close"]) == 301
    assert (frames["close"]["EEM"] == 50.5).all() and (frames["close"]["GLD"] == 102).all()


def test_the_model_never_sees_todays_unfinished_bar(world):
    world.fake.days.append("2026-12-30")
    for c in world.fake.closes.values():
        c.append(999.0)
    assert "rows 300" in world.go()["printed"]
    assert world.trader.store.last()["EEM"][0] == "2026-12-29"


# ---------------------------------------------------------------- models

@pytest.mark.parametrize("text,message", [
    ("def predict(data)\n", "syntax error on line 1"),
    ("x = 1\n", "no predict"),
    ("SYMBOLS = 'SPY'\ndef predict(data):\n    return 1/0\n", "ZeroDivisionError.*line 3"),
    ("SYMBOLS = 'SPY'\ndef predict(data):\n    return {'ZZZ': 1}\n", "not in SYMBOLS: ZZZ"),
    ("SYMBOLS = 'SPY'\ndef predict(data):\n    return {'SPY': float('nan')}\n", "no predictions"),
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
        clean_rules({}, m["defaults"], m["output"])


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


# ---------------------------------------------------------------- the notebook lab

def notebook(world, source):
    from dashboard import lab
    folder = world.folder / "notebooks"
    folder.mkdir(exist_ok=True)
    (folder / "_start.ipynb").write_text((lab.NOTEBOOKS / "_start.ipynb").read_text())
    (folder / "late_reversal.ipynb").unlink(missing_ok=True)
    file = lab.create('Late "reversal"', folder)
    if source is not None:
        book = json.loads((folder / file).read_text())
        for cell in book["cells"]:
            if cell["cell_type"] == "code" and cell["source"].startswith(lab.MARK):
                cell["source"] = source
        (folder / file).write_text(json.dumps(book))
    return lab.export(file, NAMES, folder, world.folder / "models")


def test_the_starter_notebook_becomes_a_tradeable_model(world):
    assert notebook(world, None) == "late_reversal"
    book = (world.folder / "notebooks" / "late_reversal.ipynb").read_text()
    assert "My model" not in book
    world.fake.price["EEM"] = 90.0
    d = world.trader.decide("late_reversal")
    assert d["name"] == 'Late "reversal"' and d["when"] == "close" and d["orders"]
    # the notebook only says up or down; the trader gave each of the 5 ETFs a fifth
    assert d["output"] == "up_down" and dict(d["scores"]) == {n: 1.0 if n == "EEM" else -1.0 for n in NAMES}
    weights = {r["symbol"]: r["weight"] for r in d["rows"]}
    assert weights == {n: pytest.approx(0.2 if n == "EEM" else -0.2) for n in NAMES}


def test_a_trained_notebook_model_is_fitted_once_and_sees_1500_prices(world):
    source = ("# MODEL\nclass Kept:\n    pass\nclass Model:\n    def fit(self, data):\n"
              "        self.n, self.kept = len(data.close), Kept()\n"
              "    def predict(self, data):\n        p = data.intraday['p15'], data.intraday['p1530']\n"
              "        print('n', self.n, p[0].shape, float(p[0]['EEM'].iloc[-2]), float(p[1]['EEM'].iloc[-1]))\n"
              "        return data.price\n")

    notebook(world, source)
    path = world.folder / "models" / "late_reversal.py"
    path.write_text(path.read_text().replace("live(Model, data, __file__)",
                                             f"live(Model, data, __file__, __import__('pathlib').Path({str(world.folder / 'fitted')!r}))"))
    first, second = (world.trader.decide("late_reversal")["printed"] for _ in range(2))
    assert "training" in first and "training" not in second
    assert "n 300 (45, 5) 55.0 101.0" in first and "n 300" in second


def keeping_fitted(world, source):
    """A notebook model that keeps its training next to the test's other files."""
    notebook(world, source)
    path = world.folder / "models" / "late_reversal.py"
    path.write_text(path.read_text().replace("live(Model, data, __file__)",
        f"live(Model, data, __file__, __import__('pathlib').Path({str(world.folder / 'fitted')!r}))"))


def test_a_model_that_cannot_be_saved_still_trades(world):
    keeping_fitted(world, "# MODEL\nclass Model:\n    def fit(self, data):\n"
                   "        self.rule = lambda price: price\n"
                   "    def predict(self, data):\n        return self.rule(data.price)\n")
    for _ in range(2):
        d = world.trader.decide("late_reversal")
        assert d["orders"] and "could not be saved" in d["printed"]


def test_a_saved_training_that_cannot_be_loaded_is_redone(world):
    keeping_fitted(world, "# MODEL\nclass Model:\n    def fit(self, data):\n        self.n = 1\n"
                   "    def predict(self, data):\n        return data.price * self.n\n")
    world.trader.decide("late_reversal")
    (world.folder / "fitted" / "late_reversal.pickle").write_bytes(b"damaged")
    d = world.trader.decide("late_reversal")
    assert d["orders"] and "could not be loaded" in d["printed"] and "training" in d["printed"]


def test_a_keras_model_with_its_own_layer_is_trained_once(world):
    pytest.importorskip("tensorflow")
    keeping_fitted(world, """# MODEL
import pandas as pd
import tensorflow as tf
from trading_lab import rolling_dataset, latest_windows


class Ring(tf.keras.layers.Layer):
    def call(self, x):
        return tf.reduce_mean(x, axis=1)


class Model:
    def fit(self, data):
        self.net = tf.keras.Sequential([tf.keras.Input((20, 1)), Ring(), tf.keras.layers.Dense(1)])
        self.net.compile("adam", "mse")
        self.net.fit(rolling_dataset(data), epochs=1, verbose=0)

    def predict(self, data):
        tickers, x = latest_windows(data)
        return pd.Series(self.net.predict(x, verbose=0)[:, 0], tickers)
""")
    first, second = (world.trader.decide("late_reversal")["printed"] for _ in range(2))
    assert "training" in first and "training" not in second and "could not" not in second


def test_only_a_model_that_trains_gets_the_long_time_limit(world):
    from dashboard import models
    for source, trains in (("    def fit(self, data):\n        pass\n", True), ("", False)):
        keeping_fitted(world, "# MODEL\nclass Model:\n" + source +
                       "    def predict(self, data):\n        return data.price\n")
        assert models.read(world.folder / "models" / "late_reversal.py", NAMES)["trains"] is trains


@pytest.mark.parametrize("source,message", [
    ("x = 1", "exactly one cell"), ("# MODEL\nclass Model\n", "syntax error"),
    ("# MODEL\nclass Net:\n    pass\n", "class called Model"),
    ("# MODEL\nclass Model:\n    def predict(self, part):\n        return 1\n", "so far"),
    ("# MODEL\nclass Model:\n    output = 'updown'\n    def predict(self, data):\n        return 1\n", "must be one of"),
])
def test_an_unusable_notebook_says_why(world, source, message):
    from dashboard import lab
    with pytest.raises(lab.LabError, match=message):
        notebook(world, source)
    assert not (world.folder / "models" / "late_reversal.py").exists()


def test_export_never_replaces_a_hand_written_model(world):
    from dashboard import lab
    path = world.folder / "models" / "late_reversal.py"
    path.write_text("mine = 1\n")
    with pytest.raises(lab.LabError, match="left as it is"):
        notebook(world, None)
    assert path.read_text() == "mine = 1\n"


def test_a_web_page_as_an_answer_is_not_shown_to_the_user():
    page = b"<html> <head><title>401 Authorization Required</title></head></html>"
    for status, words in ((401, "did not accept your key"), (403, "error 403")):
        client = alpaca.Alpaca("PKTEST", "s", send=lambda *a: (status, page), wait=lambda s: None)
        with pytest.raises(AlpacaError) as error:
            client.latest_trades(["SPY"])
        assert words in str(error.value) and "<" not in str(error.value)


# ---------------------------------------------------------------- kinds of prediction

def predicting(world, output, values):
    world.model({}, extra=f"OUTPUT = {output!r}\ndef predict(data):\n    return {values!r}\n")
    world.trader.state["rules"].clear()


def test_an_up_down_model_is_traded_by_the_built_in_trader(world):
    predicting(world, "up_down", {"EEM": "up", "GLD": "down"})
    d = world.trader.decide("test")
    assert {r["symbol"]: r["weight"] for r in d["rows"] if r["weight"]} == {"EEM": 0.2, "GLD": -0.2}
    assert {o["symbol"]: o["side"] for o in d["orders"]} == {"EEM": "buy", "GLD": "sell"}
    world.trader.set_rules("test", {"falls": "cash"})
    d = world.trader.decide("test")
    assert [o["symbol"] for o in d["orders"]] == ["EEM"] and any("only buys" in n for n in d["notes"])


def test_rules_of_another_kind_of_prediction_are_dropped(world):
    world.trader.set_rules("test", {"buy_above": 0.0, "budget": 20000})
    world.model({}, extra="OUTPUT = 'probability'\ndef predict(data):\n    return {'EEM': 0.6, 'GLD': 0.45}\n")
    model = [m for m in world.trader.models() if m["id"] == "test"][0]
    assert not model["error"] and model["rules"]["buy_above"] == 0.5
    d = world.trader.decide("test")
    assert {r["symbol"]: round(r["weight"], 3) for r in d["rows"]} == {"EEM": 0.25, "GLD": -0.25}
    assert any("largest allowed position" in n for n in d["notes"])


def test_an_unclear_prediction_is_explained_and_not_traded(world):
    predicting(world, "up_down", {"EEM": 1, "GLD": 0})
    with pytest.raises(models.ModelError, match="could mean"):
        world.trader.decide("test")
    assert world.fake.orders == []


def test_nothing_strong_enough_means_cash(world):
    predicting(world, "expected_return", {"EEM": 0.0001, "GLD": 0.0})
    d = world.trader.decide("test")
    assert d["orders"] == [] and any("hold cash" in n for n in d["notes"])

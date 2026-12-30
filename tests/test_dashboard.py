"""The dashboard on made-up prices, without the network."""

import json
import threading
import urllib.request

import numpy as np
import pandas as pd
import pytest

from dashboard import app, engine


@pytest.fixture(scope="module")
def market():
    rng = np.random.default_rng(0)
    index = pd.bdate_range("2019-01-01", periods=800)
    names = ["SPY", "IEF", "GLD", "QQQ", "EEM"]
    close = pd.DataFrame(100 * np.exp(rng.normal(3e-4, 0.01, (800, 5)).cumsum(0)), index, names)
    return engine.Market(close, close * 1.001, close * 0 + 1e6, pd.Series(2.0, index),
                         pd.Series(20.0, index), core=names)


def test_costs_only_lower_returns(market):
    for key in engine.STRATEGIES:
        free = market.net(key, 0, "2020-01-01", "2099-01-01")
        paid = market.net(key, 10, "2020-01-01", "2099-01-01")
        assert (paid <= free + 1e-15).all() and paid.sum() < free.sum(), key


def test_every_page_is_json_and_bad_input_is_refused(market):
    query = {"cost": ["1"], "start": ["2020-01-01"]}
    for path in ("/api/overview", "/api/paper", "/api/notes", "/api/tests"):
        status, _, body = app.respond(market, path, query)
        assert status == 200 and json.loads(body), path
    status, _, body = app.respond(market, "/api/strategy", query | {"id": ["rev_open"]})
    assert status == 200 and json.loads(body)["positions"]
    for bad in ({"id": ["nope"]}, {"cost": ["-1"]}, {"start": ["soon"]}):
        assert app.respond(market, "/api/strategy", query | {"id": ["hold"]} | bad)[0] == 400
    assert app.respond(market, "/api/../secret", {})[0] == 404


def test_server_answers_this_computer_only(market):
    server = app.serve(market, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    assert b"Strategy dashboard" in opener.open(url, timeout=10).read()
    with pytest.raises(urllib.error.HTTPError):
        opener.open(urllib.request.Request(url, headers={"Host": "evil.example"}), timeout=10)
    server.shutdown()
    assert server.server_address[0] == "127.0.0.1"

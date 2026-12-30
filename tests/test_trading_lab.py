"""The lab: inputs known at 15:30, no overlap between years, every kind of model."""

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest
import torch

import trading_lab
from trading_lab import FOLDS, Lab, data as store, models, split
from trading_lab.models import SEQ


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """Random prices for 45 ETFs and 5 stocks, stored as a download would be."""
    folder = tmp_path_factory.mktemp("lab")
    (folder / "afternoon").mkdir()
    rng = np.random.default_rng(0)
    names = ["SPY"] + [t for t in store.etf_candidates() if t != "SPY"][:44] + store.STOCKS[:5]
    dates = pd.bdate_range(store.START, store.END)
    shape = (len(dates), len(names))
    close = 100 * np.exp(rng.normal(0, 0.01, shape).cumsum(0))
    frame = lambda v: pd.DataFrame(v, dates.strftime("%Y-%m-%d"), names).rename_axis(
        index="date", columns="ticker").stack()
    cols = {"open": close * 1.001, "high": close * 1.02, "low": close * 0.98, "close": close,
            "volume": rng.uniform(1e6, 2e6, shape)}
    daily = pd.DataFrame({k: frame(v) for k, v in cols.items()}).reset_index()
    daily.to_csv(folder / "daily_all.csv", index=False)
    raw = daily.copy()
    raw[["open", "high", "low", "close"]] *= 2                  # a later 2-for-1 split
    raw.to_csv(folder / "daily_raw.csv", index=False)
    late = pd.DataFrame({"p15": frame(close * 2), "p1530": frame(
        2 * close * (1 + rng.normal(0, 0.003, shape)))}).reset_index()
    late.to_csv(folder / "afternoon" / "2016-01.csv", index=False)
    store.prepare(folder)
    return folder


@pytest.fixture()
def lab(folder, tmp_path, monkeypatch):
    path = tmp_path / "spreads.csv"
    path.write_text("day,ticker,window,year,bp\n" + "".join(
        f"{y}-03-01,SPY,15:59,{y},0.5\n" for y in range(2016, 2027)))
    monkeypatch.setattr(store, "SPREADS", path)
    return Lab(folder, tmp_path / "results.jsonl")


def test_afternoon_prices_are_adjusted_like_the_close(lab):
    ratio = lab.data["p1530"] / lab.data["close"]
    assert ratio.stack().between(0.95, 1.05).all()


def test_inputs_ignore_the_close_and_the_future(folder):
    d = store.load(folder)
    etfs = list(d["close"].columns[:20])
    later = {k: v.copy() for k, v in d.items()}
    for k, v in later.items():
        v.iloc[(300 if k in ("high", "low", "close", "day_volume") else 301):] *= 1.07
    a, b = (store.join(store.as_transformer_data(t, etfs + ["SPY"] * ("SPY" not in etfs)),
                       store.as_transformer_data(t, ["AAPL"]))[0] for t in (d, later))
    np.testing.assert_array_equal(a[:301], b[:301])
    assert not np.array_equal(a[301], b[301])


def test_years_do_not_overlap():
    dates = pd.bdate_range("2016-01-04", "2020-12-31")
    shape = (len(dates), 4)
    fit, stop, test = split(np.ones(shape), np.ones(shape, bool), dates, 2, 2019)
    assert dates[fit[:, 0].max() + 1].year == 2017          # targets stay inside, too
    assert set(dates[stop[:, 0]].year) == {2018} and dates[stop[:, 0].max() + 1].year == 2018
    assert dates[test[:, 0].min()].year == 2019
    assert fit[:, 1].max() == 3 and stop[:, 1].max() == 1 and test[:, 1].max() == 1


@pytest.mark.parametrize("name", ["gru", "transformer", "circular"])
def test_networks_see_the_whole_window(name):
    torch.manual_seed(0)
    net = getattr(models, name)(5).eval()
    x = torch.randn(3, SEQ, 5, requires_grad=True)
    out = net(x)
    assert out.shape == (3,)
    out.sum().backward()
    assert (x.grad.abs().sum(dim=(0, 2)) > 0).all()


def test_a_perfect_rule_passes_and_noise_does_not(lab):
    close = lab.data["close"]

    class Oracle:
        def predict(self, data):
            assert data.close.index[-1] < data.session == data.intraday["p1530"].index[-1]
            return close.loc[close.index[close.index.get_loc(data.session) + 1:]].iloc[:1].T.squeeze(
                axis=1) / close.loc[data.session] if data.session < close.index[-1] else data.price

    done = []
    line = lab.test(Oracle(), "Oracle", progress=lambda a, b: done.append((a, b)))
    assert line["passed"] and line["stats"]["sharpe"] > 10 and done[-1][0] == done[-1][1]

    class Noise:
        refits = 0

        def fit(self, data):
            Noise.refits += 1
            self.rng = np.random.default_rng(0)

        def predict(self, data):
            return pd.Series(self.rng.normal(size=len(data.price)), data.price.index)

    line = lab.test(Noise(), "Noise", notes="Random.")
    assert not line["passed"] and Noise.refits == len(FOLDS)
    saved = [json.loads(s) for s in lab.results.read_text().splitlines()]
    assert [s["name"] for s in saved] == ["Oracle", "Noise"]
    assert saved[1]["notes"].startswith("Random.")


def test_the_reversal_as_a_rule_equals_the_benchmark(lab):
    class Reversal:
        def predict(self, data):
            return -(data.price / data.close.iloc[-1] - 1)

    assert np.isfinite(lab.check(Reversal()))
    view = lab._view(800)
    assert (view.close_now.index[-1], len(view.close_now)) == (view.session, 801)
    assert view.close_now.iloc[-1].dropna().equals(view.price.rename(view.session))
    line = lab.test(Reversal(), "Reversal", save=False)
    assert line["stats"] == line["benchmarks"]["Daily reversal"]
    assert line["versus_reversal"] == [0, 0] and not lab.results.exists()


def test_sklearn_network_and_custom_models_run(lab):
    from sklearn.linear_model import Ridge

    class Mine:
        def fit(self, train, stop, seed):
            self.mean = train.y.mean()

        def predict(self, part):
            return part.last()[:, 0] + self.mean

    tiny = models.Network(lambda n: torch.nn.Sequential(
        torch.nn.Flatten(), torch.nn.Linear(n * SEQ, 1)), epochs=1, per_epoch=1000)
    assert not any(models.is_rule(m) for m in (Ridge(), Mine, tiny))
    assert np.isfinite([lab.check(m) for m in (Ridge(), Mine, tiny)]).all()
    line = lab.test(Mine, "Mine")
    assert set(line["stats"]) == {"sharpe", "annual", "drawdown", "turnover"}


def test_missing_costs_are_measured_once(lab, monkeypatch, tmp_path):
    text, calls = store.SPREADS.read_text(), []
    monkeypatch.setattr(store, "SPREADS", tmp_path / "new.csv")
    monkeypatch.setattr(store, "measure_spreads",
                        lambda folder, path: (calls.append(folder), path.write_text(text)))
    assert len(lab._spreads()) == len(lab._spreads()) == 11 and calls == [lab.folder]


def test_early_closes():
    days = [dt.date(2024, 7, 3), dt.date(2024, 11, 29), dt.date(2024, 12, 24), dt.date(2018, 11, 23)]
    assert all(map(store.early_close, days))
    assert not any(map(store.early_close, [dt.date(2024, 7, 2), dt.date(2024, 11, 22),
                                           dt.date(2021, 12, 23), dt.date(2024, 11, 30)]))


def test_a_day_of_afternoon_prices_follows_pages():
    bar = lambda t, o: {"t": t, "o": o}
    pages = {None: {"bars": {"SPY": [bar("2024-07-01T19:00:00Z", 1.0)]}, "next_page_token": "x"},
             "x": {"bars": {"SPY": [bar("2024-07-01T19:30:00Z", 2.0)]}, "next_page_token": None}}
    out = store._afternoon("2024-07-01", ["SPY"],
                           lambda url: pages["x" if "page_token=x" in url else None])
    assert out.to_dict("records") == [{"ticker": "SPY", "p15": 1.0, "p1530": 2.0,
                                       "date": "2024-07-01"}]
    assert trading_lab.stats(pd.Series([-0.1, 0.0, 0.05]))["drawdown"] == -0.1


def test_https_is_verified_without_system_certificates(monkeypatch):
    import ssl

    import certificates

    empty = lambda: ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)     # as python.org's on a Mac
    monkeypatch.setattr(ssl, "create_default_context", empty)
    certificates.context.cache_clear()
    made = certificates.context()
    certificates.context.cache_clear()
    assert made.verify_mode == ssl.CERT_REQUIRED and made.check_hostname
    assert empty().cert_store_stats()["x509_ca"] == 0 < made.cert_store_stats()["x509_ca"]


def test_dropped_connections_are_retried_but_bad_certificates_are_not(monkeypatch):
    import io
    import ssl
    import urllib.error

    import alpaca_spreads

    monkeypatch.setattr(alpaca_spreads.time, "sleep", lambda s: None)
    answers = [urllib.error.URLError("reset"), TimeoutError(), io.BytesIO(b'{"ok": 1}')]

    def urlopen(*args, **kwargs):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(alpaca_spreads.urllib.request, "urlopen", urlopen)
    assert alpaca_spreads.get_json(alpaca_spreads.BASE + "/x") == {"ok": 1}
    answers[:] = [urllib.error.URLError(ssl.SSLCertVerificationError("no issuer")), None]
    with pytest.raises(urllib.error.URLError):
        alpaca_spreads.get_json(alpaca_spreads.BASE + "/x")
    assert len(answers) == 1


def test_rolling_windows_hold_past_moves_and_the_next_one(lab, capsys):
    from trading_lab import latest_windows, rolling_windows

    close = pd.DataFrame({"A": [1, 2, 3, 6, 12.0], "B": [1, 1, np.nan, 1, 1.0]})
    x, y = rolling_windows(close, days=2)
    np.testing.assert_allclose(x[..., 0], [[1, 0.5], [0.5, 1]])       # B has a gap
    np.testing.assert_allclose(y, [1, 1])

    lab_x, _ = rolling_windows(lab.data)
    early = lab.data["close"].loc[:"2018-12-31"]
    assert lab_x.shape == ((len(early) - 21) * early.shape[1], 20, 1)
    assert "2018-12-31" in capsys.readouterr().out

    view = lab._view(800)
    tickers, x = latest_windows(view)
    assert x.shape == (len(tickers), 20, 1)
    now = view.price / view.close.iloc[-1] - 1
    np.testing.assert_allclose(x[:, -1, 0], now[tickers], rtol=1e-3, atol=1e-6)


def test_tensorflow_datasets(lab, tmp_path):
    tf = pytest.importorskip("tensorflow")
    from trading_lab import latest_windows, rolling_dataset

    view = lab._view(300)
    path = str(tmp_path / "windows")
    rolling_dataset(view, shuffle=False).save(path)
    x, y = next(iter(tf.data.Dataset.load(path)))
    assert x.shape == (512, 20, 1) and y.shape == (512,)

    train, stop = lab.parts()
    assert max(lab.dates[p.pairs[:, 0].max()].year for p in (train, stop)) == 2018
    made = stop.dataset(batch=100, shuffle=False)
    x, y = next(iter(made))
    np.testing.assert_array_equal(x, stop.windows(np.arange(100)))
    np.testing.assert_allclose(y, stop.y[:100])
    assert int(made.cardinality()) == -(-len(stop) // 100)

    class Keras:
        def fit(self, data):
            self.net = tf.keras.Sequential([tf.keras.layers.LSTM(2), tf.keras.layers.Dense(1)])
            self.net.compile("adam", "mse")
            self.net.fit(rolling_dataset(data).take(3), verbose=0)

        def predict(self, data):
            tickers, x = latest_windows(data)
            return pd.Series(self.net.predict_on_batch(x)[:, 0], tickers)

    assert np.isfinite(lab.check(Keras()))


def test_the_built_in_trader_acts_on_every_kind_of_prediction(lab, capsys):
    from dashboard.positions import positions

    class Rule:
        def __init__(self, output, make, **settings):
            self.output, self.make = output, make
            if settings:
                self.settings = settings

        def predict(self, data):
            return self.make((data.price / data.close.iloc[-1] - 1).dropna())

    made = {o: lab.test(Rule(o, f, **k), o, save=False, show=False) for o, f, k in (
        ("up_down", lambda m: m < 0, {}),
        ("probability", lambda m: (0.5 - m).clip(0, 1), {}),
        ("expected_return", lambda m: -m / 10, {"falls": "cash"}),
        ("weights", lambda m: (-m).clip(-0.02, 0.02), {}))}
    assert {k: v["output"] for k, v in made.items()} == {k: k for k in made}
    assert made["expected_return"]["settings"]["falls"] == "cash"
    assert len({v["stats"]["sharpe"] for v in made.values()}) == 4
    json.dumps(made, allow_nan=False)

    # one day by hand: the same trader, on the day's 30 tradable ETFs
    days, etfs = lab.dates[[900]], lab.tickers[:lab.n_etf]
    mask = store.universe(lab.data)[etfs] & lab.valid[:, :lab.n_etf]
    calls = np.full((len(lab.dates), lab.n_etf), -1.0)
    calls[:, ::2] = 1
    w = lab._weights(calls, days, mask, "up_down", None).iloc[0]
    names = list(mask.columns[mask.iloc[900]])
    assert len(names) == 30 and w[w != 0].abs().round(9).eq(round(1 / 30, 9)).all()
    pd.testing.assert_series_equal(w[names], positions(pd.Series(calls[900], etfs), "up_down", names),
                                   check_names=False)

    lab.check(Rule("up_down", lambda m: m < 0))
    assert "right up/down calls" in capsys.readouterr().out
    with pytest.raises(ValueError, match="could mean"):
        lab.check(Rule("up_down", lambda m: m * 0))
    with pytest.raises(ValueError, match="unknown setting"):
        lab.test(Rule("up_down", lambda m: m < 0, fall="cash"), "typo")


def test_a_trained_model_can_call_up_or_down(lab):
    class Mine:
        output = "up_down"

        def fit(self, train, stop, seed):
            self.flip = -1 if seed == 2 else 1             # two of three seeds agree

        def predict(self, part):
            return np.where(part.last()[:, 0] < 0, 1, -1) * self.flip

    class Same(Mine):
        def fit(self, train, stop, seed):
            self.flip = 1

    a, b = (lab.test(m, "Mine", save=False, show=False) for m in (Mine, Same))
    assert a["output"] == "up_down" and a["stats"] == b["stats"]

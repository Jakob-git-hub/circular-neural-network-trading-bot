"""The built-in trader: every kind of prediction, and clear errors for wrong ones."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from dashboard.models import ROOT
from dashboard.positions import OUTPUTS, positions, read

sys.path.insert(0, str(ROOT / "scripts"))


def weigh(prediction, output, **settings):
    w = positions(prediction, output, settings=settings)
    return {k: round(float(v), 6) for k, v in w.items() if v}


def test_scores_are_the_reversal_book_of_the_standard_test():
    from fast_executable import reversal_book

    rng = np.random.default_rng(0)
    scores = pd.DataFrame(rng.normal(0, 0.01, (300, 30))).mask(rng.random((300, 30)) < 0.05)
    old = reversal_book(-scores, scores.notna())
    new = pd.DataFrame([positions(day) for _, day in scores.iterrows()])
    assert np.abs(new.to_numpy() - old.to_numpy()).max() < 1e-12


@pytest.mark.parametrize("up,down", [(True, False), ("up", "down"), ("UP", " Down "), (1, -1),
                                     (1.0, -1.0), (np.True_, np.False_)])
def test_up_and_down_get_equal_parts_and_a_missing_prediction_stays_cash(up, down):
    day = {"A": up, "B": down, "C": None, "D": float("nan"), "E": up}
    assert weigh(day, "up_down") == {"A": 0.2, "B": -0.2, "E": 0.2}
    assert weigh(day, "up_down", falls="cash") == {"A": 0.2, "E": 0.2}
    assert positions(pd.Series(day), "up_down", ["A", "B", "X", "Y"]).tolist() == [0.25, -0.25, 0, 0]


def test_all_up_is_fully_bought_and_all_down_can_be_cash():
    names = [f"T{i}" for i in range(30)]
    assert positions(pd.Series(True, names), "up_down").sum() == pytest.approx(1)
    assert positions(pd.Series(False, names), "up_down").sum() == pytest.approx(-1)
    assert not positions(pd.Series(False, names), "up_down", settings={"falls": "cash"}).any()
    assert weigh({"SPY": True}, "up_down") == {"SPY": 0.25}                 # the largest position


def test_probability_and_expected_return_size_by_strength():
    chances = {"A": 0.7, "B": 0.6, "C": 0.5, "D": 0.4}
    assert weigh(chances, "probability", max_weight=1) == {"A": 0.5, "B": 0.25, "D": -0.25}
    assert weigh(chances, "probability", max_weight=1, falls="cash", buy_above=0.65) == {"A": 1.0}
    returns = {"A": 0.003, "B": 0.0001, "C": -0.001}                        # B would not pay its costs
    assert weigh(returns, "expected_return", max_weight=1) == {"A": 0.75, "C": -0.25}
    assert weigh({"A": 0.5, "B": 0.5}, "probability") == {}


@pytest.mark.parametrize("output,value,message", [
    ("up_down", 0, "could mean"), ("up_down", 0.57, 'output to "probability"'),
    ("up_down", 3, "True or False"), ("up_down", "maybe", "True or False"),
    ("probability", 57, "Write 57% as 0.57"), ("probability", -0.1, "between 0 and 1"),
    ("probability", True, 'output to "up_down"'), ("scores", "up", 'output to "up_down"'),
    ("scores", False, 'output to "up_down"'), ("scores", "high", "needs a number"),
    ("scores", float("inf"), "infinite"), ("expected_return", 1.5, "Write 1% as 0.01"),
    ("weights", float("-inf"), "infinite"), ("direction", 1, "is not a kind of prediction"),
])
def test_a_wrong_prediction_gives_a_plain_error(output, value, message):
    with pytest.raises(ValueError, match=message):
        positions({"SPY": value, "QQQ": None}, output)


@pytest.mark.parametrize("output,settings", [
    ("up_down", {"falls": "wait"}), ("scores", {"budget": 5}), ("probability", {"buy_above": 0.4}),
    ("probability", {"buy_above": 55}), ("expected_return", {"short_below": 0.01, "buy_above": 0.02}),
    ("scores", {"max_weight": 0}), ("scores", {"count": "x"})])
def test_wrong_settings_are_refused(output, settings):
    with pytest.raises(ValueError):
        positions({"SPY": None}, output, settings=settings)


def test_the_shape_of_the_answer_is_checked():
    with pytest.raises(TypeError, match="not ndarray"):
        read(np.array([1.0]), "scores")
    with pytest.raises(ValueError, match="twice"):
        read(pd.Series([1.0, 2.0], ["A", "A"]), "scores")
    for output in OUTPUTS:                                                  # nobody has a prediction
        assert positions({"A": None}, output).tolist() == [0.0]


def test_the_trader_loads_without_the_dashboard():
    code = "import sys, dashboard.positions; print([m for m in sys.modules if m.startswith('dashboard.')])"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True).stdout
    assert out.strip() == "['dashboard.positions']"

"""Trading rules in scripts/reduce_turnover.py."""

import numpy as np

from scripts.reduce_turnover import PLAIN, positions


def _signal():
    return np.random.default_rng(0).standard_normal(200)


def test_plain_rule_is_the_original_position():
    np.testing.assert_allclose(positions(_signal(), PLAIN), np.tanh(_signal()))


def test_slower_rules_trade_less():
    s = _signal()
    turnover = lambda rule: np.abs(np.diff(positions(s, rule))).sum()
    for rule in [(0.1, 0.0, 1), (1.0, 0.5, 1), (1.0, 0.0, 5)]:
        assert turnover(rule) < turnover(PLAIN)


def test_rules_do_not_look_ahead():
    s = _signal()
    changed = s.copy()
    changed[100:] *= -1
    for rule in [(0.1, 0.25, 5), PLAIN]:
        np.testing.assert_array_equal(positions(s, rule)[:100],
                                      positions(changed, rule)[:100])

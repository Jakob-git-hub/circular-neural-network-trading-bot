"""From a model's numbers to a list of orders. Pure arithmetic: no network, no clock."""

from __future__ import annotations

from dashboard.positions import SETTINGS, settings_for

ORDERS = {
    "budget": 10000.0,          # dollars, longs and shorts added together
    "when": "now",              # "now": market order; "close": the closing auction
}
SCORES = {"style": "long_only", "max_weight": 0.25}     # scores from a model file: buy the best
MIN_TRADE = 50.0                # smaller adjustments are not worth an order


def clean_rules(given: dict, base: dict | None = None, output: str = "scores") -> dict:
    """Merge settings over the defaults for this kind of prediction, refusing anything out of range."""
    given = {**ORDERS, **(SCORES if output == "scores" else {}), **(base or {}), **given}
    unknown = sorted(set(given) - set(ORDERS) - set(SETTINGS))
    if unknown:
        raise ValueError(f"unknown setting: {unknown[0]}")
    rules = settings_for(output, trading(given))
    try:
        rules["budget"] = float(given["budget"])
    except (TypeError, ValueError):
        raise ValueError("every setting needs a number")
    rules["when"] = given["when"]
    if rules["when"] not in ("now", "close"):
        raise ValueError("unknown order timing")
    if not 100 <= rules["budget"] <= 1e8:
        raise ValueError("the budget must be at least $100")
    return rules


def trading(rules: dict) -> dict:
    """The part of the rules that decides positions, for dashboard.positions."""
    return {k: v for k, v in rules.items() if k in SETTINGS}


def plan(weights: dict[str, float], prices: dict[str, float], budget: float,
         held: dict[str, float], managed: set[str], shortable=lambda symbol: True) -> dict:
    """Rows to show and orders to send, moving ``held`` to the targets.

    Only symbols in ``weights`` or ``managed`` are touched. Alpaca refuses an
    order that crosses from long to short, so that becomes two orders.
    """
    rows, orders, notes = [], [], []
    for symbol in sorted(set(weights) | (managed & set(held))):
        weight, now, price = weights.get(symbol, 0.0), held.get(symbol, 0.0), prices.get(symbol)
        row = {"symbol": symbol, "weight": weight, "price": price, "held": now, "target": now,
               "note": ""}
        rows.append(row)
        if not price and weight != 0:
            row["note"] = "no price today, left as it is"
            continue
        target = float(int(weight * budget / price)) if weight else 0.0      # whole shares
        if target < 0 and not shortable(symbol):
            target, row["note"] = min(0.0, now), "cannot be sold short at Alpaca"
            if now > 0:
                target = 0.0
        elif weight and not target:
            row["note"] = "one share costs more than its share of the budget"
        change = target - now
        if target and now and target * now > 0 and abs(change) * price < MIN_TRADE:
            row["target"], row["note"] = now, "close enough, not traded"
            continue
        row["target"] = target
        if abs(change) < 1e-9:
            continue
        if now * target < 0:
            legs = [(-now, "close"), (target, "reopen")]
        else:
            legs = [(change, "reduce" if abs(target) < abs(now) else "open")]
        for amount, kind in legs:
            orders.append({"symbol": symbol, "side": "buy" if amount > 0 else "sell",
                           "qty": abs(amount), "kind": kind,
                           "value": abs(amount) * price if price else None})
    first = {"close": 0, "reduce": 0, "open": 1, "reopen": 2}     # free up money first
    orders.sort(key=lambda o: (first[o["kind"]], o["symbol"]))
    others = sorted(s for s in held if s not in weights and s not in managed)
    if others:
        notes.append("Not opened by this dashboard, so left alone: " + ", ".join(others))
    return {"rows": rows, "orders": orders, "notes": notes}

"""From a model's numbers to a list of orders. Pure arithmetic: no network, no clock."""

from __future__ import annotations

RULES = {
    "style": "long_only",       # how scores become positions; ignored for weights
    "count": 5,                 # how many to buy (and to short)
    "buy_above": 0.0,           # a score must be above this to be bought
    "short_below": 0.0,         # and below this to be shorted
    "budget": 10000.0,          # dollars, longs and shorts added together
    "max_weight": 0.25,         # largest share of the budget in one symbol
    "when": "now",              # "now": market order; "close": the closing auction
}
STYLES = ("long_only", "long_short", "proportional")
MIN_TRADE = 50.0                # smaller adjustments are not worth an order


def clean_rules(given: dict, base: dict | None = None) -> dict:
    """Merge settings over the defaults, refusing anything out of range."""
    rules = {**RULES, **(base or {}), **given}
    unknown = set(rules) - set(RULES)
    if unknown:
        raise ValueError(f"unknown setting: {sorted(unknown)[0]}")
    try:
        rules["count"] = int(rules["count"])
        for key in ("buy_above", "short_below", "budget", "max_weight"):
            rules[key] = float(rules[key])
    except (TypeError, ValueError):
        raise ValueError("every setting needs a number")
    checks = [(rules["style"] in STYLES, "unknown way of picking trades"),
              (rules["when"] in ("now", "close"), "unknown order timing"),
              (1 <= rules["count"] <= 500, "the number of positions must be 1 to 500"),
              (100 <= rules["budget"] <= 1e8, "the budget must be at least $100"),
              (0.01 <= rules["max_weight"] <= 1, "the largest position must be 1% to 100%"),
              (rules["short_below"] <= rules["buy_above"],
               "'short below' cannot be higher than 'buy above'"),
              (all(abs(rules[k]) < 1e9 for k in ("buy_above", "short_below")), "threshold too large")]
    for ok, message in checks:
        if not ok:
            raise ValueError(message)
    return rules


def target_weights(values: dict[str, float], output: str, rules: dict) -> dict[str, float]:
    """Share of the budget per symbol; absolute values add up to at most 1."""
    if output == "weights":
        weights = dict(values)
    elif rules["style"] == "proportional":
        mean = sum(values.values()) / len(values)
        weights = {s: v - mean for s, v in values.items()}
        gross = sum(map(abs, weights.values()))
        weights = {s: w / gross for s, w in weights.items()} if gross > 1e-12 else {}
    else:
        ranked = sorted(values, key=lambda s: (-values[s], s))
        n = rules["count"]
        longs = [s for s in ranked if values[s] > rules["buy_above"]][:n]
        shorts = []
        if rules["style"] == "long_short":
            shorts = [s for s in reversed(ranked)
                      if values[s] < rules["short_below"] and s not in longs][:n]
        side = 0.5 if rules["style"] == "long_short" else 1.0
        # dividing by n, not by how many qualified, keeps cash when few do
        weights = {**{s: side / n for s in longs}, **{s: -side / n for s in shorts}}
    gross = sum(map(abs, weights.values()))
    if gross > 1:
        weights = {s: w / gross for s, w in weights.items()}
    cap = rules["max_weight"]
    return {s: max(-cap, min(cap, w)) for s, w in weights.items() if abs(w) > 1e-9}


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

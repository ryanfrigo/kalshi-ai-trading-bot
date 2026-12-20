"""Compare two entry functions on the same fictional books. No account or model.

From the checkout, run python3 -SB -m examples.08_compare_strategies
The daily backtest can also load this file's decide(market) function.
"""

from fractions import Fraction

from kalshi_toolbox.paper.holdout import check_holdout
from kalshi_toolbox.paper.strategy import Strategy
from kalshi_toolbox.paper.study import synthetic
from kalshi_toolbox.workbench import fee

COUNT = 5
CAP = 60  # cents
EDGE = 2  # cents per contract after the example trading fee


def buy_yes(market):
    """Price-only control. The estimate here is just the quoted ask."""
    return {"side": "yes", "est_prob": market["yes_ask"], "price": CAP / 100, "count": COUNT}


def decide(market):
    """Trade only a supplied forecast. Never ask a service for a prediction."""
    raw = market.get("model_prob")
    if type(raw) not in (int, float) or not 0 <= raw <= 1:
        return None
    yes, no = market.get("yes_ask"), market.get("no_ask")
    if not all(type(a) in (int, float) and 0 < a < 1 for a in (yes, no)):
        return None
    probability = Fraction(str(raw))
    offers = [("yes", probability, Fraction(str(yes))), ("no", 1 - probability, Fraction(str(no)))]
    side, win, ask = max(offers, key=lambda x: x[1] - x[2])

    # The daily demo has no depth. The book study reports whole contracts.
    depth = market.get(side + "_depth", COUNT)
    if type(depth) is not int or depth < 1:
        return None
    size = min(COUNT, depth)
    # Keep the original limit if the price moves during a stress test.
    for price in range(min(CAP, int(win * 100) - EDGE), 0, -1):
        if price < ask * 100:
            return None
        if (win * 100 - price - EDGE) * size >= fee(size, price):
            return {"side": side, "count": size, "price": price / 100, "est_prob": float(win)}
    return None


def compare(sample):
    return check_holdout(
        *synthetic(sample), percent=25,
        rule=Strategy(decide, forecasts=True, cost=1, limit=CAP, size=COUNT),
        other=Strategy(buy_yes, limit=CAP, size=COUNT),
    )


def main():
    print("Fictional paper replay · last 12 events · amounts in cents")
    print("Sample   Model   Buy YES   Gap   Gap ex best   Model at +2c")
    passed = 0
    for sample in range(1, 7):
        result = compare(sample)
        held = result["holdout"]
        a = held["summary"]["net_cents"]
        b = held["comparison"]["net_cents"]
        less_best = held["difference_without_best_event_cents"]
        worse = result["stress"][1]["summary"]["net_cents"]
        print(f"{sample:>6} {a:>7} {b:>9} {a-b:>5} {less_best:>13} {worse:>14}")
        passed += a > 0 and less_best > 0 and worse > 0
    print(f"{passed} of 6 pass all three checks. Target 4 of 6.")
    print("Each sample uses invented prices, outcomes and forecasts.")


if __name__ == "__main__":
    main()

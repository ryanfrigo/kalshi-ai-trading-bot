"""A fictional replay exercise. Change COUNT, save, and run practice again.

Each decision predicts the current YES ask. That makes the ask an exact
baseline on whole-cent fills. Fees can still produce a loss. The example
does not connect to an exchange or require a model.
"""

COUNT = 10


def decide(market):
    """Return a simulated order or None. Probabilities are fractions from 0 to 1."""
    ask = market["yes_ask"]
    if not 0 < ask < 1:
        return None
    return {"side": "yes", "count": COUNT, "est_prob": ask}

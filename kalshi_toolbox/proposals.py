"""Shared validation for a trusted strategy's decide(market) result.

No account, exchange client or configuration imports.
"""

from typing import Any, Dict


def validate_count(count: Any, source: str) -> None:
    if type(count) is not int or count < 1:
        raise ValueError(f"{source} count must be a positive integer")


def parse_proposal(decision: Any, ticker: str) -> Dict[str, Any]:
    if not isinstance(decision, dict):
        raise ValueError(f"decide() returned {type(decision).__name__} for {ticker}; return a dict or None")
    side = str(decision.get("side", "")).lower()
    if side not in ("yes", "no"):
        raise ValueError(f"decide() returned side={decision.get('side')!r} for {ticker}; use 'yes' or 'no'")
    try:
        est = float(decision["est_prob"])
    except (KeyError, TypeError, ValueError, OverflowError):
        raise ValueError(f"decide() must return a numeric est_prob for {ticker}") from None
    if isinstance(decision["est_prob"], bool) or not 0.0 <= est <= 1.0:
        raise ValueError(f"decide() returned est_prob={est} for {ticker}; it must be between 0 and 1")
    count = decision.get("count")
    if count is not None:
        validate_count(count, "decide()")
    price = decision.get("price")
    if price is not None and (
        type(price) not in (int, float) or not 0.01 <= price <= 0.99 or round(price, 2) != price
    ):
        raise ValueError("decide() price must be a whole-cent dollar limit from 0.01 to 0.99")
    return {"side": side, "est_prob": est, "price": price,
            "count": count, "rationale": str(decision.get("rationale", ""))}

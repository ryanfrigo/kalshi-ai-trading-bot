"""Terminal REST market evidence shared by the tracker and the paper ledger.

https://docs.kalshi.com/getting_started/market_lifecycle
"""

from datetime import datetime, timezone
from decimal import Decimal
from typing import NamedTuple

from kalshi_toolbox.utils.balances import fixed_amount, require_whole_alias
from kalshi_toolbox.utils.pagination import successful_read


class Settlement(NamedTuple):
    at: datetime
    yes_value: Decimal | None  # None is reserved for an explicit void.


def final_yes_value(status: object, result: object, raw: object) -> Decimal | None:
    """A determination or amendment still has a dispute window."""
    if not isinstance(status, str) or status.strip().lower() != "finalized":
        return None
    if not isinstance(result, str):
        return None
    outcome = result.strip().lower()
    if outcome not in ("yes", "no", "scalar"):
        return None
    binary = {"yes": Decimal(1), "no": Decimal(0)}.get(outcome)
    if raw is None or raw == "":
        return binary
    try:
        value = fixed_amount(raw)
    except ValueError:
        return None
    if value > 1 or (binary is not None and binary != value):
        return None
    return value


def dollar_contract_matches(market: dict, yes_value: Decimal | None) -> bool:
    """Check supplied terms against a one-dollar payout or explicit void.

    Older records omit the notional. Integer cents may corroborate a price,
    but never supply a missing scalar payout or round a conflicting one.
    """
    try:
        if fixed_amount(market.get("notional_value_dollars", "1")) != 1:
            return False
        require_whole_alias(market, "notional_value", Decimal(1), 100)
        if yes_value is None:
            return market.get("settlement_value") is None
        require_whole_alias(market, "settlement_value", yes_value, 100)
    except ValueError:
        return False
    return True


def final_settlement(market: object, ticker: str, opened: datetime) -> Settlement | None:
    """Reject unrelated, inconsistent, undated and non-dollar payouts.

    Older position timestamps are local wall times from datetime.now().
    Paper signal timestamps include the UTC offset.
    """
    if (
        not isinstance(market, dict)
        or not successful_read(market)
        or not isinstance(ticker, str)
        or not ticker
        or market.get("ticker") != ticker
        or market.get("market_ticker", ticker) != ticker
    ):
        return None
    status = market.get("status")
    if not isinstance(status, str) or status.strip().lower() != "finalized":
        return None
    try:
        at = datetime.fromisoformat(market["settlement_ts"])
        if at.utcoffset() is None:
            return None
        at = at.astimezone(timezone.utc)
        if not opened.astimezone(timezone.utc) < at <= datetime.now(timezone.utc):
            return None
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        return None
    result = market.get("result")
    raw = market.get("settlement_value_dollars")
    if isinstance(result, str) and result.strip().lower() == "void" and raw in (None, ""):
        return Settlement(at, None) if dollar_contract_matches(market, None) else None
    yes_value = final_yes_value(status, result, raw)
    if yes_value is None or not dollar_contract_matches(market, yes_value):
        return None
    return Settlement(at, yes_value)

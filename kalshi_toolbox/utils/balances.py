"""Read the exchange balance in whole cents without guessing units.

https://docs.kalshi.com/api-reference/portfolio/get-balance
"""

import math
import re
from contextlib import contextmanager
from decimal import Context, Decimal, Inexact, localcontext

from kalshi_toolbox.utils.account_scope import require_primary
from kalshi_toolbox.utils.pagination import fetch_all_pages, successful_read

_DOLLARS = re.compile(r"[0-9]{1,17}(?:\.[0-9]{1,6})?")
_COUNT = re.compile(r"[0-9]{1,17}(?:\.[0-9]{1,2})?")


def money_math() -> Context:
    """Independent fixed-point arithmetic for bounded exchange amounts.

    A dollar value has at most 23 digits and a count has at most 19. Even
    their product summed over 10,000 records fits in 48 digits. Refuse a
    lossy calculation instead of accepting the embedding program's rounding.
    """
    context = Context(prec=48)
    context.traps[Inexact] = True
    return context


@contextmanager
def exact_amounts():
    """Isolate a synchronous calculation. Never hold this context across an await."""
    with localcontext(money_math()):
        yield


def fixed_amount(raw: object) -> Decimal:
    """An exchange dollar response, which can contain up to six decimal places."""
    if not isinstance(raw, str) or not _DOLLARS.fullmatch(raw):
        raise ValueError("invalid fixed-point amount")
    return Decimal(raw)


def require_whole_alias(row: dict, name: str, exact: Decimal, factor: int) -> None:
    """A supplied legacy integer must agree exactly, even on a sub-cent market."""
    if name in row:
        old = row[name]
        if type(old) is not int or old != money_math().multiply(exact, factor):
            raise ValueError("Conflicting legacy market amount")


def whole_cent_limit(price: object) -> int | None:
    """Accept exact advertised whole-cent ticks independent of caller rounding."""
    if type(price) not in (int, float, Decimal):
        return None
    raw = Decimal(str(price))
    if not raw.is_finite() or not Decimal("0.01") <= raw <= Decimal("0.99"):
        return None
    numerator, denominator = raw.as_integer_ratio()
    cents, remainder = divmod(numerator * 100, denominator)
    return None if remainder else cents


def fixed_count(raw: object) -> Decimal:
    """A nonnegative fixed-point number of contracts, in hundredths or larger."""
    if not isinstance(raw, str) or not _COUNT.fullmatch(raw):
        raise ValueError("invalid fixed-point contract count")
    return Decimal(raw)


def signed_count(raw: object) -> Decimal:
    """A position count. Negative quantities represent NO holdings."""
    if isinstance(raw, str) and raw.startswith("-"):
        return fixed_count(raw[1:]).copy_negate()
    return fixed_count(raw)


def validate_balance_reply(response: object) -> None:
    """An error or incomplete read takes precedence over any accompanying cash fields.

    Some adapters supply HTTP status metadata. A last-update timestamp,
    if present, describes a balance change and cannot prove a fresh read.
    """
    if not isinstance(response, dict):
        raise ValueError("invalid balance response")
    # Only the top-level fields describe the requested scope. The optional
    # balance_breakdown covers all subaccounts, even on a scoped request.
    require_primary(response)
    updated = response.get("updated_ts", 0)
    if not successful_read(response) or type(updated) is not int or not 0 <= updated < 2**63:
        raise ValueError("invalid balance response")


def amount_cents(response: dict, field: str) -> int:
    """Use nonnegative fixed-point dollars, falling back to integer cents.

    Risk decisions never spend a fractional cent. If both representations
    exist they must agree at whole-cent precision. Do not echo private values.
    """
    validate_balance_reply(response)
    if field not in ("balance", "portfolio_value"):
        raise ValueError("invalid balance response")
    cents = response.get(field)
    if field in response and (type(cents) is not int or not 0 <= cents < 2**63):
        raise ValueError(f"invalid {field} in cents")
    key = field + "_dollars"
    if key in response:
        parsed = int(money_math().multiply(100, fixed_amount(response[key])))
        if parsed >= 2**63:
            raise ValueError(f"invalid {field} in cents")
        if cents is not None and cents != parsed:
            raise ValueError(f"conflicting {field} units")
        return parsed
    if cents is None:
        raise ValueError(f"missing {field}")
    return cents


def balance_cents(response: dict) -> tuple[int, int]:
    """Require both cash and the position mark for equity calculations."""
    return amount_cents(response, "balance"), amount_cents(response, "portfolio_value")


def legacy_position_estimate(row: object) -> float:
    """Compatibility estimate for older account snapshots with no portfolio mark.

    Exposure is a cost and the midpoint fallback is hypothetical. Neither is
    used for the governor, live entry claims, checkup, or performance reporting.
    """
    if not isinstance(row, dict):
        return 0.0
    try:
        count = abs(float(row["position_fp"]))
    except (TypeError, ValueError, KeyError, OverflowError):
        return 0.0
    if not math.isfinite(count) or not count:
        return 0.0
    try:
        cost = float(row["market_exposure_dollars"])
        if math.isfinite(cost) and 0 < cost <= count:
            return cost
    except (TypeError, ValueError, KeyError, OverflowError):
        pass
    return count * 0.5


def portfolio_dollars(response: dict, rows: list) -> float:
    """Use the exchange mark when available. Never add exposure to the mark."""
    cash = amount_cents(response, "balance")
    if "portfolio_value" in response or "portfolio_value_dollars" in response:
        return (cash + amount_cents(response, "portfolio_value")) / 100
    return cash / 100 + math.fsum(legacy_position_estimate(row) for row in rows)


async def checked_portfolio_cents(client) -> tuple[int, int]:
    """Verify the portfolio feed used alongside the AI allocator's balance.

    Event exposure is a cross-check on input quality only. Do not substitute
    exposure for the mark, add it twice, or send identifiable rows to logs.
    """
    cash, mark = balance_cents(await client.get_balance())

    async def events(**kw):
        page = await client.get_positions(**kw)
        if not isinstance(page, dict) or not isinstance(page.get("market_positions"), list):
            raise ValueError("invalid positions")
        # Some responses contain market rows only.
        return {**page, "event_positions": page.get("event_positions", [])}

    for row in await fetch_all_pages(events, "event_positions"):
        fixed_amount(row["event_exposure_dollars"])
    return cash, mark

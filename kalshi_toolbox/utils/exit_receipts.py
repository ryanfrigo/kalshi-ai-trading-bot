"""Exact sell terms and cumulative execution evidence for the SQLite tracker."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from decimal import Decimal

from kalshi_toolbox.utils.balances import exact_amounts, fixed_count
from kalshi_toolbox.utils.direct_receipts import verify_acknowledgement
from kalshi_toolbox.utils.order_evidence import identifier, order_path_id

PENDING_EXIT_PREFIX = "coid:"

# A position can be replaced. Verify any reference it still carries without
# requiring superseded positions to exist forever. Shared by checkup and claims.
UNRESOLVED_EXIT_POSITION = """
    SELECT 1 FROM positions AS p
    LEFT JOIN exit_receipts AS r ON p.exit_request_id = r.client_order_id
    WHERE p.exit_order_id IS NOT NULL OR p.exit_order_filled IS NOT NULL
       OR COALESCE(p.exit_order_read_failures, 0) != 0
       OR (p.exit_request_id IS NOT NULL AND (
              r.position_id IS NOT p.id OR r.market_id IS NOT p.market_id
              OR r.side IS NOT p.side OR r.entry_price IS NOT p.entry_price))
"""


def contracts(value: object) -> Decimal:
    if type(value) not in (int, float, Decimal):
        raise ValueError("invalid local quantity")
    count = fixed_count(str(value))
    if Decimal(str(float(count))) != count:
        raise ValueError("cannot represent position quantity")
    return count


@dataclass(frozen=True)
class ExitIntent:
    client_id: str
    requested: Decimal
    limit_cents: int
    # False is only for reviewing an older request without a saved restriction.
    reduce_only_ioc: bool = True

    def check(self, position) -> None:
        identifier(self.client_id)
        identifier(position.market_id)
        if (
            self.reduce_only_ioc is not True
            or type(position.id) is not int
            or position.id < 1
            or position.status != "open"
            or type(position.live) not in (bool, int)
            or position.live != 1
            or position.side not in ("YES", "NO")
            or type(position.entry_price) not in (float, int)
            or not 0 < position.entry_price < 1
            or type(self.limit_cents) is not int
            or not 1 <= self.limit_cents <= 99
            or not 0 < contracts(self.requested) <= contracts(position.quantity)
            or position.exit_order_id is not None
            or position.exit_order_filled is not None
            or position.exit_order_read_failures not in (0, None)
        ):
            raise ValueError("invalid position or exit terms")

    def pending(self, position):
        self.check(position)
        return replace(
            position,
            exit_order_id=PENDING_EXIT_PREFIX + self.client_id,
            exit_order_filled=None,
            exit_order_read_failures=0,
            exit_request_id=self.client_id,
        )


@dataclass(frozen=True)
class ExitReceipt:
    """Gross USD for the sold leg. Missing fees stay unknown."""

    state: str
    order_id: str | None
    filled: Decimal
    remaining: Decimal
    proceeds: Decimal
    fees: Decimal | None
    ioc: bool | None

    @classmethod
    def rejected(cls):
        return cls("rejected", None, Decimal(0), Decimal(0), Decimal(0), None, None)


@exact_amounts()
def direct_exit(response: object, submitted: dict) -> ExitReceipt:
    """Only a matching V2 response can establish immediate sales and proceeds."""
    if not isinstance(response, dict):
        raise ValueError("missing response")
    ioc = response.get("reduce_only_ioc", False)
    if type(ioc) is not bool or (submitted.get("reduce_only") is True and not ioc):
        raise ValueError("unverified time in force")
    # The client may have tightened a normal limit order to reduce-only IOC.
    if ioc:
        submitted = dict(submitted, time_in_force="immediate_or_cancel", reduce_only=True)
    evidence = verify_acknowledgement(response, submitted)
    order = response.get("order", response)
    if order.get("client_order_id") != submitted["client_order_id"]:
        raise ValueError("missing request identity")
    filled = fixed_count(order.get("fill_count"))
    remaining = fixed_count(order.get("remaining_count"))
    if remaining and filled + remaining != fixed_count(submitted["count"]):
        raise ValueError("incomplete resting quantity")
    proceeds = Decimal(0)
    fee = None
    if filled:
        if evidence.yes_average is None:
            raise ValueError("missing execution price")
        price = evidence.yes_average if submitted["side"] == "ask" else 1 - evidence.yes_average
        proceeds = price * filled
        if evidence.average_fee is not None:
            fee = evidence.average_fee * filled
    return ExitReceipt(
        "resting" if remaining else "terminal",
        evidence.order_id,
        filled,
        remaining,
        proceeds,
        fee,
        ioc,
    )


def stored_total(value: str) -> Decimal:
    """USD totals may have two more places than the per-contract price."""
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{1,18}(?:\.[0-9]{1,8})?", value):
        raise ValueError("invalid total")
    return Decimal(value)


def _storage_text(value: Decimal) -> str:
    """Bound fixed-point conversion before expanding an exponent to text."""
    if (
        type(value) is not Decimal
        or not value.is_finite()
        or value.adjusted() >= 18
        or int(value.as_tuple().exponent) < -8
    ):
        raise ValueError("invalid sale amount")
    return format(value, "f")


@exact_amounts()
def validate_delta(
    position, saved: dict, intent: ExitIntent, receipt: ExitReceipt
) -> tuple[Decimal, Decimal]:
    """Compare all old and new terms again under the writer lock."""
    # The transaction must leave a receipt the restart checks can read.
    # Validate the actual text written to SQLite, including zero amounts.
    fixed_count(_storage_text(receipt.filled))
    fixed_count(_storage_text(receipt.remaining))
    stored_total(_storage_text(receipt.proceeds))
    if receipt.fees is not None:
        stored_total(_storage_text(receipt.fees))
        if not receipt.filled:
            raise ValueError("fee without a sale")
    requested = contracts(intent.requested)
    prior = fixed_count(saved["filled"])
    gross = stored_total(saved["proceeds"])
    quantity = contracts(position.quantity)
    if type(intent.reduce_only_ioc) is not bool:
        raise ValueError("invalid exit restriction")
    if saved["state"] == "pending":
        if (
            prior
            or gross
            or saved["fees"] is not None
            or saved["remaining"] is not None
            or saved["ioc"] != (1 if intent.reduce_only_ioc else None)
            or position.exit_order_filled is not None
        ):
            raise ValueError("unexpected pending amounts")
    elif (
        intent.reduce_only_ioc
        or saved["ioc"] != 0
        or position.exit_order_filled is None
        or prior >= requested
        or prior + fixed_count(saved["remaining"]) != requested
    ):
        raise ValueError("inconsistent resting amount")
    if (
        saved["state"] not in ("pending", "resting")
        or saved["client_order_id"] != intent.client_id
        or position.exit_request_id != intent.client_id
        or saved["position_id"] != position.id
        or saved["market_id"] != position.market_id
        or saved["side"] != position.side
        or saved["entry_price"] != position.entry_price
        or saved["entry_time"] != position.timestamp.isoformat()
        or saved["limit_cents"] != intent.limit_cents
        or fixed_count(saved["requested_count"]) != requested
        or fixed_count(saved["starting_quantity"]) != quantity + prior
        or prior
        != contracts(0 if position.exit_order_filled is None else position.exit_order_filled)
        or (saved["state"] == "pending") != (saved["order_id"] is None)
        or position.exit_order_id != (saved["order_id"] or PENDING_EXIT_PREFIX + intent.client_id)
        or (saved["order_id"] is not None and saved["order_id"] != receipt.order_id)
        or (
            receipt.state != "rejected"
            and (
                type(receipt.ioc) is not bool
                or (saved["ioc"] is not None and saved["ioc"] != receipt.ioc)
            )
        )
        or not 0 < requested <= quantity + prior
        or not 1 <= intent.limit_cents <= 99
        or not prior <= receipt.filled <= requested
        or receipt.filled + receipt.remaining > requested
        or receipt.remaining < 0
        or receipt.state not in ("rejected", "resting", "terminal")
        or bool(receipt.remaining) != (receipt.state == "resting")
        or (receipt.remaining and (receipt.ioc or receipt.remaining + receipt.filled != requested))
    ):
        raise ValueError("conflicting exit terms")
    if receipt.state == "rejected":
        if saved["state"] != "pending" or receipt != ExitReceipt.rejected():
            raise ValueError("cannot reject a submitted order")
    else:
        order_path_id(receipt.order_id)
    delta = receipt.filled - prior
    proceeds = receipt.proceeds - gross
    if (
        delta > quantity
        or proceeds < delta * intent.limit_cents / 100
        or (delta and proceeds >= delta)
        or (not delta and proceeds)
    ):
        raise ValueError("unverified sale")
    if saved["fees"] is not None:
        past = stored_total(saved["fees"])
        if receipt.fees is None or receipt.fees < past or (not delta and receipt.fees != past):
            raise ValueError("unverified fees")
    return delta, proceeds

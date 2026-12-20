"""Interpret a V2 immediate-or-cancel buy response without guessing fills.

https://docs.kalshi.com/api-reference/orders/create-order-v2
"""

from dataclasses import dataclass
from decimal import Decimal

from kalshi_toolbox.utils.balances import exact_amounts, fixed_amount, fixed_count
from kalshi_toolbox.utils.direct_receipts import verify_acknowledgement
from kalshi_toolbox.utils.order_evidence import order_path_id


@dataclass(frozen=True)
class EntryReceipt:
    state: str
    order_id: str | None = None
    fill_count: str | None = None
    average_price: str | None = None  # Per contract on the side bought
    average_fee: str | None = None  # Per contract, unknown if missing

    @exact_amounts()
    def check(self, requested: int, limit_cents: int) -> None:
        """Validate the saved leg before changing the hold or the position.

        A missing fee remains unknown. A confirmed fill still changes inventory
        and the separate accounting review will flag the missing cost.
        """
        if (
            type(requested) is not int
            or not 0 < requested < 10**17
            or type(limit_cents) is not int
            or not 1 <= limit_cents <= 99
        ):
            raise ValueError("invalid entry terms")
        if self.state in ("review", "rejected"):
            if self.order_id is not None:
                if self.state == "rejected":
                    raise ValueError("order on rejected request")
                order_path_id(self.order_id)
            if any(x is not None for x in (self.fill_count, self.average_price, self.average_fee)):
                raise ValueError("amounts without a verified outcome")
            return
        order_path_id(self.order_id)
        filled = fixed_count(self.fill_count)
        if self.state == "unfilled":
            if filled or self.average_price is not None or self.average_fee is not None:
                raise ValueError("amounts on unfilled entry")
            return
        if (
            self.state not in ("filled", "partial")
            or not 0 < filled <= requested
            or (filled == requested) != (self.state == "filled")
            or Decimal(str(float(filled))) != filled
            or not 0 < fixed_amount(self.average_price) * 100 <= limit_cents
        ):
            raise ValueError("inconsistent entry fill")
        if self.average_fee is not None:
            fixed_amount(self.average_fee)


@exact_amounts()
def entry_receipt(response: object, *, submitted: dict) -> EntryReceipt:
    """Require explicit V2 counts and execution price, including for partial fills.

    A recovered GET has a different schema. A limit never proves an execution
    price. The saved request ID remains available for private reconciliation.
    """
    try:
        if submitted["time_in_force"] != "immediate_or_cancel":
            raise ValueError("expected immediate order")
        checked = verify_acknowledgement(response, submitted)
        requested = fixed_count(submitted["count"])
    except (KeyError, TypeError, ValueError):
        return EntryReceipt("review")

    oid = checked.order_id
    order = response.get("order", response)
    if (
        not isinstance(order.get("fill_count"), str)
        or not isinstance(order.get("remaining_count"), str)
        or checked.remaining != 0
    ):
        return EntryReceipt("review", oid)
    if not checked.filled:
        return EntryReceipt("unfilled", oid, "0.00")
    if checked.yes_average is None:
        return EntryReceipt("review", oid)

    price = checked.yes_average if submitted["side"] == "bid" else 1 - checked.yes_average
    return EntryReceipt(
        "filled" if checked.filled == requested else "partial",
        oid,
        str(checked.filled),
        str(price),
        order.get("average_fee_paid"),
    )

"""Interpret a V2 immediate-or-cancel buy response without guessing fills.

https://docs.kalshi.com/api-reference/orders/create-order-v2
"""

from dataclasses import dataclass
from kalshi_toolbox.utils.balances import exact_amounts, fixed_count
from kalshi_toolbox.utils.direct_receipts import verify_acknowledgement


@dataclass(frozen=True)
class EntryReceipt:
    state: str
    order_id: str | None = None
    fill_count: str | None = None
    average_price: str | None = None  # Per contract on the side bought
    average_fee: str | None = None  # Per contract, unknown if missing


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

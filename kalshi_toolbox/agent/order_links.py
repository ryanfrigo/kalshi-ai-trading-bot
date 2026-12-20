"""Compare exact exchange order IDs with order IDs and request IDs with request IDs.

A match calls for reconciliation. It never assigns an order to an owner.
"""

from __future__ import annotations

from dataclasses import dataclass

from kalshi_toolbox.utils.order_evidence import identifier, order_path_id


@dataclass(frozen=True, repr=False)
class OrderReferences:
    """In-memory only. Never include identifiers in a report or diagnostic."""

    orders: frozenset[str] = frozenset()
    requests: frozenset[str] = frozenset()

    def __bool__(self) -> bool:
        return bool(self.orders or self.requests)

    @classmethod
    def collect(cls, rows: list[dict]) -> OrderReferences:
        orders: set[str] = set()
        requests: set[str] = set()
        for row in rows:
            # Rejected and pending requests can lack an exchange order ID.
            if row.get("order_id") is not None:
                order = order_path_id(row["order_id"])
                if order in orders:
                    raise ValueError("Duplicate order")
                orders.add(order)
            if "client_order_id" in row:
                request = identifier(row["client_order_id"])
                if request in requests:
                    raise ValueError("Duplicate request")
                requests.add(request)
        return cls(frozenset(orders), frozenset(requests))

    def includes(self, order: str | None, request: str | None) -> bool:
        return order in self.orders or request in self.requests

    def overlaps(self, other: OrderReferences) -> bool:
        return not self.orders.isdisjoint(other.orders) or not self.requests.isdisjoint(
            other.requests
        )

    def combined(self, other: OrderReferences) -> OrderReferences:
        return OrderReferences(self.orders | other.orders, self.requests | other.requests)

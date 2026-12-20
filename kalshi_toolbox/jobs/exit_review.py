"""GET-only verification for a previously committed SQLite exit intent."""

from __future__ import annotations

from contextlib import aclosing
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal
from itertools import groupby

from kalshi_toolbox.clients.kalshi_client import KalshiAPIError
from kalshi_toolbox.utils.balances import exact_amounts, fixed_count, money_math, whole_cent_limit
from kalshi_toolbox.utils.direct_receipts import verify_acknowledgement
from kalshi_toolbox.utils.exit_fills import SaleFill, checked_sale, sale_fill
from kalshi_toolbox.utils.exit_receipts import ExitIntent
from kalshi_toolbox.utils.order_evidence import (
    HISTORICAL_ORDER_PAGES,
    find_order_by_request,
    identifier,
    order_path_id,
    require_primary,
    side_limit,
    verify_identity,
    verify_progress,
    verify_submission,
)
from kalshi_toolbox.utils.pagination import iter_pages
from kalshi_toolbox.utils.records import same_records


async def read_exit_order(oid: str, ticker: str, client) -> dict:
    """An explicit 404 permits an archive lookup. Never turn other failures into absence."""
    order_path_id(oid)
    try:
        response = await client.get_order(oid)
        if not isinstance(response, dict) or response.get("error") is not None:
            raise ValueError("ambiguous order lookup")
        require_primary(response)
        order = response["order"]
        for key in (
            "order_id",
            "client_order_id",
            "ticker",
            "market_ticker",
            "status",
            "fill_count_fp",
            "remaining_count_fp",
            "initial_count_fp",
        ):
            if key in response and response[key] != order.get(key):
                raise ValueError("conflicting response identity")
        return response
    except KalshiAPIError as error:
        if error.status_code != 404:
            raise
    found = None
    page_stream = iter_pages(
        client.get_historical_orders,
        "orders",
        ticker=ticker,
        page_size=1000,
        max_pages=HISTORICAL_ORDER_PAGES,
    )
    async with aclosing(page_stream):
        async for rows in page_stream:
            for row in rows:
                if row.get("order_id") == oid:
                    if found is not None and row != found:
                        raise LookupError("conflicting archived orders")
                    found = row
    if found is None:
        raise LookupError("missing archived exit order")
    return {"order": found}


class PrimaryHistory:
    """Bounded reads of primary-account records. Omitted subaccount filters span accounts."""

    def __init__(self, client):
        self.client = client

    async def _page(self, path, **params):
        if not params.get("cursor"):
            params.pop("cursor", None)
        response = await self.client._make_authenticated_request(
            "GET", "/trade-api/v2/" + path, params={"subaccount": 0, **params}
        )
        if (
            not isinstance(response, dict)
            or not isinstance(response.get("cursor"), str)
            or response.get("error") is not None
        ):
            raise ValueError("incomplete history page")
        require_primary(response)
        return response

    async def get_order(self, oid):
        return await self.client.get_order(oid)

    async def get_orders(self, **kw):
        return await self._page("portfolio/orders", **kw)

    async def get_historical_orders(self, **kw):
        return await self._page("historical/orders", **kw)

    async def _current_fills(self, **kw):
        return await self._page("portfolio/fills", **kw)

    async def _historical_fills(self, **kw):
        return await self._page("historical/fills", **kw)

    async def fills(self, saved: dict, oid: str) -> tuple[SaleFill, ...]:
        """Current fills accept an order ID. Archive pages require local matching."""
        seen: dict[str, SaleFill] = {}
        other = set()
        ticker = saved["market_id"]
        for fetch, filters in (
            (self._current_fills, {"order_id": oid}),
            (self._historical_fills, {}),
        ):
            page_stream = iter_pages(
                fetch, "fills", page_size=1000, max_pages=5, ticker=ticker, **filters
            )
            async with aclosing(page_stream):
                async for rows in page_stream:
                    now = datetime.now(timezone.utc)
                    for row in rows:
                        fid = identifier(row["fill_id"])
                        if row["ticker"] != ticker or row.get("market_ticker", ticker) != ticker:
                            raise ValueError("outside market filter")
                        if identifier(row["order_id"]) != oid:
                            if filters:
                                raise ValueError("outside order filter")
                            other.add(fid)
                            continue
                        part = sale_fill(row, saved, oid, now)
                        if seen.setdefault(fid, part) != part:
                            raise ValueError("conflicting fill copies")
        if other.intersection(seen):
            raise ValueError("multiple order IDs for a fill")
        return tuple(seen.values())


@exact_amounts()
def _check_order(order: dict, saved: dict, intent: ExitIntent, oid: str) -> bool:
    """Check both the listing and the direct reads against the frozen sell terms."""
    ticker, side = saved["market_id"], saved["side"].lower()
    if (
        verify_identity(order, ticker, side, "sell") != oid
        or oid.startswith("coid:")
        or order.get("expiration_time") is not None
        or order.get("type", "limit") != "limit"
    ):
        raise ValueError("conflicting exit order")
    ioc = saved["ioc"] == 1
    if saved["ioc"] is None:
        ioc = (
            order.get("reduce_only") is True and order.get("time_in_force") == "immediate_or_cancel"
        )
    price = Decimal(intent.limit_cents) / 100
    if side_limit(order, side) != price:
        raise ValueError("unexpected limit")
    wire = {
        "ticker": ticker,
        "client_order_id": intent.client_id,
        "side": "ask" if side == "yes" else "bid",
        "count": str(intent.requested),
        "price": format(price if side == "yes" else 1 - price, "f"),
        "time_in_force": "immediate_or_cancel" if ioc else "good_till_canceled",
        "reduce_only": ioc,
    }
    verify_submission(order, wire)
    # GET requires additional evidence, but any echoed create fields must also agree.
    verify_acknowledgement(order, wire)
    return ioc


@exact_amounts()
def _new_proceeds(fills: tuple[SaleFill, ...], baseline: Decimal, created: datetime) -> Decimal:
    """A baseline on an older position is a quantity, with no linked cash amounts."""
    gross = Decimal(0)
    prior = baseline
    for stamp, group in groupby(sorted(fills, key=lambda f: f.created), key=lambda f: f.created):
        if datetime.fromisoformat(stamp) < created:
            raise ValueError("fill before order")
        if prior:
            prior -= sum(f.quantity for f in group)
            if prior < 0:
                raise ValueError("cannot split a simultaneous fill group")
        else:
            gross += sum(f.quantity * f.price for f in group)
    if prior:
        raise ValueError("unverified earlier quantity")
    return gross


async def legacy_sale_proceeds(
    position, client, detail: dict, baseline: Decimal, limit: Decimal
) -> Decimal:
    """Verify cash on an ID-only exit. Never treat a limit as a fill price."""
    order = deepcopy(detail)
    oid = identifier(order["order_id"])
    request = identifier(order["client_order_id"])
    created = datetime.fromisoformat(order["created_time"])
    if created.utcoffset() is None or created > datetime.now(timezone.utc):
        raise ValueError("unverified order time")
    cents = whole_cent_limit(limit)
    if cents is None or position.side not in ("YES", "NO"):
        raise ValueError("unsupported legacy order")
    # Older rows have no receipt. Check the full execution history from zero
    # and skip the previously recorded quantity only at a full group boundary.
    saved = dict(
        side=position.side,
        market_id=position.market_id,
        client_order_id=request,
        created_at=created.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        limit_cents=cents,
        filled="0",
        proceeds="0",
        fees=None,
        ioc=None,
    )
    intent = ExitIntent(
        request, fixed_count(order["initial_count_fp"]), cents, reduce_only_ioc=False
    )
    ioc = _check_order(order, saved, intent, oid)
    fills = await PrimaryHistory(client).fills(saved, oid)
    final = (await read_exit_order(oid, position.market_id, client))["order"]
    if not same_records([order], [final]):
        raise ValueError("legacy order changed during review")
    checked_sale(order, saved, fills, ioc)
    return _new_proceeds(fills, baseline, created)


async def reconcile_claim(position, client, db) -> str:
    """One decision uses the same exact order before and after obtaining all fills."""
    coid = identifier(position.exit_request_id)
    saved = await db.get_exit_receipt(coid)
    if not saved or saved["position_id"] != position.id:
        raise ValueError("missing request")
    if saved["state"] not in ("pending", "resting"):
        return "stale"
    intent = ExitIntent(
        coid,
        fixed_count(saved["requested_count"]),
        saved["limit_cents"],
        reduce_only_ioc=saved["ioc"] == 1,
    )
    history = PrimaryHistory(client)
    ticker = position.market_id
    listing = deepcopy(await find_order_by_request(coid, ticker, history))
    if listing is None:
        raise ValueError("unconfirmed request")
    oid = identifier(listing["order_id"])
    if saved["order_id"] is not None and saved["order_id"] != oid:
        raise ValueError("different order")
    ioc = _check_order(listing, saved, intent, oid)
    order = deepcopy((await read_exit_order(oid, ticker, history))["order"])
    if _check_order(order, saved, intent, oid) != ioc:
        raise ValueError("different time in force")
    total = fixed_count(order["fill_count_fp"])
    verify_progress(listing, order, intent.requested, total, position.side.lower())
    fills = await history.fills(saved, oid)
    final = (await read_exit_order(oid, ticker, history))["order"]
    if not same_records([order], [final]) or _check_order(final, saved, intent, oid) != ioc:
        raise ValueError("order changed during review")
    if fixed_count(listing["fill_count_fp"]) == total:
        checked_sale(listing, saved, fills, ioc)
    receipt = checked_sale(order, saved, fills, ioc)
    delta = money_math().subtract(total, fixed_count(saved["filled"]))
    if not await db.finish_exit(position, intent, receipt, "resting", fills=fills):
        return "stale"
    if delta:
        return "closed" if delta == Decimal(str(position.quantity)) else "shrunk"
    return "unchanged" if receipt.state == "resting" else "cleared"

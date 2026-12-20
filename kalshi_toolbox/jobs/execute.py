"""
Trade Execution Job

This job takes a position and executes it as a trade.
"""
import asyncio
import re
import uuid
from dataclasses import replace
from datetime import datetime
from typing import Optional, Dict

from kalshi_toolbox.utils.database import DatabaseManager, Position, TradeLog, owner_managed
from kalshi_toolbox.utils.logging_setup import get_trading_logger
from kalshi_toolbox.clients.kalshi_client import KalshiClient, KalshiAPIError, KalshiOrderOutcomeUnknown
from kalshi_toolbox.utils.market_prices import get_market_prices
from kalshi_toolbox.utils.account_pages import (
    clean_response, complete_rows, hundredths, position_units, remaining_units,
)
from kalshi_toolbox.utils.order_lookup import (
    archived_order, find_order_by_request, order_outcome as _order_outcome, valid_order_id,
)
from kalshi_toolbox.utils.entry_receipts import EntryReceipt, entry_ask
from kalshi_toolbox.utils.order_receipts import sale_price, sale_quantities
from kalshi_toolbox.utils.funding import cash_cents, estimate_entry_cents
from kalshi_toolbox.config.trading_mode import entry_mode, stop_current_run, trading_scope


def _entry_candidate(position: Position, *, reserved: bool) -> bool:
    return (
        isinstance(position, Position) and not owner_managed(position)
        and (type(position.id) is int and 0 < position.id < 2**63 if reserved else position.id is None)
        and type(position.live) in (bool, int) and position.live == 0
        and position.status == "open"
        and isinstance(position.market_id, str) and 0 < len(position.market_id) <= 255
        and position.market_id.isascii() and position.market_id.isprintable()
        and " " not in position.market_id
        and position.side in ("YES", "NO")
        and type(position.quantity) is int and 0 < position.quantity < 2**53
        and type(position.entry_price) in (int, float) and 0 < position.entry_price < 1
        and isinstance(position.timestamp, datetime)
        and position.exit_order_id is position.exit_order_filled is position.exit_order_read_failures is None
    )


async def _untouched_market(client: KalshiClient, ticker: str) -> bool:
    """Require two complete, empty ticker-filtered pages. Never adopt existing activity."""
    try:
        positions = await client.get_positions(ticker=ticker)
        if complete_rows(positions, "market_positions", ticker):
            return False
        page = await client.get_orders(ticker=ticker, status="resting")
        return not complete_rows(page, "orders", ticker)
    except Exception:
        return False


async def process_candidate(
    position: Position, live_mode: bool, db_manager: DatabaseManager, kalshi_client: KalshiClient
) -> Optional[bool]:
    """Reserve a new candidate before a real attempt. Paper previews never own inventory."""
    if type(live_mode) is not bool or entry_mode() is not live_mode:
        return None
    if live_mode:
        if not _entry_candidate(position, reserved=False):
            return None
        snapshot = replace(position)
        if not await _untouched_market(kalshi_client, snapshot.market_id) or entry_mode() is not True:
            return None
        row_id = await db_manager.add_position(snapshot, reserve_market=True)
        if type(row_id) is not int or row_id <= 0 or position != snapshot or entry_mode() is not True:
            return None
        position.id = row_id
    with trading_scope(live_mode):
        return await execute_position(position, live_mode, db_manager, kalshi_client)


async def execute_position(
    position: Position, live_mode: bool, db_manager: DatabaseManager, kalshi_client: KalshiClient
) -> bool:
    """Record a paper preview or a verified IOC fill, including partial fills.

    False can indicate an unresolved request. Never resubmit on this return value.
    """
    logger = get_trading_logger("trade_execution")
    if type(live_mode) is not bool:
        return False
    if not live_mode:
        try:
            saved = await db_manager.record_entry_preview(position)
        except Exception:
            logger.error("Could not save a paper preview. No order sent.")
            return False
        if saved is True:
            logger.info("Saved one paper preview. No order or fill recorded.")
        return saved is True

    if entry_mode() is not True or not _entry_candidate(position, reserved=True):
        return False
    snapshot = replace(position)
    request_id = str(uuid.uuid4())
    try:
        market = await kalshi_client.get_market(snapshot.market_id)
        side = snapshot.side.lower()
        cents = entry_ask(market, ticker=snapshot.market_id, side=side, count=snapshot.quantity)
        if cents / 100 > snapshot.entry_price:
            return False
        balance = await kalshi_client.get_balance()
        # Include the general taker fee estimate. Series-specific costs can differ.
        cost = estimate_entry_cents(snapshot.quantity, cents / 100)
        if (
            cost > cash_cents(balance) or position != snapshot or entry_mode() is not True
        ):
            return False
        # An order from another device can arrive during the quote and balance reads.
        if not await _untouched_market(kalshi_client, snapshot.market_id) or entry_mode() is not True:
            return False
        if await db_manager.begin_entry(snapshot, request_id, cents) is not True:
            return False
    except Exception:
        logger.error("Entry checks failed. No order sent.")
        return False

    # Do not reuse this request after interruption. The durable claim remains
    # pending through cancellation and is excluded from stale-row cleanup.
    if entry_mode() is not True or position != snapshot or not _entry_candidate(position, reserved=True):
        stop_current_run()
        return False
    try:
        with trading_scope(True):
            reply = await kalshi_client.place_order(
                ticker=snapshot.market_id, client_order_id=request_id, side=side,
                action="buy", count=snapshot.quantity, type_="market", **{side + "_price": cents},
            )
    except asyncio.CancelledError:
        stop_current_run()
        raise
    except Exception:
        reply = None
    try:
        receipt = await db_manager.finish_entry(snapshot, request_id, cents, reply)
    except Exception:
        receipt = None
    if not isinstance(receipt, EntryReceipt) or receipt.state == "review":
        stop_current_run()
        logger.error("Entry unconfirmed. Reconcile the recorded request before retrying.")
        return False
    if receipt.state not in ("partial", "filled"):
        return False
    if position != snapshot or not _entry_candidate(position, reserved=True):
        stop_current_run()
        logger.error("The original fill was recorded. Reload the changed position.")
        return False
    position.quantity = float(receipt.filled)
    position.entry_price = float(receipt.price)
    position.live = True
    logger.info("Recorded a confirmed entry", fill_state=receipt.state)
    return True


async def _book_sale(position: Position, order: Dict, filled: int, remaining: int,
                     limit_price: float, db_manager: DatabaseManager, reason: str) -> str:
    """Commit a confirmed sale and dispose of only this worker's pending claim."""
    baseline = hundredths(position.quantity)
    if filled + remaining > baseline:
        return "none"
    tracked = order["order_id"] if remaining else None
    if not filled:
        updated = await db_manager.set_exit_order(
            position.id, tracked, 0 if remaining else None, expected=position,
        )
        return "resting" if updated is True and remaining else "none"
    price = sale_price(order, position.side, limit_price)
    full = filled == baseline
    quantity = filled / 100
    log = TradeLog(
        market_id=position.market_id, side=position.side, strategy=position.strategy,
        entry_price=position.entry_price, exit_price=price, quantity=quantity,
        pnl=(price - position.entry_price) * quantity,
        entry_timestamp=position.timestamp, exit_timestamp=datetime.now(),
        rationale=f"{position.rationale} | EXIT: {reason}",
    )
    saved = await db_manager.record_partial_exit(
        position.id, log, position.quantity if full else (baseline - filled) / 100,
        status="closed" if full else "open", expected=position, exit_order_id=tracked,
        exit_order_filled=quantity if remaining else None, exit_order_read_failures=0,
    )
    if saved is not True:
        return "none"
    if not full:
        get_trading_logger("exit_fill").warning(
            f"Exit filled {quantity} of {position.quantity} contracts. Position remains open."
        )
    return "filled" if full else "partial"


def log_paper_exit(position: Position, limit_price: float, reason: str) -> bool:
    """Paper-mode exit: a log line and NOTHING else.

    No exchange request and no DB write. A preview may be reading actual or legacy
    holdings. It must never mark one closed or record a realized result.
    """
    cents = int(round(limit_price * 100))
    get_trading_logger("paper_exit").info(
        f"PAPER: would sell {position.quantity} {position.side} {position.market_id} "
        f"at {cents}c ({reason})")
    return True


async def place_sell_limit_order(
    position: Position,
    limit_price: float,
    db_manager: DatabaseManager,
    kalshi_client: KalshiClient,
    order_out: Optional[Dict] = None,
    live: bool = False,
) -> bool:
    """
    Place a sell limit order to close an existing position.
    
    Args:
        position: The position to close
        limit_price: The limit price for the sell order (in dollars)
        db_manager: Database manager
        kalshi_client: Kalshi API client
        order_out: If given, filled with the order response so the caller can
            reconcile fills (see reconcile_exit_fill)
        live: must be True to send. False (default) refuses before any request.
    
    Returns:
        True if order placed successfully, False otherwise
    """
    logger = get_trading_logger("sell_limit_order")

    if (not isinstance(position, Position) or owner_managed(position)
            or position.live != 1 or position.status != "open" or type(position.id) is not int
            or position.side not in ("YES", "NO")):
        return False

    # Lowest-layer paper guard: no caller can send a sell without live=True.
    if live is not True:
        logger.warning(f"Not selling {position.market_id}: paper mode (live=False); "
                       f"no order sent.")
        return False

    try:
        # Convert price to cents for Kalshi API; round, since int() truncates
        # float error (0.29 * 100 == 28.999...) and would sell 1c low.
        limit_price_cents = int(round(limit_price * 100))
        if not 1 <= limit_price_cents <= 99:
            logger.warning(f"Not selling {position.market_id}: limit {limit_price_cents}c "
                           f"is outside 1-99c.")
            return False
        if _pending_coid(position.exit_order_id):
            logger.warning(f"Not selling {position.market_id}: exit {position.exit_order_id} "
                           f"has an unknown outcome and is not resolved yet.")
            return False
        if position.exit_order_id and not await _cancel_exit_above(
                position, limit_price_cents, kalshi_client, db_manager, logger):
            logger.warning(f"Not selling {position.market_id}: exit order "
                           f"{position.exit_order_id} is still being tracked.")
            return False

        # Never sell more than we hold on the exchange, net of our resting sells:
        # a DB row can outlive the contracts, and an oversell opens the other side.
        snapshot = replace(position)
        sellable = await _sellable_contracts(kalshi_client, snapshot.market_id, snapshot.side)
        if position != snapshot:
            return False
        if sellable is None:
            logger.warning(f"Not selling {position.market_id}: could not confirm held "
                           f"contracts or resting sells on the exchange.")
            return False
        units = min(hundredths(position.quantity), hundredths(sellable))
        count = units // 100 if units % 100 == 0 else units / 100
        if count <= 0:
            logger.warning(f"Not selling {position.market_id}: nothing sellable "
                           f"(held minus resting sells = {sellable}).")
            return False

        client_order_id = str(uuid.uuid4())
        
        # For sell orders, we need to use the opposite side logic:
        # - If we have YES position, we sell YES shares (action="sell", side="yes")
        # - If we have NO position, we sell NO shares (action="sell", side="no")
        side = position.side.lower()  # "YES" -> "yes", "NO" -> "no"
        
        order_params = {
            "ticker": position.market_id,
            "client_order_id": client_order_id,
            "side": side,
            "action": "sell",  # We're selling our existing position
            "count": count,
            "type_": "limit"
        }
        
        # Add the appropriate price parameter based on what we're selling
        if side == "yes":
            order_params["yes_price"] = limit_price_cents
        else:
            order_params["no_price"] = limit_price_cents
        
        # A durable, conditional claim must be visible before the network await.
        # Cancellation, process death and unverifiable replies leave it in place.
        marker = PENDING_EXIT_PREFIX + client_order_id
        if (position != snapshot or await db_manager.set_exit_order(
                snapshot.id, marker, None, expected=snapshot) is not True):
            return False
        if position != snapshot:
            return False
        position.exit_order_id = marker
        position.exit_order_filled = None
        position.exit_order_read_failures = 0
        claimed = replace(position)
        try:
            response = await kalshi_client.place_order(**order_params)
        except KalshiOrderOutcomeUnknown:
            logger.error("The exit outcome is unknown. The request remains pending.")
            return False
        except KalshiAPIError as exc:
            # Only definitive rejection responses release this exact claim.
            if exc.status_code in (400, 401, 403, 404, 422):
                await db_manager.set_exit_order(claimed.id, None, None, expected=claimed)
            return False
        if position != claimed:
            return False
        filled, remaining = sale_quantities(response, order_params)
        ioc = response.get("reduce_only_ioc", False)
        if filled:
            sale_price(response["order"], position.side, limit_price_cents / 100)
        if order_out is not None and (filled or remaining):
            # The tracking job supplies the exit reason when it finalizes the claim.
            order_out.update(response)
        else:
            reason = "partial IOC fill under risk halt" if ioc else "limit sale"
            result = await _book_sale(
                claimed, response["order"], filled, remaining, limit_price_cents / 100,
                db_manager, reason,
            )
            if result == "none":
                return False
        return filled == hundredths(position.quantity) if ioc else bool(filled or remaining)
    except Exception:
        logger.error("The sale could not be confirmed. Check pending claims before retrying.")
        return False


async def _cancel_exit_above(position: Position, limit_cents: int, kalshi_client: KalshiClient,
                             db_manager: DatabaseManager, logger) -> bool:
    """Cancel the tracked resting exit when it is priced above a new exit at ``limit_cents``.

    A GTC exit the market moved away from never fills, and while its id is stored
    every later exit is refused. Fills on it are booked first, then it is cancelled
    and read again so a fill that raced the cancel is booked too. True only when the
    order is gone, every fill is booked and the id is cleared; ``position`` is then
    refreshed in place from the DB (the caller books the new sell against it). Any
    read, cancel or booking problem returns False and leaves the id set.
    """
    if owner_managed(position):
        return False
    oid = position.exit_order_id

    async def refresh(expected_oid) -> bool:
        fresh = await db_manager.get_position_by_market_and_side(position.market_id,
                                                                 position.side)
        if (fresh is None or owner_managed(fresh) or fresh.id != position.id
                or fresh.exit_order_id != expected_oid or fresh.exit_order_read_failures):
            return False
        vars(position).update(vars(fresh))
        return True

    try:
        if not valid_order_id(oid):
            return False
        status, _, _, price = _exit_progress(await kalshi_client.get_order(oid), position, oid)
        cents = int(round(price * 100))
        if status != "resting" or cents <= limit_cents:
            return False
        if (await reconcile_resting_exit(position, kalshi_client, db_manager)
                not in ("unchanged", "shrunk") or not await refresh(oid)):
            return False
        logger.info(f"Cancelling exit {oid} on {position.market_id} at {cents}c: "
                    f"above the new exit at {limit_cents}c.")
        await kalshi_client.cancel_order(oid)
        return (await reconcile_resting_exit(position, kalshi_client, db_manager)
                in ("cleared", "shrunk") and await refresh(None))
    except Exception as e:
        logger.error(f"Exit {oid} on {position.market_id} not replaced ({e!r}).")
        return False


async def _sellable_contracts(kalshi_client: KalshiClient, ticker: str,
                              side: str) -> Optional[float]:
    """Subtract resting exposure in integer hundredths. Never size from a partial page."""
    logger = get_trading_logger("sellable_guard")
    try:
        if side.lower() not in ("yes", "no"):
            return None
        held = await kalshi_client._held_on_side(ticker, side)
        if type(held) not in (int, float):
            return None
        available = hundredths(held)
        page = await kalshi_client.get_orders(ticker=ticker, status="resting")
        for row in complete_rows(page, "orders", ticker):
            outcome = _order_outcome(row)
            if outcome is None:
                logger.error("Exit blocked by missing or contradictory outcome_side, book_side or side/action.")
                return None
            remaining = remaining_units(row)
            if outcome != side.lower():
                available -= remaining
        return max(0, available) / 100
    except Exception:
        logger.error("Exit blocked by incomplete inventory or resting order evidence.")
        return None


async def _read_ticker_state(kalshi_client: KalshiClient, ticker: str, logger):
    """Return a complete signed holding and resting totals, or preserve the local row."""
    try:
        positions = await kalshi_client.get_positions(ticker=ticker)
        units = position_units(positions, ticker, allow_empty=True)
        page = await kalshi_client.get_orders(ticker=ticker, status="resting")
        orders = complete_rows(page, "orders", ticker)
        remaining = sum(remaining_units(row) for row in orders)
        return units / 100, len(orders), remaining / 100
    except Exception:
        logger.error("Skipped stale row after an incomplete account read.")
        return None


STALE_FAILED_ROW_MINUTES = 10


async def reconcile_stale_failed_rows(db_manager: DatabaseManager, kalshi_client: KalshiClient,
                                      min_age_minutes: int = STALE_FAILED_ROW_MINUTES) -> int:
    """Void open ``live=0`` rows older than ``min_age_minutes`` that the exchange shows flat.

    Such rows come from an ambiguous failed buy and otherwise block their market
    and hold a position slot forever. Only GET requests are made. A row whose
    ticker shows a holding or a resting order is NOT adopted or marked live: one
    ERROR line names the ticker, side and exchange quantity and the row is left
    as is. A read failure also leaves the row open. Returns the number voided.
    """
    from datetime import timedelta
    logger = get_trading_logger("stale_failed_rows")
    voided = 0
    try:
        rows = await db_manager.get_open_non_live_positions()
    except Exception as e:
        logger.error(f"Stale-row pass skipped: could not read rows ({e}).")
        return 0
    cutoff = datetime.now() - timedelta(minutes=min_age_minutes)
    for row in rows:
        try:
            if row.id is None or owner_managed(row) or row.timestamp > cutoff:
                continue
            state = await _read_ticker_state(kalshi_client, row.market_id, logger)
            if state is None:
                continue  # unknown: leave open
            held, n_orders, resting_qty = state
            if held == 0 and not n_orders:
                if await db_manager.void_stale_entry(row) is True:
                    voided += 1
                    logger.info("Voided an unchanged stale reservation after a flat account read.")
            else:
                logger.error(
                    f"STALE FAILED ROW NOT RECONCILED: {row.market_id} side={row.side} "
                    f"exchange held={held:g} resting_orders={n_orders} resting_qty={resting_qty:g}; "
                    f"row {row.id} (live=0) left open for the owner.")
        except Exception as e:
            logger.error(f"Stale-row check failed for row {getattr(row, 'id', None)}: {e}")
    return voided


async def reconcile_exit_fill(position: Position, response: Dict, sell_ok: bool,
                              limit_price: float, db_manager: DatabaseManager,
                              reason: str) -> str:
    """Book a direct reply only against the persisted request for this open position."""
    coid = _pending_coid(position.exit_order_id)
    if not coid or owner_managed(position) or not isinstance(response, dict):
        return "none"
    ioc = response.get("reduce_only_ioc", False)
    if not sell_ok and not ioc:
        return "none"
    request = {
        "ticker": position.market_id, "client_order_id": coid,
        "side": position.side.lower(), "count": position.quantity,
    }
    try:
        # The initial confirmation used the exact submitted count. Here the
        # open row can be larger when some contracts were already encumbered.
        filled, remaining = sale_quantities(response, request, at_most=True)
        price = int(round(limit_price * 100)) / 100
        if 0 < filled < hundredths(position.quantity):
            reason = "partial IOC fill under risk halt" if ioc else f"partial fill ({reason})"
        return await _book_sale(
            position, response["order"], filled, remaining, price, db_manager, reason,
        )
    except (TypeError, ValueError, OverflowError):
        return "none"


_EXIT_READ_ALERT_EVERY = 3


async def _exit_read_failed(position: Position, db_manager: DatabaseManager, logger) -> str:
    """Count one bad read of the stored exit order. The id and fill baseline are kept.

    Dropping the id on failed reads would lose a fill that happened meanwhile (the DB
    still shows the contracts open and settlement would book them again). So the id is
    only cleared by a good read; here we retry next pass and shout every 3rd failure.
    """
    oid = position.exit_order_id
    failures = (position.exit_order_read_failures or 0) + 1
    if not await db_manager.set_exit_order(
            position.id, oid, position.exit_order_filled, failures, expected=position):
        return "unchanged"
    if failures % _EXIT_READ_ALERT_EVERY == 0:
        logger.error(f"Exit order {oid} on {position.market_id} unreadable {failures} times "
                     f"in a row: late fills of {oid} are NOT booked yet and new exits are "
                     f"blocked; still retrying, check the order on Kalshi.")
    return "unchanged"


# exit_order_id value for an exit sell whose POST outcome is unknown: the prefix
# plus its client_order_id. Kalshi order ids are UUIDs, so they never collide.
PENDING_EXIT_PREFIX = "coid:"


def _pending_coid(exit_order_id: Optional[str]) -> Optional[str]:
    """The client_order_id of a pending exit marker; None for a real order id or None."""
    if exit_order_id and exit_order_id.startswith(PENDING_EXIT_PREFIX):
        return exit_order_id[len(PENDING_EXIT_PREFIX):]
    return None


def _check_exit_identity(order: dict, position: Position, oid: str) -> None:
    """Never accept another order or an explicit direction that contradicts this sale."""
    if (not clean_response(order) or not valid_order_id(oid) or order.get("order_id") != oid
            or order.get("ticker") != position.market_id or position.side not in ("YES", "NO")):
        raise ValueError("Exit order identity mismatch")
    if any(k in order for k in ("outcome_side", "book_side", "side", "action")):
        expected = "no" if position.side == "YES" else "yes"
        if _order_outcome(order) != expected or str(order.get("action", "sell")).lower() != "sell":
            raise ValueError("Unexpected exit direction")


def _exit_progress(reply: dict, position: Position, oid: str):
    """Return verified status, cumulative fill, new quantity and price."""
    if not clean_response(reply):
        raise ValueError("Invalid order reply")
    order = reply["order"]
    _check_exit_identity(order, position, oid)
    for key in ("order_id", "ticker", "client_order_id", "status", "fill_count_fp", "fill_count"):
        if key in reply and reply[key] != order.get(key):
            raise ValueError("Conflicting exit reply")
    status = order["status"]
    if status not in ("resting", "canceled", "executed"):
        raise ValueError("Unknown exit status")
    raw = order[f"{position.side.lower()}_price_dollars"]
    if not isinstance(raw, str) or not re.fullmatch(r"0\.[0-9]{1,4}", raw) or float(raw) == 0:
        raise ValueError("Invalid exit price")
    if not isinstance(order["fill_count_fp"], str):
        raise ValueError("Expected a fixed-point fill count")
    filled = hundredths(order["fill_count_fp"])
    if "fill_count" in order and hundredths(order["fill_count"]) != filled:
        raise ValueError("Conflicting fill counts")
    prior = position.exit_order_filled
    delta = filled - (0 if prior is None else hundredths(prior))
    if not 0 <= delta <= hundredths(position.quantity):
        raise ValueError("Impossible exit fill")
    return status, filled / 100, delta / 100, float(raw)


async def _read_exit_order(oid: str, ticker: str, kalshi_client: KalshiClient) -> Dict:
    """Use the archive only after a definitive 404 on the order endpoint."""
    if not valid_order_id(oid):
        raise ValueError("Invalid exit identifier")
    try:
        return await kalshi_client.get_order(oid)
    except KalshiAPIError as e:
        if e.status_code != 404:
            raise
    return {"order": await archived_order(oid, ticker, kalshi_client)}


async def reconcile_resting_exit(position: Position, kalshi_client: KalshiClient,
                                 db_manager: DatabaseManager) -> str:
    """Book fills of the position's stored exit order since we last looked.

    Returns "closed", "shrunk", "cleared" (order done, nothing new filled),
    or "unchanged". A read or field problem books nothing, counts one failure and
    keeps the stored id and baseline for the next pass; only a good read clears it.
    """
    if owner_managed(position):
        return "unchanged"
    logger = get_trading_logger("exit_fill")
    coid = _pending_coid(position.exit_order_id)
    if coid:
        try:
            found = await find_order_by_request(coid, position.market_id, kalshi_client)
            _check_exit_identity(found, position, found["order_id"])
        except Exception:
            logger.error("Pending exit unresolved. New exits and settlement stay blocked.")
            return await _exit_read_failed(position, db_manager, logger)
        # Nothing of it was booked yet: track it from a zero baseline.
        if not await db_manager.set_exit_order(
                position.id, found["order_id"], 0.0, expected=position):
            return "unchanged"
        position.exit_order_id, position.exit_order_filled = found["order_id"], 0.0
        position.exit_order_read_failures = 0
        logger.info(f"Pending exit {coid} on {position.market_id} is order "
                    f"{found['order_id']}; reconciling it.")
    oid, ticker = position.exit_order_id, position.market_id
    try:
        reply = await _read_exit_order(oid, ticker, kalshi_client)
        status, filled, new, price = _exit_progress(reply, position, oid)
    except Exception:
        logger.error("Exit order unreadable or inconsistent. Position unchanged.")
        return await _exit_read_failed(position, db_manager, logger)
    done = status != "resting"
    if new == 0:
        if done:
            if not await db_manager.set_exit_order(position.id, None, None, expected=position):
                return "unchanged"
            logger.info(f"Exit order {oid} on {ticker} {status} with no new fill; cleared.")
            return "cleared"
        if position.exit_order_read_failures:
            await db_manager.set_exit_order(position.id, oid, position.exit_order_filled,
                                            expected=position)
        return "unchanged"
    log = TradeLog(market_id=ticker, side=position.side, entry_price=position.entry_price,
                   exit_price=price, quantity=new, pnl=(price - position.entry_price) * new,
                   entry_timestamp=position.timestamp, exit_timestamp=datetime.now(),
                   rationale=f"{position.rationale} | EXIT: resting exit {oid} filled later")
    if new >= round(position.quantity, 2):
        if not await db_manager.record_partial_exit(
                position.id, log, position.quantity, status="closed", expected=position,
                exit_order_id=None, exit_order_filled=None, exit_order_read_failures=0):
            return "unchanged"
        logger.info(f"Exit order {oid} on {ticker} filled; position closed.")
        return "closed"
    if not await db_manager.record_partial_exit(
            position.id, log, round(position.quantity - new, 2), expected=position,
            exit_order_id=None if done else oid, exit_order_filled=None if done else filled,
            exit_order_read_failures=0):
        return "unchanged"
    logger.info(f"Exit order {oid} on {ticker} filled {new} more; position shrunk.")
    return "shrunk"


# Threshold compares allow float error: (0.45 - 0.50) / 0.50 is
# -0.09999999999999998, which would miss an exact -10% stop.
_PCT_EPS = 1e-9


async def place_profit_taking_orders(
    db_manager: DatabaseManager,
    kalshi_client: KalshiClient,
    profit_threshold: float = 0.25,  # 25% profit target
    live: bool = False,
) -> Dict[str, int]:
    """
    Place sell limit orders for positions that have reached profit targets.
    
    Args:
        db_manager: Database manager
        kalshi_client: Kalshi API client
        profit_threshold: Minimum profit percentage to trigger sell order
    
    Returns:
        Dictionary with results: {'orders_placed': int, 'positions_processed': int}; paper mode adds 'simulated': int
        (live=False, the default, sends nothing and writes nothing: exits are log-only)
    """
    logger = get_trading_logger("profit_taking")
    
    results = {'orders_placed': 0, 'positions_processed': 0}
    
    try:
        # Get all open live positions
        positions = await db_manager.get_open_live_positions()
        
        if not positions:
            logger.info("No open positions to process for profit taking")
            return results
        
        logger.info(f"📊 Checking {len(positions)} positions for profit-taking opportunities")
        
        for position in positions:
            if owner_managed(position):
                continue
            try:
                results['positions_processed'] += 1
                
                # Get current market data
                market_response = await kalshi_client.get_market(position.market_id)
                market_data = market_response.get('market', {})
                
                if not market_data:
                    logger.warning(f"Could not get market data for {position.market_id}")
                    continue
                
                if str(market_data.get('status') or '').strip().lower() != 'active':
                    logger.info(f"Skipping {position.market_id}: market status "
                                f"{market_data.get('status')!r} is not active; no exit order.")
                    continue
                
                # Price the held side at its bid, what a sell can get. v2 sends
                # *_dollars fields only; there is no yes_price/no_price key.
                yes_bid, _, no_bid, _ = get_market_prices(market_data)
                current_price = yes_bid if position.side == "YES" else no_bid
                
                # Calculate current profit
                if current_price > 0:
                    profit_pct = (current_price - position.entry_price) / position.entry_price
                    unrealized_pnl = (current_price - position.entry_price) * position.quantity
                    
                    logger.debug(f"Position {position.market_id}: Entry=${position.entry_price:.3f}, Current=${current_price:.3f}, Profit={profit_pct:.1%}, PnL=${unrealized_pnl:.2f}")
                    
                    # Check if we should place a profit-taking sell order
                    if profit_pct >= profit_threshold - _PCT_EPS:
                        # Calculate sell limit price (slightly below current to ensure execution)
                        sell_price = current_price * 0.98  # 2% below current price for quick execution
                        
                        logger.info(f"💰 PROFIT TARGET HIT: {position.market_id} - {profit_pct:.1%} profit (${unrealized_pnl:.2f})")
                        
                        if not live:
                            if log_paper_exit(position, sell_price, "profit_take"):
                                results['simulated'] = results.get('simulated', 0) + 1
                            continue
                        # Place sell limit order
                        order = {}
                        success = await place_sell_limit_order(
                            position=position,
                            limit_price=sell_price,
                            db_manager=db_manager,
                            kalshi_client=kalshi_client,
                            order_out=order,
                            live=live,
                        )
                        # Logs the outcome; closes or shrinks the position only on a fill.
                        await reconcile_exit_fill(position, order, success, sell_price,
                                                  db_manager, "profit_take")
                        if order:
                            results['orders_placed'] += 1
                
            except Exception as e:
                logger.error(f"Error processing position {position.market_id} for profit taking: {e}")
                continue
        
        logger.info(f"🎯 Profit-taking summary: {results['orders_placed']} orders placed from {results['positions_processed']} positions")
        return results
        
    except Exception as e:
        logger.error(f"Error in profit-taking order placement: {e}")
        return results


async def place_stop_loss_orders(
    db_manager: DatabaseManager,
    kalshi_client: KalshiClient,
    stop_loss_threshold: float = -0.10,  # 10% stop loss
    live: bool = False,
) -> Dict[str, int]:
    """
    Place sell limit orders for positions that need stop-loss protection.
    
    Args:
        db_manager: Database manager
        kalshi_client: Kalshi API client
        stop_loss_threshold: Maximum loss percentage before triggering stop loss
    
    Returns:
        Dictionary with results: {'orders_placed': int, 'positions_processed': int}; paper mode adds 'simulated': int
        (live=False, the default, sends nothing and writes nothing: exits are log-only)
    """
    logger = get_trading_logger("stop_loss_orders")
    
    results = {'orders_placed': 0, 'positions_processed': 0}
    
    try:
        # Get all open live positions
        positions = await db_manager.get_open_live_positions()
        
        if not positions:
            logger.info("No open positions to process for stop-loss orders")
            return results
        
        logger.info(f"🛡️ Checking {len(positions)} positions for stop-loss protection")
        
        for position in positions:
            if owner_managed(position):
                continue
            try:
                results['positions_processed'] += 1
                
                # Get current market data
                market_response = await kalshi_client.get_market(position.market_id)
                market_data = market_response.get('market', {})
                
                if not market_data:
                    logger.warning(f"Could not get market data for {position.market_id}")
                    continue
                
                if str(market_data.get('status') or '').strip().lower() != 'active':
                    logger.info(f"Skipping {position.market_id}: market status "
                                f"{market_data.get('status')!r} is not active; no exit order.")
                    continue
                
                # Price the held side at its bid, what a sell can get. v2 sends
                # *_dollars fields only; there is no yes_price/no_price key.
                yes_bid, _, no_bid, _ = get_market_prices(market_data)
                current_price = yes_bid if position.side == "YES" else no_bid
                
                # Calculate current loss
                if current_price > 0:
                    loss_pct = (current_price - position.entry_price) / position.entry_price
                    unrealized_pnl = (current_price - position.entry_price) * position.quantity
                    
                    # Check if we need stop-loss protection
                    if loss_pct <= stop_loss_threshold + _PCT_EPS:  # Negative loss percentage
                        # Sell at the bid (marketable). A price off entry rests above
                        # the bid after a gap, never fills, and blocks later exits.
                        stop_price = current_price
                        
                        logger.info(f"🛡️ STOP LOSS TRIGGERED: {position.market_id} - {loss_pct:.1%} loss (${unrealized_pnl:.2f})")
                        
                        if not live:
                            if log_paper_exit(position, stop_price, "stop_loss"):
                                results['simulated'] = results.get('simulated', 0) + 1
                            continue
                        # Place stop-loss sell order
                        order = {}
                        success = await place_sell_limit_order(
                            position=position,
                            limit_price=stop_price,
                            db_manager=db_manager,
                            kalshi_client=kalshi_client,
                            order_out=order,
                            live=live,
                        )
                        # Logs the outcome; closes or shrinks the position only on a fill.
                        await reconcile_exit_fill(position, order, success, stop_price,
                                                  db_manager, "stop_loss")
                        if order:
                            results['orders_placed'] += 1
                
            except Exception as e:
                logger.error(f"Error processing position {position.market_id} for stop loss: {e}")
                continue
        
        logger.info(f"🛡️ Stop-loss summary: {results['orders_placed']} orders placed from {results['positions_processed']} positions")
        return results
        
    except Exception as e:
        logger.error(f"Error in stop-loss order placement: {e}")
        return results

"""
Trade Execution Job

This job takes a position and executes it as a trade.
"""
import math
import uuid
from dataclasses import replace
from datetime import datetime
from decimal import Decimal, ROUND_DOWN
from typing import Optional, Dict

from kalshi_toolbox.config.trading_mode import entry_mode, run_blocks_write, trading_scope
from kalshi_toolbox.utils.database import DatabaseManager, Position, TradeLog
from kalshi_toolbox.jobs.exit_review import read_exit_order, reconcile_claim
from kalshi_toolbox.utils.logging_setup import get_trading_logger
from kalshi_toolbox.clients.kalshi_client import (
    KalshiClient, KalshiOrderBlocked, build_order_v2_payload, order_definitely_rejected,
)
from kalshi_toolbox.utils.market_prices import get_market_prices, is_tradeable_market
from kalshi_toolbox.utils.balances import amount_cents, fixed_count
from kalshi_toolbox.utils.entry_receipts import EntryReceipt, entry_receipt
from kalshi_toolbox.utils.exit_receipts import (
    PENDING_EXIT_PREFIX, ExitIntent, ExitReceipt, contracts, direct_exit,
)
from kalshi_toolbox.utils.fees import affordable_contracts
from kalshi_toolbox.utils.order_evidence import (
    find_order_by_request, identifier, side_limit,
    verify_identity, verify_progress, verify_quantity,
)
from kalshi_toolbox.utils.pagination import fetch_all_pages


async def process_candidate(
    position: Position, live_mode: bool, db_manager: DatabaseManager, kalshi_client: KalshiClient
) -> Optional[bool]:
    """Reserve a row only for a real attempt. None means skipped before dispatch."""
    if type(live_mode) is not bool or entry_mode() is not live_mode:
        return None
    if live_mode:
        position.id = await db_manager.add_position(position)
        # Leave a reserved row intact on interruption, just like a failed buy.
        if not position.id or entry_mode() is not True:
            return None
    with trading_scope(live_mode):
        return await execute_position(position, live_mode, db_manager, kalshi_client)


async def execute_position(
    position: Position, 
    live_mode: bool, 
    db_manager: DatabaseManager, 
    kalshi_client: KalshiClient
) -> bool:
    """
    Executes a single trade position.
    
    Args:
        position: The position to execute.
        live_mode: Whether to execute a live or simulated trade.
        db_manager: The database manager instance.
        kalshi_client: The Kalshi client instance.
        
    Returns:
        True for a recorded fill (including a partial one) or a new preview.
        False also covers unknown outcomes. Never resubmit on this return value.
    """
    logger = get_trading_logger("trade_execution")
    if type(live_mode) is not bool or (live_mode and run_blocks_write()):
        logger.error("Invalid trade mode. Entry skipped.")
        return False
    
    if live_mode:
        if (position.live or position.status != "open" or not position.id
                or position.side not in ("YES", "NO")
                or type(position.quantity) is not int or position.quantity < 1
                or type(position.entry_price) not in (int, float)
                or not 0 < position.entry_price < 1):
            logger.warning("Skipping invalid or already active entry")
            return False
        side = position.side.lower()
        client_id = str(uuid.uuid4())
        try:
            market = (await kalshi_client.get_market(position.market_id))["market"]
            if market.get("status") not in ("active", "open") or not is_tradeable_market(market):
                return False
            if market.get("ticker", position.market_id) != position.market_id:
                return False
            _, yes_ask, _, no_ask = get_market_prices(market)
            ask = Decimal(str(yes_ask if side == "yes" else no_ask))
            # A refreshed ask is not permission to spend above the evaluated
            # price. This path only supports whole-cent limits.
            if (not 0 < ask < 1 or ask > Decimal(str(position.entry_price))
                    or ask * 100 != int(ask * 100)):
                logger.warning("Entry ask no longer fits the evaluated limit")
                return False
            cents = int(ask * 100)
            cash = amount_cents(await kalshi_client.get_balance(), "balance")
            if position.quantity > affordable_contracts(cash, cents):
                logger.warning("Entry exceeds available cash including estimated fee")
                return False
            request = dict(
                ticker=position.market_id, client_order_id=client_id, side=side, action="buy",
                count=position.quantity, type_="market", **{side + "_price": cents},
            )
            submitted = build_order_v2_payload(**request)
            if run_blocks_write() or not await db_manager.begin_entry(position, client_id, cents):
                logger.warning("Entry has changed or is already claimed. Check receipts.")
                return False
        except Exception:
            logger.error("Could not verify the entry or record its intent. No order sent.")
            return False

        try:
            if run_blocks_write():
                raise KalshiOrderBlocked("Mode changed before entry dispatch")
            response = await kalshi_client.place_order(**request)
            receipt = entry_receipt(response, submitted=submitted)
        except Exception as exc:
            receipt = EntryReceipt("rejected" if order_definitely_rejected(exc) else "review")

        try:
            await db_manager.finish_entry(position.id, client_id, receipt)
        except Exception:
            logger.error("Entry receipt could not be committed. Reconcile before retrying.")
            return False
        if receipt.state in ("partial", "filled"):
            position.quantity = float(receipt.fill_count)
            position.entry_price = float(receipt.average_price)
            position.live = True
            logger.info("Confirmed %s entry using the exchange fill count and price", receipt.state)
            return True
        if receipt.state == "review":
            logger.error("Entry outcome unknown. Check the recorded client ID before retrying.")
        else:
            logger.info("Entry %s. No confirmed fill.", receipt.state)
        return False
    else:
        try:
            saved = await db_manager.record_entry_preview(position)
        except Exception:
            logger.error("Could not save the paper preview. No order sent.")
            return False
        if saved:
            logger.info("Paper preview saved. No order or fill recorded.")
        return saved


def _filled_count(order: Dict) -> float:
    """Conservative display for the bulk command. Never used to record sales."""
    from kalshi_toolbox.utils.direct_receipts import reported_count

    try:
        return float(reported_count(order, "fill_count") or 0)
    except (ValueError, TypeError):
        return 0.0


def log_paper_exit(position: Position, limit_price: float, reason: str) -> bool:
    """Paper-mode exit: a log line and NOTHING else.

    Older versions also assigned live=1 to simulated entries. An ambiguous
    row may be real, so never close it or record P&L in paper mode.
    """
    get_trading_logger("paper_exit").info("Paper exit preview. Position unchanged.")
    return True


async def place_sell_limit_order(
    position: Position,
    limit_price: float,
    db_manager: DatabaseManager,
    kalshi_client: KalshiClient,
    order_out: Optional[Dict] = None,
    live: bool = False,
    *,
    reason: str = "sell",
) -> bool:
    """Claim one exit, dispatch once and persist only verified execution evidence.

    A False result can include a partial IOC or an unknown outcome. Never
    resubmit based on this boolean. Only a committed acknowledgement reaches
    order_out. This local claim cannot establish ownership on a shared account.
    """
    logger = get_trading_logger("sell_limit_order")
    if live is not True or run_blocks_write() or (order_out is not None and (type(order_out) is not dict or order_out)):
        return False

    try:
        if (type(limit_price) not in (int, float, Decimal) or not 0 < limit_price < 1
                or position.side not in ("YES", "NO") or position.status != "open"
                or type(position.live) not in (bool, int) or position.live != 1
                or type(position.id) is not int or position.id < 1):
            return False
        cents = Decimal(str(limit_price)) * 100
        if cents != int(cents) or not 1 <= cents <= 99:
            return False
        identifier(position.market_id)
        if position.exit_order_id is not None:
            if (position.exit_request_id is not None or _pending_coid(position.exit_order_id)
                    or not await _cancel_exit_above(
                        position, int(cents), kalshi_client, db_manager, logger)):
                return False

        snapshot = replace(position)
        sellable = await _sellable_contracts(kalshi_client, snapshot.market_id, snapshot.side)
        if sellable is None or sellable <= 0:
            logger.warning("Exit refused. No verified quantity available.")
            return False
        count = min(contracts(snapshot.quantity), Decimal(str(sellable)).quantize(
            Decimal("0.01"), rounding=ROUND_DOWN))
        intent = ExitIntent(str(uuid.uuid4()), count, int(cents))
        pending = intent.pending(snapshot)
        side = snapshot.side.lower()
        request = dict(
            ticker=snapshot.market_id, client_order_id=intent.client_id, side=side,
            action="sell", count=float(count), type_="limit", **{side + "_price": int(cents)},
        )
        submitted = build_order_v2_payload(**request)
        if fixed_count(submitted["count"]) != count:
            return False
        if run_blocks_write() or await db_manager.begin_exit(snapshot, intent) is not True:
            logger.warning("Exit refused. Position changed or already claimed.")
            return False
    except Exception:
        logger.error("Could not establish the exit claim. No new sell sent.")
        return False

    try:
        if run_blocks_write():
            raise KalshiOrderBlocked("Mode changed before exit dispatch")
        response = await kalshi_client.place_order(**request)
    except Exception as exc:
        if order_definitely_rejected(exc):
            try:
                await db_manager.finish_exit(pending, intent, ExitReceipt.rejected())
            except Exception:
                logger.error("Exit refusal could not be recorded. Review the pending request.")
        else:
            logger.error("Exit acknowledgement uncertain. The original request stays pending.")
        return False

    try:
        receipt = direct_exit(response, submitted)
        if await db_manager.finish_exit(pending, intent, receipt, reason) is not True:
            logger.warning("Position changed before exit confirmation. Review the ledger.")
            return False
    except Exception:
        logger.error("Exit could not be verified or committed. Check the original request.")
        return False

    if order_out is not None:
        order_out.update(response)
    complete = receipt.filled == contracts(snapshot.quantity)
    if receipt.filled and not complete:
        logger.warning("Partial sale recorded. The unsold quantity remains open.")
    return complete if receipt.ioc else bool(receipt.filled or receipt.remaining)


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
    oid = position.exit_order_id

    async def refresh(expected_oid) -> bool:
        fresh = await db_manager.get_position_by_market_and_side(position.market_id,
                                                                 position.side)
        if (fresh is None or fresh.id != position.id or fresh.exit_order_id != expected_oid
                or fresh.exit_order_read_failures):
            return False
        vars(position).update(vars(fresh))
        return True

    try:
        side = position.side.lower()
        order = (await kalshi_client.get_order(identifier(oid)))["order"]
        if verify_identity(order, position.market_id, side, "sell") != oid:
            return False
        baseline = fixed_count(str(
            0 if position.exit_order_filled is None else position.exit_order_filled
        ))
        maximum = fixed_count(str(position.quantity)) + baseline
        seen = verify_quantity(order, maximum, allow_resting=True)
        if seen < baseline:
            return False
        price = side_limit(order, side)
        cents = price * 100
        if order["status"] != "resting" or cents <= limit_cents:
            return False
        if (await reconcile_resting_exit(position, kalshi_client, db_manager,
                                         observed_limit=price, observed_count=seen)
                not in ("unchanged", "shrunk") or not await refresh(oid)):
            return False
        if run_blocks_write():
            return False
        logger.info("Requesting replacement of an older exit.")
        await kalshi_client.cancel_order(oid)
        return (await reconcile_resting_exit(position, kalshi_client, db_manager,
                                             observed_limit=price, observed_count=seen)
                in ("cleared", "shrunk") and await refresh(None))
    except Exception:
        logger.error("Exit replacement stopped. Verify the existing order.")
        return False


def _order_outcome(o: Dict) -> Optional[str]:
    """Outcome ('yes'/'no') a resting order is positioned for; None if unreadable.

    Kalshi's Order schema: outcome_side ("buy-yes and sell-no produce 'yes';
    buy-no and sell-yes produce 'no'"), book_side ('bid' = yes, 'ask' = no), and
    the deprecated side + action (https://docs.kalshi.com/api-reference/orders/get-orders).
    """
    outcome = str(o.get("outcome_side") or "").lower()
    if outcome in ("yes", "no"):
        return outcome
    book = str(o.get("book_side") or "").lower()
    if book in ("bid", "ask"):
        return "yes" if book == "bid" else "no"
    side, action = str(o.get("side") or "").lower(), str(o.get("action") or "").lower()
    if side in ("yes", "no") and action in ("buy", "sell"):
        return side if action == "buy" else ("no" if side == "yes" else "yes")
    return None


async def _sellable_contracts(kalshi_client: KalshiClient, ticker: str,
                              side: str) -> Optional[float]:
    """Contracts held on ``side`` of ``ticker`` minus our resting orders against it.

    A resting order counts against a YES holding when it is positioned for NO
    (sell YES, or buy NO, which nets the same contracts), and vice versa. None
    when an exchange read fails or a resting order can't be read, so the caller
    sends nothing (fail closed); an unreadable order is logged by its fields.
    """
    from kalshi_toolbox.utils.pagination import fetch_all_pages

    logger = get_trading_logger("sellable_guard")
    held = await kalshi_client._held_on_side(ticker, side)
    if type(held) not in (int, float, Decimal) or not math.isfinite(held) or held < 0:
        logger.error("Exit blocked because the holding could not be verified.")
        return None
    try:
        orders = await fetch_all_pages(
            kalshi_client.get_orders, "orders", page_size=None, ticker=ticker, status="resting"
        )
    except Exception as e:
        logger.error(f"Exit blocked on {ticker}: resting-orders read failed ({e}).")
        return None
    against = "no" if side.lower() == "yes" else "yes"
    resting = Decimal(0)
    for o in orders:
        if not isinstance(o, dict) or not isinstance(o.get("ticker"), str) or not o["ticker"].strip():
            logger.error(f"Exit blocked on {ticker}: unidentified resting order.")
            return None
        if o["ticker"] != ticker:
            continue
        outcome = _order_outcome(o)
        if outcome is None:
            logger.error(f"Exit blocked on {ticker}: resting order {o.get('order_id')} has no "
                         f"readable outcome_side, book_side or side+action; keys={sorted(o)}.")
            return None
        if outcome != against:
            continue
        try:
            left = fixed_count(str(o.get("remaining_count_fp", o.get("remaining_count"))))
        except ValueError:
            logger.error("Exit blocked because a resting order has an unreadable quantity.")
            return None
        resting += left
    return float(Decimal(str(held)) - resting)


async def _read_ticker_state(kalshi_client: KalshiClient, ticker: str, logger):
    """GET-only read of what the exchange shows on ``ticker``.

    Returns ``(held_signed, resting_orders, resting_qty)`` or None when any read
    fails or is unreadable. Callers treat None as "unknown" and change nothing.
    """
    try:
        rows = await fetch_all_pages(
            kalshi_client.get_positions, "market_positions", ticker=ticker, page_size=None
        )
        if any(not isinstance(r, dict) or not isinstance(r.get("ticker"), str)
               or not r["ticker"].strip() for r in rows):
            return None
        mine = [r for r in rows if r["ticker"] == ticker]
        if len(mine) > 1:
            logger.error(f"{ticker}: {len(mine)} position rows.")
            return None
        if mine and isinstance(mine[0]["position_fp"], bool):
            return None
        held = float(mine[0]["position_fp"]) if mine else 0.0
        if not math.isfinite(held):
            logger.error(f"{ticker}: exchange position {held!r} is not finite.")
            return None
        orders = await fetch_all_pages(
            kalshi_client.get_orders, "orders", ticker=ticker, status="resting", page_size=None
        )
        n, qty = 0, 0.0
        for o in orders:
            if isinstance(o, dict) and isinstance(o.get("ticker"), str) and o["ticker"].strip() and o["ticker"] != ticker:
                continue
            n += 1  # an unreadable entry still counts as an order
            for key in ("remaining_count_fp", "remaining_count"):
                try:
                    q = float(o.get(key))  # type: ignore[union-attr]
                except (TypeError, ValueError, AttributeError):
                    continue
                if math.isfinite(q):
                    qty += q
                break
        return held, n, qty
    except Exception as e:
        logger.error(f"{ticker}: exchange read failed ({e}).")
        return None


STALE_FAILED_ROW_MINUTES = 10


async def reconcile_stale_failed_rows(db_manager: DatabaseManager, kalshi_client: KalshiClient,
                                      min_age_minutes: int = STALE_FAILED_ROW_MINUTES) -> int:
    """Void open ``live=0`` rows older than ``min_age_minutes`` that the exchange shows flat.

    Such rows come from an ambiguous failed buy and otherwise block their market
    and hold a position slot forever. Only GET requests are made. A row whose
    ticker shows a holding or a resting order is NOT adopted or marked live: one
    ERROR line flags it for review. Read failures and pending or ambiguous
    receipts also leave the row open. Returns the number voided.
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
            if row.id is None or row.timestamp > cutoff:
                continue
            state = await _read_ticker_state(kalshi_client, row.market_id, logger)
            if state is None:
                continue  # unknown: leave open
            held, n_orders, resting_qty = state
            if held == 0 and not n_orders:
                if await db_manager.void_stale_entry(row.id):
                    voided += 1
                    logger.info(f"Voided stale failed row {row.id} on {row.market_id}: exchange flat.")
                else:
                    logger.warning("Stale entry changed or has an unresolved receipt. Review manually.")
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
    """Compatibility read only. place_sell_limit_order now commits before return.

    Never use a caller-supplied fill count, limit or success flag to write a
    sale. Use reconcile_resting_exit to check later exchange evidence.
    """
    if not isinstance(response, dict) or not isinstance(order := response.get("order", response), dict):
        return "none"
    try:
        saved = await db_manager.get_exit_receipt(identifier(order.get("client_order_id")))
        if (not saved or saved["position_id"] != position.id
                or saved["order_id"] != identifier(order.get("order_id"))):
            return "none"
        filled = fixed_count(saved["filled"])
        if filled:
            return "filled" if filled == fixed_count(saved["starting_quantity"]) else "partial"
        return "resting" if saved["state"] == "resting" else "none"
    except Exception:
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
        position.id, oid, position.exit_order_filled, failures, expected=position
    ):
        return "stale"
    if failures % _EXIT_READ_ALERT_EVERY == 0:
        logger.error(f"Exit order {oid} on {position.market_id} unreadable {failures} times "
                     f"in a row: late fills of {oid} are NOT booked yet and new exits are "
                     f"blocked; still retrying, check the order on Kalshi.")
    return "unchanged"


def _pending_coid(exit_order_id: Optional[str]) -> Optional[str]:
    """The client_order_id of a pending exit marker; None for a real order id or None."""
    if exit_order_id and exit_order_id.startswith(PENDING_EXIT_PREFIX):
        return exit_order_id[len(PENDING_EXIT_PREFIX):]
    return None


async def reconcile_resting_exit(position: Position, kalshi_client: KalshiClient,
                                 db_manager: DatabaseManager, *,
                                 observed_limit: Optional[Decimal] = None,
                                 observed_count: Decimal = Decimal(0)) -> str:
    """Book fills of the position's stored exit order since we last looked.

    Returns "closed", "shrunk", "cleared" (order done, nothing new filled),
    "unchanged" or "stale" (another writer changed the position). A read or
    field problem books nothing, counts one failure and
    keeps the stored id and baseline for the next pass; only a good read clears it.
    """
    logger = get_trading_logger("exit_fill")
    ticker, side = position.market_id, position.side.lower()
    if position.exit_request_id is not None:
        try:
            return await reconcile_claim(position, kalshi_client, db_manager)
        except Exception:
            logger.error("Incomplete or conflicting exit history. The request remains on hold.")
            return await _exit_read_failed(position, db_manager, logger)
    try:
        stored = identifier(position.exit_order_id)
        coid = _pending_coid(stored)
        baseline = fixed_count(str(
            0 if position.exit_order_filled is None else position.exit_order_filled
        ))
        quantity = fixed_count(str(position.quantity))
        if quantity <= 0:
            raise ValueError("no open position")
        found = None
        oid = stored
        if coid is not None:
            # Even complete empty lists cannot prove a timed-out exit failed.
            # Never swap the pending request for an unverified order ID.
            found = await find_order_by_request(coid, ticker, kalshi_client)
            if found is None or baseline:
                raise ValueError("unverified pending exit")
            oid = verify_identity(found, ticker, side, "sell")
            if oid.startswith(PENDING_EXIT_PREFIX):
                raise ValueError("reserved order ID")
        order = (await read_exit_order(oid, ticker, kalshi_client))["order"]
        if verify_identity(order, ticker, side, "sell") != oid:
            raise ValueError("wrong exit order")
        total = verify_quantity(order, baseline + quantity, allow_resting=True)
        limit = side_limit(order, side)
        status = order["status"]
        if total < max(baseline, observed_count):
            raise ValueError("inconsistent fill progression")
        if observed_limit is not None and limit != observed_limit:
            raise ValueError("order price changed")
        if found is not None:
            if order.get("client_order_id") != coid:
                raise ValueError("wrong request")
            verify_progress(found, order, baseline + quantity, total, side)
        filled, price, new = float(total), float(limit), float(total - baseline)
    except Exception:
        logger.error("Exit receipt could not be verified. Position unchanged.")
        return await _exit_read_failed(position, db_manager, logger)
    done = status != "resting"
    if new == 0:
        if done:
            if not await db_manager.set_exit_order(position.id, None, None, expected=position):
                return "stale"
            logger.info(f"Exit order {oid} on {ticker} {status} with no new fill; cleared.")
            return "cleared"
        if coid is not None or position.exit_order_read_failures:
            if not await db_manager.set_exit_order(position.id, oid, filled, expected=position):
                return "stale"
        return "unchanged"
    log = TradeLog(market_id=ticker, side=position.side, entry_price=position.entry_price,
                   exit_price=price, quantity=new, pnl=(price - position.entry_price) * new,
                   entry_timestamp=position.timestamp, exit_timestamp=datetime.now(),
                   rationale=f"{position.rationale} | EXIT: resting exit {oid} filled later")
    complete = total - baseline == quantity
    updated = await db_manager.record_partial_exit(
        position.id, log, position.quantity if complete else float(quantity - (total - baseline)),
        status="closed" if complete else "open", expected=position,
        exit_order_id=None if done else oid, exit_order_filled=None if done else filled,
        exit_order_read_failures=0,
    )
    if not updated:
        logger.warning("Exit review stopped. Another writer changed the position.")
        return "stale"
    if complete:
        logger.info(f"Exit order {oid} on {ticker} filled; position closed.")
        return "closed"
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
    if type(live) is not bool or (live and run_blocks_write()):
        return results
    
    try:
        # Get all open live positions
        positions = await db_manager.get_open_live_positions()
        
        if not positions:
            logger.info("No open positions to process for profit taking")
            return results
        
        logger.info(f"📊 Checking {len(positions)} positions for profit-taking opportunities")
        
        for position in positions:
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
                        sell_price = round(current_price * 0.98, 2)  # 2% below current price for quick execution
                        
                        logger.info(f"💰 PROFIT TARGET HIT: {position.market_id} - {profit_pct:.1%} profit (${unrealized_pnl:.2f})")
                        
                        if not live:
                            if log_paper_exit(position, sell_price, "profit_take"):
                                results['simulated'] = results.get('simulated', 0) + 1
                            continue
                        # Place sell limit order
                        order = {}
                        await place_sell_limit_order(
                            position=position,
                            limit_price=sell_price,
                            db_manager=db_manager,
                            kalshi_client=kalshi_client,
                            order_out=order,
                            live=live, reason="profit_take",
                        )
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
    if type(live) is not bool or (live and run_blocks_write()):
        return results
    
    try:
        # Get all open live positions
        positions = await db_manager.get_open_live_positions()

        if not positions:
            logger.info("No open positions to process for stop-loss orders")
            return results
        
        logger.info(f"🛡️ Checking {len(positions)} positions for stop-loss protection")
        
        for position in positions:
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
                        await place_sell_limit_order(
                            position=position,
                            limit_price=stop_price,
                            db_manager=db_manager,
                            kalshi_client=kalshi_client,
                            order_out=order,
                            live=live, reason="stop_loss",
                        )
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

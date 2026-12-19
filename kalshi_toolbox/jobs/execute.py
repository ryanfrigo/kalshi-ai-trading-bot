"""
Trade Execution Job

This job takes a position and executes it as a trade.
"""
import asyncio
import math
import uuid
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from typing import Awaitable, Optional, Dict

from kalshi_toolbox.config.trading_mode import (
    entry_mode, run_blocks_write, stop_current_run, trading_scope,
)
from kalshi_toolbox.utils.database import DatabaseManager, Position, TradeLog
from kalshi_toolbox.jobs.exit_review import legacy_sale_proceeds, read_exit_order, reconcile_claim
from kalshi_toolbox.utils.logging_setup import EXIT_READ_ALERT, RESTING_UNVERIFIED, get_trading_logger
from kalshi_toolbox.clients.kalshi_client import (
    KalshiClient, KalshiOrderBlocked, build_order_v2_payload, order_definitely_rejected,
)
from kalshi_toolbox.utils.market_quote import (
    ExitBid, confirm_exit_bid, fetch_active_quote, fetch_entry_ask,
)
from kalshi_toolbox.utils.balances import amount_cents, fixed_count, money_math, whole_cent_limit
from kalshi_toolbox.utils.entry_receipts import EntryReceipt, entry_receipt
from kalshi_toolbox.utils.exit_receipts import (
    PENDING_EXIT_PREFIX, ExitIntent, ExitReceipt, contracts, direct_exit,
)
from kalshi_toolbox.utils.fees import affordable_contracts
from kalshi_toolbox.utils.exposure import available_to_sell, matches_market, position_for, resting_terms
from kalshi_toolbox.utils.order_evidence import (
    direction, find_order_by_request, identifier, order_path_id, position_size, side_limit,
    verify_identity, verify_progress, verify_quantity,
)
from kalshi_toolbox.utils.pagination import fetch_all_pages


def _entry_candidate(position: Position, *, reserved: bool) -> bool:
    """Only a fresh directional proposal can be promoted into a buy request."""
    if (
        not isinstance(position, Position)
        or (reserved and (type(position.id) is not int or not 0 < position.id < 2**63))
        or (not reserved and position.id is not None)
        or type(position.live) not in (bool, int) or position.live != 0
        or position.status != "open" or not isinstance(position.timestamp, datetime)
        or position.side not in ("YES", "NO")
        or type(position.quantity) is not int or not 0 < position.quantity < 10**17
        or type(position.entry_price) not in (int, float) or not 0 < position.entry_price < 1
        or any(value is not None for value in (
            position.exit_order_id, position.exit_request_id,
            position.exit_order_filled, position.exit_order_read_failures,
        ))
    ):
        return False
    try:
        order_path_id(position.market_id)
    except ValueError:
        return False
    return True


async def _record_order_change(write: Awaitable[bool]) -> bool:
    """A cancelled write might still commit. Require an explicit confirmation."""
    confirmed = False
    try:
        confirmed = await write is True
        return confirmed
    finally:
        if not confirmed:
            stop_current_run()


async def process_candidate(
    position: Position, live_mode: bool, db_manager: DatabaseManager, kalshi_client: KalshiClient
) -> Optional[bool]:
    """Reserve a row only for a real attempt. None means skipped before dispatch."""
    if type(live_mode) is not bool or entry_mode() is not live_mode:
        return None
    if live_mode:
        if not _entry_candidate(position, reserved=False):
            return None
        proposal = replace(position)
        row_id = await db_manager.add_position(proposal, reserve_market=True)
        # Leave a reserved row intact on interruption, just like a failed buy.
        if (type(row_id) is not int or row_id < 1 or entry_mode() is not True
                or position != proposal or not _entry_candidate(position, reserved=False)):
            return None
        position.id = row_id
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
        if not _entry_candidate(position, reserved=True):
            logger.warning("Skipping invalid or already active entry")
            return False
        snapshot = replace(position)
        side = snapshot.side.lower()
        client_id = str(uuid.uuid4())
        try:
            ask = await fetch_entry_ask(kalshi_client, snapshot.market_id, side)
            cents = ask.cents
            if (cents > money_math().multiply(Decimal(str(snapshot.entry_price)), 100)
                    or snapshot.quantity > ask.size):
                logger.warning("Entry no longer fits the evaluated price or displayed size")
                return False
            cash = amount_cents(await kalshi_client.get_balance(), "balance")
            if snapshot.quantity > affordable_contracts(cash, cents):
                logger.warning("Entry exceeds available cash including estimated fee")
                return False
            request = dict(
                ticker=snapshot.market_id, client_order_id=client_id, side=side, action="buy",
                count=snapshot.quantity, type_="market", **{side + "_price": cents},
            )
            submitted = build_order_v2_payload(**request)
            if (run_blocks_write() or not ask.quote.current()
                    or position != snapshot or not _entry_candidate(position, reserved=True)
                    or not await _record_order_change(db_manager.begin_entry(snapshot, client_id, cents))):
                logger.warning("Entry has changed or is already claimed. Check receipts.")
                return False
        except Exception:
            logger.error("Could not verify the entry or record its intent. No order sent.")
            return False

        try:
            if run_blocks_write():
                raise KalshiOrderBlocked("Mode changed before entry dispatch")
            if (position != snapshot or not _entry_candidate(position, reserved=True)
                    or not ask.quote.current()):
                raise KalshiOrderBlocked("Entry changed or quote expired before dispatch")
            response = await kalshi_client.place_order(**request, guarded_quote=ask.quote)
            receipt = entry_receipt(response, submitted=submitted)
        except asyncio.CancelledError:
            stop_current_run()
            raise
        except Exception as exc:
            receipt = EntryReceipt("rejected" if order_definitely_rejected(exc) else "review")

        if receipt.state == "review":
            stop_current_run()
        try:
            if not await _record_order_change(db_manager.finish_entry(
                snapshot.id, client_id, receipt, expected=snapshot, limit_cents=cents,
            )):
                logger.error("Entry receipt not confirmed. Review the original request.")
                return False
        except Exception:
            stop_current_run()
            logger.error("Entry receipt could not be committed. Reconcile before retrying.")
            return False
        if receipt.state in ("partial", "filled"):
            if position != snapshot or not _entry_candidate(position, reserved=True):
                stop_current_run()
                logger.error("Fill recorded for the original claim. Reload the changed position.")
                return False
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
    bid: ExitBid | None = None,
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
        cents = whole_cent_limit(limit_price)
        if (cents is None
                or position.side not in ("YES", "NO") or position.status != "open"
                or type(position.live) not in (bool, int) or position.live != 1
                or type(position.id) is not int or position.id < 1):
            return False
        identifier(position.market_id)
        if position.exit_order_id is not None:
            # A stored ID cannot establish exclusive ownership. Reconciliation
            # is a separate GET-only pass, never a side effect of selling.
            logger.warning("Exit already tracked. Review the existing order before any new sale.")
            return False

        snapshot = replace(position)
        side = snapshot.side.lower()
        if bid is not None and (
            bid.quote.ticker != snapshot.market_id or not bid.quote.current()
            or bid.cents != cents or whole_cent_limit(bid.quote.at_touch(side, "sell")) != cents
            or bid.size != (bid.quote.bid_size if side == "yes" else bid.quote.ask_size)
        ):
            return False
        sellable = await _sellable_contracts(kalshi_client, snapshot.market_id, snapshot.side)
        if sellable is None or sellable <= 0:
            logger.warning("Exit refused. No verified quantity available.")
            return False
        count = min(contracts(snapshot.quantity), contracts(sellable))
        if bid is not None:
            count = min(count, contracts(bid.size))
            if not bid.quote.current():
                return False
        intent = ExitIntent(str(uuid.uuid4()), count, cents)
        pending = intent.pending(snapshot)
        request = dict(
            ticker=snapshot.market_id, client_order_id=intent.client_id, side=side,
            action="sell", count=float(count), type_="limit", reduce_only=intent.reduce_only_ioc,
            **{side + "_price": cents},
        )
        submitted = build_order_v2_payload(**request)
        if fixed_count(submitted["count"]) != count:
            return False
        if run_blocks_write() or not await _record_order_change(db_manager.begin_exit(snapshot, intent)):
            logger.warning("Exit refused. Position changed or already claimed.")
            return False
    except Exception:
        logger.error("Could not establish the exit claim. No new sell sent.")
        return False

    try:
        if run_blocks_write():
            raise KalshiOrderBlocked("Mode changed before exit dispatch")
        if bid is not None and not bid.quote.current():
            raise KalshiOrderBlocked("Expired before exit dispatch")
        opts = {"guarded_quote": bid.quote} if bid is not None else {}
        response = await kalshi_client.place_order(**request, **opts)
    except asyncio.CancelledError:
        stop_current_run()
        raise
    except Exception as exc:
        if order_definitely_rejected(exc):
            try:
                if not await _record_order_change(db_manager.finish_exit(pending, intent, ExitReceipt.rejected())):
                    logger.error("Exit refusal not confirmed. Review the original request.")
            except Exception:
                stop_current_run()
                logger.error("Exit refusal could not be recorded. Review the pending request.")
        else:
            stop_current_run()
            logger.error("Exit acknowledgement uncertain. The original request stays pending.")
        return False

    try:
        receipt = direct_exit(response, submitted)
        if not await _record_order_change(db_manager.finish_exit(pending, intent, receipt, reason)):
            logger.warning("Position changed before exit confirmation. Review the ledger.")
            return False
    except Exception:
        stop_current_run()
        logger.error("Exit could not be verified or committed. Check the original request.")
        return False

    if order_out is not None:
        order_out.update(response)
    complete = receipt.filled == contracts(snapshot.quantity)
    if receipt.filled and not complete:
        logger.warning("Partial sale recorded. The unsold quantity remains open.")
    return complete


def _order_outcome(o: Dict) -> Optional[str]:
    """Outcome ('yes'/'no') a resting order is positioned for; None if unreadable.

    Kalshi's Order schema: outcome_side ("buy-yes and sell-no produce 'yes';
    buy-no and sell-yes produce 'no'"), book_side ('bid' = yes, 'ask' = no), and
    the deprecated side + action (https://docs.kalshi.com/api-reference/orders/get-orders).
    """
    try:
        return direction(o)
    except (TypeError, ValueError, KeyError, AttributeError):
        return None


async def _sellable_contracts(kalshi_client: KalshiClient, ticker: str,
                              side: str) -> Optional[float]:
    """Contracts held on ``side`` of ``ticker`` minus our resting orders against it.

    A resting order counts against a YES holding when it is positioned for NO
    (sell YES, or buy NO, which nets the same contracts), and vice versa. None
    when an exchange read fails or a resting order can't be read, so the caller
    sends nothing. Never include account details in diagnostics.
    """
    logger = get_trading_logger("sellable_guard")
    try:
        net = await available_to_sell(kalshi_client, ticker, side)
        # The compatibility return type is float. A reservation must never
        # disappear when that value is converted back for submission.
        as_float = float(net)
        if Decimal(str(as_float)) != net:
            return None
        return as_float
    except Exception:
        logger.error(RESTING_UNVERIFIED)
        return None


async def _read_ticker_state(kalshi_client: KalshiClient, ticker: str, logger):
    """GET-only read of what the exchange shows on ``ticker``.

    Returns ``(held_signed, resting_orders, resting_qty)`` or None when any read
    fails or is unreadable. Callers treat None as "unknown" and change nothing.
    """
    try:
        rows = await fetch_all_pages(
            kalshi_client.get_positions, "market_positions", ticker=ticker, page_size=None
        )
        mine = position_for(rows, ticker)
        held = float(position_size(mine, ticker)) if mine is not None else 0.0
        orders = await fetch_all_pages(
            kalshi_client.get_orders, "orders", ticker=ticker, status="resting", page_size=None
        )
        n, qty = 0, Decimal(0)
        for order in orders:
            if matches_market(order, ticker):
                _, left = resting_terms(order)
                n += 1
                qty = money_math().add(qty, left)
        return held, n, float(qty)
    except Exception:
        logger.error("Could not verify the portfolio snapshot. Stale row left open.")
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
    except Exception:
        logger.error("Could not read stale entries. Review the ledger.")
        return 0
    cutoff = datetime.now() - timedelta(minutes=min_age_minutes)
    for row in rows:
        try:
            if row.id is None or row.timestamp > cutoff:
                continue
            state = await _read_ticker_state(kalshi_client, row.market_id, logger)
            if state is None:
                continue  # unknown: leave open
            held, n_orders, _ = state
            if held == 0 and not n_orders:
                if await db_manager.void_stale_entry(row.id):
                    voided += 1
                    logger.info("Voided a stale entry after a flat exchange read.")
                else:
                    logger.warning("Stale entry changed or has an unresolved receipt. Review manually.")
            else:
                logger.error("Stale entry held for review. Check holdings and resting orders.")
        except Exception:
            logger.error("Stale entry could not be verified. Review the ledger.")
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
        logger.error(EXIT_READ_ALERT)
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
        baseline = contracts(
            0 if position.exit_order_filled is None else position.exit_order_filled
        )
        quantity = contracts(position.quantity)
        context = money_math()
        maximum = context.add(baseline, quantity)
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
        total = verify_quantity(order, maximum, allow_resting=True)
        limit = side_limit(order, side)
        status = order["status"]
        if total < max(baseline, observed_count):
            raise ValueError("inconsistent fill progression")
        if observed_limit is not None and limit != observed_limit:
            raise ValueError("order price changed")
        if found is not None:
            if order.get("client_order_id") != coid:
                raise ValueError("wrong request")
            verify_progress(found, order, maximum, total, side)
        filled = float(contracts(total))
        new = contracts(context.subtract(total, baseline))
        left = contracts(context.subtract(quantity, new))
        if new or status != "resting":
            gross = await legacy_sale_proceeds(position, kalshi_client, order, baseline, limit)
        if new:
            entry = Decimal(str(position.entry_price))
            if not 0 < entry < 1:
                raise ValueError("invalid entry")
            price = float(Fraction(gross) / Fraction(new))
            pnl = float(context.subtract(gross, context.multiply(entry, new)))
    except Exception:
        logger.error("Exit receipt could not be verified. Position unchanged.")
        return await _exit_read_failed(position, db_manager, logger)
    done = status != "resting"
    if new == 0:
        if done:
            if not await db_manager.set_exit_order(position.id, None, None, expected=position):
                return "stale"
            logger.info("Cleared the completed exit without any additional fill.")
            return "cleared"
        if coid is not None or position.exit_order_read_failures:
            if not await db_manager.set_exit_order(position.id, oid, filled, expected=position):
                return "stale"
        return "unchanged"
    log = TradeLog(market_id=ticker, side=position.side, entry_price=position.entry_price,
                   exit_price=price, quantity=float(new), pnl=pnl,
                   entry_timestamp=position.timestamp, exit_timestamp=datetime.now(),
                   rationale="Gross sale, fees separate | EXIT: verified earlier order")
    complete = not left
    updated = await db_manager.record_partial_exit(
        position.id, log, position.quantity if complete else float(left),
        status="closed" if complete else "open", expected=position,
        exit_order_id=None if done else oid, exit_order_filled=None if done else filled,
        exit_order_read_failures=0,
    )
    if not updated:
        logger.warning("Exit review stopped. Another writer changed the position.")
        return "stale"
    if complete:
        logger.info("Recorded the remaining exit fill and closed the position.")
        return "closed"
    logger.info("Partial sale recorded. The unsold quantity remains open.")
    return "shrunk"


def _trigger(entry, threshold, profit: bool) -> Decimal:
    """Gross price threshold on the held leg. Do not round a near miss into a hit."""
    if any(type(x) not in (int, float, Decimal) for x in (entry, threshold)):
        raise ValueError("Invalid exit levels")
    cost, change = Decimal(str(entry)), Decimal(str(threshold))
    if (not cost.is_finite() or not change.is_finite() or not 0 < cost < 1
            or (change < 0 if profit else not -1 <= change <= 0)):
        raise ValueError("Invalid exit levels")
    math_ctx = money_math()
    return math_ctx.multiply(cost, math_ctx.add(1, change))


async def _threshold_orders(
    db_manager: DatabaseManager, kalshi_client: KalshiClient, threshold: float,
    live: bool, handled_markets: set[str] | None, *, profit: bool,
) -> Dict[str, int]:
    """Apply one threshold to open rows. Missing evidence never implies an exit."""
    reason = "profit_take" if profit else "stop_loss"
    logger = get_trading_logger(reason)
    results = {"orders_placed": 0, "positions_processed": 0}
    if type(live) is not bool or (live and run_blocks_write()):
        return results
    if handled_markets is None:
        handled_markets = set()

    try:
        positions = await db_manager.get_open_live_positions()
    except Exception:
        logger.error("Open positions unavailable. Threshold review skipped.")
        return results
    for row in positions or []:
        results["positions_processed"] += 1
        try:
            if live and run_blocks_write():
                break
            # Freeze the inputs the database will compare before awaiting any quotes.
            position = replace(row)
            ticker = order_path_id(position.market_id)
            if (position.side not in ("YES", "NO") or position.exit_order_id is not None
                    or (live and ticker in handled_markets)):
                continue
            side = position.side.lower()
            trigger = _trigger(position.entry_price, threshold, profit)
            quote = await fetch_active_quote(kalshi_client, ticker)
            price = quote.at_touch(side, "sell")
            if price is None or (price < trigger if profit else price > trigger):
                continue
            bid = await confirm_exit_bid(kalshi_client, quote, side)
            if not live:
                if log_paper_exit(position, float(price), reason):
                    results["simulated"] = results.get("simulated", 0) + 1
                continue

            # An unfilled IOC or an ambiguous receipt must not create another
            # attempt via a different threshold during the same pass.
            handled_markets.add(ticker)
            order = {}
            await place_sell_limit_order(
                position=position, limit_price=float(price), db_manager=db_manager,
                kalshi_client=kalshi_client, order_out=order, live=True, reason=reason, bid=bid,
            )
            if order:
                results["orders_placed"] += 1
        except Exception:
            logger.warning("Threshold review incomplete. Verify the record before further action.")
    return results


async def place_profit_taking_orders(
    db_manager: DatabaseManager,
    kalshi_client: KalshiClient,
    profit_threshold: float = 0.25,
    live: bool = False,
    *,
    handled_markets: set[str] | None = None,
) -> Dict[str, int]:
    """Check gross appreciation at the actual bid. Paper previews never mutate positions."""
    return await _threshold_orders(
        db_manager, kalshi_client, profit_threshold, live, handled_markets, profit=True,
    )


async def place_stop_loss_orders(
    db_manager: DatabaseManager,
    kalshi_client: KalshiClient,
    stop_loss_threshold: float = -0.10,
    live: bool = False,
    *,
    handled_markets: set[str] | None = None,
) -> Dict[str, int]:
    """Check gross decline at the held bid. The threshold cannot guarantee an execution."""
    return await _threshold_orders(
        db_manager, kalshi_client, stop_loss_threshold, live, handled_markets, profit=False,
    )

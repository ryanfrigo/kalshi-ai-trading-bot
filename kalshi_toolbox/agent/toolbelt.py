"""Agent toolbelt — the guarded primitives Claude drives each /loop tick.

- cap_count: hard size backstop (per-position equity cap + cash), independent of
  whatever size is requested.
- account_brief: one structured situational-awareness snapshot.
- place_guarded_order: one order through the governor + price/balance guards,
  journaling the agent's prediction (est_prob, edge, rationale) for later
  calibration measurement.
"""
from __future__ import annotations

import logging
import math
import re
import uuid
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from kalshi_toolbox.agent import journal, journal_store
from kalshi_toolbox.agent.runtime import RuntimeConflict, record_path
from kalshi_toolbox.clients.kalshi_client import KalshiOrderNotSent, KalshiOrderOutcomeUnknown
from kalshi_toolbox.utils.account_pages import (
    filtered_page, hundredths, position_row_units, position_units, remaining_units,
)
from kalshi_toolbox.utils.entry_receipts import EntryReceipt, direct_receipt, entry_ask
from kalshi_toolbox.utils.funding import affordable_count, estimate_entry_cents, funding_from_balance
from kalshi_toolbox.utils.market_evidence import exit_bids, market_for_ticker
from kalshi_toolbox.utils.order_lookup import order_outcome, valid_order_id


logger = logging.getLogger(__name__)
_TICKER_RE = re.compile(r"[A-Z0-9][A-Z0-9._-]{0,99}")


def _normalize_ticker(ticker) -> Optional[str]:
    """``ticker`` stripped and upper-cased if it is then a plain Kalshi ticker, else
    None. It is spliced into request paths, so URL syntax (/ ? # %) must never
    get through."""
    if not isinstance(ticker, str):
        return None
    t = ticker.strip().upper()
    return t if _TICKER_RE.fullmatch(t) else None


def _limit_cents(price: object) -> int:
    """Return zero for any limit we cannot represent exactly on a cent grid."""
    if type(price) not in (float, int) or not 0 < price < 1:
        return 0
    try:
        return hundredths(price)
    except ValueError:
        return 0


def _active_market(data: dict, ticker: str) -> dict:
    market = market_for_ticker(data, ticker)
    if market["status"] != "active":
        raise ValueError("Inactive market")
    return market


def cap_count(
    count: int,
    price_cents: int,
    equity_cents: int,
    cash_cents: int,
    max_position_pct: float = 0.10,
    committed_cents: int = 0,
) -> Tuple[int, str]:
    """Cap an intended contract count to the per-position equity limit and cash.

    ``committed_cents`` (the reserve for held and resting contracts) counts against
    the position limit.

    Returns (allowed_count, reason). reason is "" when nothing was capped.
    """
    if type(price_cents) is not int or not 1 <= price_cents <= 99:
        return 0, "invalid price"

    if (
        type(count) is not int or not 0 < count < 2**53
        or any(type(v) is not int or not 0 <= v < 2**53
               for v in (equity_cents, cash_cents, committed_cents))
        or type(max_position_pct) not in (float, int) or not 0 < max_position_pct <= 1
    ):
        return 0, "invalid order budget"
    n = count
    reasons = []
    budget = int(equity_cents * Fraction(str(max_position_pct))) - committed_cents
    max_by_pos = affordable_count(budget, price_cents)
    if n > max_by_pos:
        n = max_by_pos
        reasons.append(f"position cap {max_position_pct:.0%}")

    max_by_cash = affordable_count(cash_cents, price_cents)
    if n > max_by_cash:
        n = max_by_cash
        reasons.append("cash")

    return max(0, n), "; ".join(reasons)


_EXPOSURE_MAX_PAGES = 20


class _OppositeExposure(ValueError):
    """A buy could reduce an existing position or conflict with a resting order."""


async def _ticker_rows(fetch, key: str, ticker: str, **filters):
    """Accept only complete, ticker-filtered reads within a finite page budget."""
    seen = set()
    for _ in range(_EXPOSURE_MAX_PAGES):
        page = await fetch(ticker=ticker, **filters)
        rows, cursor = filtered_page(page, key, ticker)
        for row in rows:
            yield row
        if not cursor:
            return
        if cursor in seen:
            raise ValueError("Repeated account cursor")
        seen.add(cursor)
        filters["cursor"] = cursor
    raise ValueError("Incomplete account read")


async def _committed_cents(kalshi_client, ticker: str, side: str) -> int:
    """Reserve full face value. A cheaper new bid cannot mark down older commitments."""
    held = None
    async for row in _ticker_rows(kalshi_client.get_positions, "market_positions", ticker):
        if held is not None:
            raise ValueError("Duplicate position")
        held = position_row_units(row, allow_legacy=True)
    if held and (held > 0) != (side == "yes"):
        raise _OppositeExposure

    # One hundredth of a contract has one cent of face value.
    total = abs(held or 0)
    ids = set()
    async for row in _ticker_rows(kalshi_client.get_orders, "orders", ticker, status="resting"):
        order_id = row.get("order_id")
        outcome = order_outcome(row)
        if not valid_order_id(order_id) or order_id in ids or outcome is None:
            raise ValueError("Ambiguous resting order")
        ids.add(order_id)
        if "remaining_count_fp" not in row and type(row.get("remaining_count")) is not int:
            raise ValueError("Missing resting quantity")
        amount = remaining_units(row)
        if amount <= 0:
            raise ValueError("Expected a positive resting quantity")
        if outcome != side:
            raise _OppositeExposure
        total += amount
    return total


async def account_brief(kalshi_client, governor=None) -> Dict[str, Any]:
    """Structured situational awareness: governor verdict, equity, positions,
    resting orders. Read-only. ``read_errors`` names reads this noticed failed, came back
    malformed or were cut short. It holds tickers, so don't publish it as is. An empty
    list isn't proof of completeness: it only means none of these checks tripped."""
    from kalshi_toolbox.risk.risk_governor import RiskGovernor, equity_cents_from_balance

    gov = governor or RiskGovernor(kalshi_client=kalshi_client)

    bal = await kalshi_client.get_balance()
    cash = int(bal.get("balance", 0) or 0)
    pv = int(bal.get("portfolio_value", 0) or 0)
    # One balance reply for both, so read_errors describes what the governor computed from.
    decision = await gov.check(current_equity_cents=equity_cents_from_balance(bal))

    read_errors = []
    if bal.get("balance") is None or bal.get("portfolio_value") is None:
        read_errors.append("balance")
    positions = []
    cursor = None
    for _ in range(30):
        params = {"limit": 200}
        if cursor:
            params["cursor"] = cursor
        resp = await kalshi_client._make_authenticated_request(
            "GET", "/trade-api/v2/portfolio/positions", params=params)
        rows = resp.get("market_positions")
        if not isinstance(rows, list):
            read_errors.append("positions: no list")
            rows = []
        for mp in rows:
            if not isinstance(mp, dict):
                read_errors.append("positions: bad row")
                continue
            try:
                if isinstance(mp["position_fp"], bool):
                    raise ValueError(mp["position_fp"])
                fp = float(mp["position_fp"])
                if not math.isfinite(fp):
                    raise ValueError(fp)
            except (KeyError, TypeError, ValueError, OverflowError):
                read_errors.append(f"position {mp.get('ticker')}")
                continue
            if abs(fp) > 0.0001:
                positions.append({
                    "ticker": mp.get("ticker"),
                    "side": "YES" if fp > 0 else "NO",
                    "count": int(round(abs(fp))),
                    "exposure": float(mp.get("market_exposure_dollars", 0) or 0),
                    "traded": float(mp.get("total_traded_dollars", 0) or 0),
                })
        cursor = resp.get("cursor")
        if not cursor:
            break
    else:
        read_errors.append("positions: page cap")

    try:
        resp = await kalshi_client.get_orders(status="resting")
        orders = resp.get("orders")
        if not isinstance(orders, list):
            raise ValueError("no orders list")
        if resp.get("cursor"):
            read_errors.append("resting_orders: first page only")
    except Exception:
        orders = []
        read_errors.append("resting_orders")
    if not all(isinstance(o, dict) for o in orders):
        read_errors.append("resting_orders: bad row")
        orders = [o for o in orders if isinstance(o, dict)]
    resting = [{
        "ticker": o.get("ticker"),
        "outcome_side": o.get("outcome_side"),
        "no_price": o.get("no_price_dollars"),
        "remaining": o.get("remaining_count_fp"),
        "order_id": o.get("order_id"),
    } for o in orders]

    return {
        "governor": decision.to_dict(),
        "cash": cash / 100.0,
        "portfolio": pv / 100.0,
        "equity": (cash + pv) / 100.0,
        "positions": positions,
        "resting_orders": resting,
        "read_errors": read_errors,
    }


def _record_receipt(record: dict, receipt: EntryReceipt, request_id: str) -> dict:
    record["limit_price"] = record["price"]
    record.update(
        client_order_id=request_id,
        execution_evidence="direct_v2", matched_at_ms=receipt.ts_ms,
        acknowledged_fill_count=receipt.filled,
        acknowledged_remaining_count=receipt.remaining,
    )
    if receipt.state in ("resting", "partial_resting"):
        # The final quantity and price are still unknown. Keep the original
        # terms until a terminal lookup also matches the acknowledged order.
        record.update(
            status="pending", order_outcome=receipt.state,
            acknowledged_order_id=receipt.order_id,
            acknowledged_average_price=receipt.price,
            acknowledged_average_fee=receipt.fee,
        )
        return record
    record["order_id"] = receipt.order_id
    if receipt.state == "unfilled":
        record.update(voided=True, voided_reason="zero fills and no remainder")
        return record
    if receipt.state == "partial":
        record["original_count"] = record["count"]
    record.update(
        count=journal._count(receipt.filled), price=float(receipt.price),
        price_source="average_fill_price", average_fee_paid=receipt.fee,
    )
    if record["est_prob"] is not None:
        record["edge"] = round(record["est_prob"] - record["price"], 4)
    return record


def _not_sent(reason: str = "journal_failure") -> dict:
    return {"ok": False, "order_state": "not_sent", "reason": reason, "journaled": False}


async def _submit_once(
    client, request: dict, record: dict, path: Path, revision: tuple | None,
    *, gate: tuple[Path, tuple | None] | None = None,
) -> dict:
    """Interpret only a direct response. Never replay an uncertain submission."""
    request_id = request["client_order_id"]
    side = request["side"]
    record["order_type"] = request["type_"]
    if "expiration_ts" in request:
        record["expiration_ts"] = request["expiration_ts"]
    pending = journal.mark_outcome_unknown(dict(record, limit_price=record["price"]), request_id)
    try:
        reservation = journal_store.reserve_order(pending, path, revision, gate=gate)
    except journal_store.PolicyChanged:
        return _not_sent("policy_changed")
    except journal_store.PendingOrder:
        return _not_sent("pending_order")
    except Exception:
        logger.warning("Could not reserve a request in the decision journal. No order sent.")
        return _not_sent()
    try:
        reply = await client.place_order(**request)
    except KalshiOrderNotSent:
        try:
            journal_store.finish_order(reservation, dict(
                record, client_order_id=request_id, voided=True, voided_reason="local risk check",
            ))
        except Exception:
            logger.warning("Could not record a local refusal. Check pending orders before resuming.")
        raise
    except KalshiOrderOutcomeUnknown:
        reply = None
    receipt = direct_receipt(
        reply, client_order_id=request_id, side=side.upper(), requested=request["count"],
        limit_cents=request[side + "_price"], action=request["action"],
        allow_resting=request["type_"] == "limit",
    )
    if receipt.order_id and any(
        receipt.order_id in (row.get("order_id"), row.get("acknowledged_order_id"))
        for row in reservation[:-1]
    ):
        receipt = EntryReceipt("review")
    result = {
        "ok": receipt.state != "review", "order_state": receipt.state,
        "client_order_id": request_id, "order_id": receipt.order_id, "journaled": True,
    }
    if receipt.state == "review":
        result["reason"] = "outcome_unknown"
        return result
    result.update(
        fill_count=journal._count(receipt.filled),
        remaining_count=journal._count(receipt.remaining),
        average_price=receipt.price, average_fee_paid=receipt.fee,
    )
    try:
        journal_store.finish_order(reservation, _record_receipt(record, receipt, request_id))
    except Exception:
        logger.warning("Order record not saved. Stop and reconcile the returned request ID.")
        result.update(ok=False, journaled=False, journal_error="write_failed")
        result.setdefault("reason", "journal_failure")
    return result


async def place_guarded_order(
    kalshi_client,
    ticker: str,
    side: str,
    count: int,
    price: Optional[float] = None,
    type_: str = "limit",
    rationale: str = "",
    est_prob: Optional[float] = None,
    category: str = "",
    governor=None,
    max_position_pct: float = 0.10,
    dry: bool = True,
    journal_path: Optional[str] = None,
    policy_path: Optional[str] = None,
    override_policy: bool = False,
    expiration_ts: Optional[int] = None,
    *,
    require_flat: bool = False,
    min_net_edge_cents: Optional[int] = None,
    method: Optional[str] = None,
) -> Dict[str, Any]:
    """Place ONE order through the full guard stack, journaling the prediction.

    Guards (abort on first failure): governor not halted -> Edge Policy gate
    (check recorded category and research method blocks, adjust an
    overconfident est_prob) -> market active & tradeable -> price in 1..99c ->
    size capped to position+cash limits >= 1. Confirmed requests require a
    durable journal reservation. A dry run does not touch the journal.

    Set require_flat to refuse even same-side inventory and resting orders.
    min_net_edge_cents requires a side probability and tests it after policy
    adjustments against the limit plus the estimated fee for a single whole
    contract. The fee is an estimate. Neither option protects against a
    concurrent account change after the last read.

    The Edge Policy gate closes the self-improvement loop: it consults the active
    policy (``data/runtime/edge_policy.json``, kept fresh by ``cli improve``).
    No policy file -> no opinion -> proceeds (backward-compatible). A file that
    exists but can't be read as a policy, or holds a malformed rule, refuses the order
    (``reason="policy_unreadable"``): its blocks are unknown, so proceeding would
    silently switch the gate off. ``override_policy=True`` passes it, journaled
    via ``policy_note``. A BLOCK is a
    hard refusal unless ``override_policy=True`` (the agent retains full authority,
    but the override is recorded in the journal via ``policy_note``). A HAIRCUT
    shrinks the *journaled* est_prob to the policy's calibrated value; if that
    correction pushes edge <= 0 at the chosen price, the order is aborted
    (``reason="haircut_erased_edge"``) rather than placed as a -EV trade —
    ``override_policy=True`` forces it through anyway.
    """
    from kalshi_toolbox.risk.risk_governor import RiskGovernor
    from kalshi_toolbox.agent.policy import (
        DEFAULT_POLICY_PATH, apply_policy, fictional_policy, load_policy, policy_is_well_formed,
    )
    from kalshi_toolbox.agent.settle import series_category

    from kalshi_toolbox.config.settings import settings

    # Validate here too. Direct callers do not go through the MCP schema.
    if type(dry) is not bool or type(override_policy) is not bool or type(require_flat) is not bool:
        return {"ok": False, "reason": "invalid order flags"}
    if method is not None and (not isinstance(method, str) or not method or not method.isprintable()
                               or method.strip() != method):
        return _not_sent("invalid_method")
    if type(count) is not int or not 0 < count < 2**53:
        return {"ok": False, "reason": "size capped to 0 (invalid count)"}
    if (
        type_ not in ("market", "limit")
        or (min_net_edge_cents is not None and (
            type(min_net_edge_cents) is not int or not 0 <= min_net_edge_cents <= 99
            or est_prob is None
        ))
        or type(max_position_pct) not in (int, float) or not 0 < max_position_pct <= 1
        or (est_prob is not None and (type(est_prob) not in (float, int) or not 0 <= est_prob <= 1))
        or (expiration_ts is not None and (type(expiration_ts) is not int
                                           or not 0 < expiration_ts < 2**63 or type_ != "limit"))
        or not isinstance(rationale, str) or not isinstance(category, str)
    ):
        return {"ok": False, "reason": "invalid order terms"}
    # The caller may only tighten the configured per-position cap, never widen it.
    configured = settings.trading.max_position_size_pct
    if type(configured) not in (float, int) or not 0 < configured <= 100:
        return {"ok": False, "reason": "invalid position limit"}
    max_position_pct = min(max_position_pct, configured / 100.0)

    if price is not None and not _limit_cents(price):
        return {"ok": False, "reason": "price out of range 1..99 cents or not whole cents"}
    clean = _normalize_ticker(ticker)
    if clean is None:
        return {"ok": False, "reason": f"invalid ticker {ticker!r}"}
    ticker = clean
    side = side.lower() if isinstance(side, str) else ""
    if side not in ("yes", "no"):
        return {"ok": False, "reason": "side must be 'yes' or 'no'"}
    try:
        gate_path = record_path(DEFAULT_POLICY_PATH, policy_path or None).absolute()
        if not dry:
            path = record_path(journal.DEFAULT_JOURNAL_PATH, journal_path or None).absolute()
            revision = journal_store.record_version(path)
    except RuntimeConflict:
        return _not_sent("runtime_conflict")
    except (OSError, TypeError, ValueError):
        return _not_sent()
    gov = governor or RiskGovernor(kalshi_client=kalshi_client)
    decision = await gov.check()
    if decision.halted:
        return {"ok": False, "reason": "governor_halted", "governor": decision.to_dict()}

    # Edge Policy gate — the settled record constrains the next decision.
    policy_note: Optional[Dict[str, Any]] = None
    haircut_applied = False
    try:
        gate_revision = journal_store.record_version(gate_path)
        policy = load_policy(gate_path)
        if journal_store.record_version(gate_path) != gate_revision:
            return _not_sent("policy_changed")
    except (OSError, ValueError):
        return _not_sent("policy_unreadable")
    if fictional_policy(policy):
        return _not_sent("fictional_policy")
    if (not policy_is_well_formed(policy) if policy is not None
            else gate_revision is not None):
        if not override_policy:
            return {"ok": False, "reason": "policy_unreadable",
                    "policy_path": str(gate_path)}
        policy_note = {"overridden_unreadable_policy": str(gate_path)}
        policy = None
    if policy:
        if method is None and any(b["dimension"] == "method" for b in policy.get("blocks", [])):
            return _not_sent("method_required")
        verdict = apply_policy(policy, {
            "ticker": ticker, "side": side,
            "category": category or series_category(ticker), "est_prob": est_prob, "method": method,
        })
        if verdict["verdict"] == "BLOCK":
            if not override_policy:
                return {"ok": False, "reason": "blocked_by_policy",
                        "policy_verdict": verdict}
            policy_note = {"overridden_block": verdict["reasons"]}
        elif verdict["verdict"] == "HAIRCUT":
            est_prob = verdict.get("adjusted_est_prob", est_prob)
            haircut_applied = True
            policy_note = {"haircut": verdict["reasons"],
                           "est_prob_shrunk_to": est_prob}

    md = await kalshi_client.get_market(ticker)
    try:
        _active_market(md, ticker)
        # An implicit price must quote at least one whole contract when size is
        # supplied. An explicit resting limit need not cross the displayed ask.
        ask = entry_ask(md, ticker=ticker, side=side, count=1 if price is None else 0)
    except ValueError:
        return {"ok": False, "reason": "market_not_tradeable"}
    price_cents = _limit_cents(price) if price is not None else ask

    bal = await kalshi_client.get_balance()
    try:
        funds = funding_from_balance(bal)
    except ValueError:
        return {"ok": False, "reason": "balance_unreadable"}
    baseline = decision.current_equity_cents
    if type(baseline) is not int or not 0 < baseline < 2**53:
        return {"ok": False, "reason": "equity_unreadable"}
    try:
        committed = await _committed_cents(kalshi_client, ticker, side)
    except _OppositeExposure:
        return {"ok": False, "reason": "opposite_exposure"}
    except Exception:
        return {"ok": False, "reason": "exposure_unreadable"}
    if require_flat and committed:
        return {"ok": False, "reason": "existing_exposure"}
    n, cap_reason = cap_count(count, price_cents, min(baseline, funds.equity),
                              funds.cash, max_position_pct, committed)
    if n < 1:
        return {"ok": False, "reason": f"size capped to 0 ({cap_reason or 'insufficient cash'})"}

    edge = round(est_prob - price_cents / 100.0, 4) if est_prob is not None else None

    # If the policy haircut shrank est_prob below the price, the corrected
    # estimate says this is a losing entry — honoring the gate means NOT placing
    # it (the whole point was "your record proves you're overconfident here").
    # The agent can still force it with override_policy.
    if haircut_applied and not override_policy and edge is not None and edge <= 0:
        return {"ok": False, "reason": "haircut_erased_edge",
                "policy_note": policy_note, "edge_after_haircut": edge,
                "price_cents": price_cents}

    if min_net_edge_cents is not None:
        # A cap or partial execution can leave only one whole contract.
        # Never base eligibility on the rounded display value of edge.
        unit = estimate_entry_cents(1, price_cents / 100)
        if Fraction(str(est_prob)) * 100 < unit + min_net_edge_cents:
            return {"ok": False, "reason": "edge_below_minimum"}

    result: Dict[str, Any] = {
        "ok": True, "dry": dry, "ticker": ticker, "side": side, "count": n,
        "price_cents": price_cents, "edge": edge, "cap_reason": cap_reason,
        "order_id": None, "journaled": False,
    }
    if not dry:
        request = {
            "ticker": ticker, "client_order_id": str(uuid.uuid4()), "side": side,
            "action": "buy", "count": n, "type_": type_, side + "_price": price_cents,
        }
        if expiration_ts is not None:
            request["expiration_ts"] = expiration_ts
        record = journal.make_decision_record(
            ticker=ticker, side=side, count=n, price=price_cents / 100.0,
            est_prob=est_prob, edge=edge, rationale=rationale, category=category,
            strategy="unassigned", policy_note=policy_note, method=method,
        )
        result.update(await _submit_once(kalshi_client, request, record, path, revision,
                                         gate=(gate_path, gate_revision)))
    debit = estimate_entry_cents(n, price_cents / 100)
    result["estimated_debit_cents"] = debit
    result["estimated_fee_cents"] = debit - n * price_cents
    if policy_note:
        result["policy_note"] = policy_note
    return result


def _whole_lots(units: int, requested: Optional[int]):
    held = abs(units) // 100
    if not held or (requested is not None and (type(requested) is not int or requested <= 0)):
        return None, 0
    return "yes" if units > 0 else "no", held if requested is None else min(requested, held)


def resolve_sell(position_fp, requested_count: Optional[int] = None):
    """Only whole contracts on the side actually held can be sold."""
    try:
        units = hundredths(position_fp, signed=True)
    except ValueError:
        return None, 0
    return _whole_lots(units, requested_count)


async def close_position(
    kalshi_client,
    ticker: str,
    count: Optional[int] = None,
    price: Optional[float] = None,
    rationale: str = "close position",
    dry: bool = True,
    journal_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Sell (close) an existing position with a marketable limit at the bid.

    Reads the live holding, sells the side held (capped to held count net of our
    resting orders; nothing if those can't be read), at the current bid for that
    side (or `price` if given). Journals the close. Under a governor halt,
    ``KalshiClient.place_order`` blocks the sell on MANUAL_HALT and allows a
    reduce-only IOC sell up to held on DAILY_LOSS / DRAWDOWN.
    """

    if type(dry) is not bool:
        return {"ok": False, "reason": "invalid dry flag"}
    if (
        (count is not None and (type(count) is not int or not 0 < count < 2**53))
        or not isinstance(rationale, str)
    ):
        return {"ok": False, "reason": "invalid sale terms"}
    if price is not None and not _limit_cents(price):
        return {"ok": False, "reason": "price out of range 1..99 cents or not whole cents"}
    clean = _normalize_ticker(ticker)
    if clean is None:
        return {"ok": False, "reason": f"invalid ticker {ticker!r}", "ticker": ticker}
    ticker = clean
    if not dry:
        try:
            path = record_path(journal.DEFAULT_JOURNAL_PATH, journal_path or None).absolute()
            revision = journal_store.record_version(path)
        except RuntimeConflict:
            return _not_sent("runtime_conflict")
        except (OSError, TypeError, ValueError):
            return _not_sent()
    pos = await kalshi_client.get_positions(ticker=ticker)
    try:
        units = position_units(pos, ticker, allow_empty=True)
    except ValueError:
        return {"ok": False, "reason": "sellable_unreadable", "ticker": ticker}
    side, n = _whole_lots(units, count)
    if not side or n < 1:
        return {"ok": False, "reason": "no position to close", "ticker": ticker}

    # Net our resting orders against the holding (same rules as the exit jobs),
    # so a repeated close cannot sell past the position. Unreadable -> sell nothing.
    from kalshi_toolbox.jobs.execute import _sellable_contracts
    sellable = await _sellable_contracts(kalshi_client, ticker, side)
    if sellable is None:
        return {"ok": False, "reason": "sellable_unreadable", "ticker": ticker, "side": side}
    n = min(n, math.floor(sellable))
    if n < 1:
        return {"ok": False, "reason": "nothing sellable (resting orders cover the holding)",
                "ticker": ticker, "side": side}

    md = await kalshi_client.get_market(ticker)
    try:
        yb, nb = exit_bids(_active_market(md, ticker))
    except ValueError:
        return {"ok": False, "reason": "market_not_tradeable", "ticker": ticker}
    bid = yb if side == "yes" else nb
    price_cents = _limit_cents(price if price is not None else bid)
    if not price_cents:
        return {"ok": False, "reason": "no bid in whole cents",
                "ticker": ticker, "side": side, "count": n}

    result: Dict[str, Any] = {
        "ok": True, "dry": dry, "ticker": ticker, "side": side, "action": "sell",
        "count": n, "price_cents": price_cents, "order_id": None, "journaled": False,
    }
    if not dry:
        request = {
            "ticker": ticker, "client_order_id": str(uuid.uuid4()), "side": side,
            "action": "sell", "count": n, "type_": "limit", side + "_price": price_cents,
        }
        record = journal.make_decision_record(
            ticker=ticker, side=side, count=n, price=price_cents / 100.0,
            rationale=rationale, strategy="unassigned", action="sell",
        )
        result.update(await _submit_once(kalshi_client, request, record, path, revision))
    return result

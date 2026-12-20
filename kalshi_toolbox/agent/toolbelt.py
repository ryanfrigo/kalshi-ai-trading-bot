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
import asyncio
import re
import uuid
from contextlib import aclosing
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from functools import partial
from typing import Any, Dict, Optional, Tuple

from kalshi_toolbox.agent.journal import SUBMISSION_ROUTES, make_decision_record, mark_outcome_unknown
from kalshi_toolbox.agent.submissions import SubmissionHold, SubmissionJournal
from kalshi_toolbox.clients.kalshi_client import (
    KalshiOrderBlocked, build_order_v2_payload, order_definitely_rejected, order_veto_code,
)
from kalshi_toolbox.config.trading_mode import run_blocks_write, stop_current_run
from kalshi_toolbox.utils.direct_receipts import verify_acknowledgement
from kalshi_toolbox.risk.risk_governor import runtime_file
from kalshi_toolbox.utils.balances import (
    amount_cents, balance_cents, fixed_amount, fixed_count, money_math, signed_count,
    whole_cent_limit as _limit_cents,
)
from kalshi_toolbox.utils.fees import affordable_contracts
from kalshi_toolbox.utils.market_quote import MarketQuote, fetch_active_quote
from kalshi_toolbox.utils.exposure import (
    SaleReview, available_to_sell, evidence_key, holding_cost, holding_quantity, matches_market,
    position_for, resting_cost, resting_terms,
)
from kalshi_toolbox.utils.order_evidence import direction, identifier, position_size
from kalshi_toolbox.utils.records import RecordError
from kalshi_toolbox.utils.pagination import PageLimitReached, fetch_all_pages, iter_pages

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


def cap_count(
    count: int,
    price_cents: int,
    equity_cents: int,
    cash_cents: int,
    max_position_pct: float = 0.10,
    committed_cents: int = 0,
) -> Tuple[int, str]:
    """Cap an intended contract count to the per-position equity limit and cash.

    ``committed_cents`` (held + resting cost already on this ticker) counts against
    the position limit.

    Returns (allowed_count, reason). reason is "" when nothing was capped.
    """
    if type(count) is not int or count <= 0:
        return 0, "invalid count"
    n = count
    reasons = []
    if type(price_cents) is not int or not 1 <= price_cents <= 99:
        return 0, "invalid price"

    if (type(max_position_pct) not in (int, float) or not 0 < max_position_pct <= 1
            or type(equity_cents) is not int or equity_cents < 0
            or type(committed_cents) is not int or committed_cents < 0):
        return 0, "invalid position cap or exposure"
    cap = int(equity_cents * Fraction(str(max_position_pct)))
    max_by_pos = max(0, cap - committed_cents) // price_cents
    if n > max_by_pos:
        n = max_by_pos
        reasons.append(f"position cap {max_position_pct:.0%}")

    max_by_cash = affordable_contracts(cash_cents, price_cents)
    if n > max_by_cash:
        n = max_by_cash
        reasons.append("cash including estimated fee")

    return max(0, n), "; ".join(reasons)


_EXPOSURE_MAX_PAGES = 20


def _journal_refusal(error: Exception) -> dict:
    stop_current_run()
    code = str(error) if isinstance(error, SubmissionHold) else "journal_unavailable"
    return {"ok": False, "reason": code, "journaled": False}


def _acknowledged_order(resp: dict, request: dict) -> tuple[str, int | float | None]:
    """An exact direct acknowledgement can identify an order without proving a fill."""
    if request.get("reduce_only") is True and resp.get("reduce_only_ioc") is not True:
        raise ValueError("Missing reduction confirmation")
    evidence = verify_acknowledgement(resp, build_order_v2_payload(**request))
    raw = evidence.filled
    if raw is None:
        return evidence.order_id, None
    filled = int(raw) if raw == int(raw) else float(raw)
    if Decimal(str(filled)) != raw:
        raise ValueError("Unrepresentable fill count")
    return evidence.order_id, filled


async def _submit_journaled(client, journal: SubmissionJournal, request: dict,
                            decision: dict, result: dict, *, quote: MarketQuote | None,
                            policy_check=None, entry_check=None, exit_review: SaleReview | None = None) -> dict:
    """Persist intent before one dispatch. Cancellation deliberately leaves it pending."""
    if quote is not None and run_blocks_write():
        return {"ok": False, "reason": "run_stopped", "journaled": False}
    coid = request["client_order_id"]
    try:
        build_order_v2_payload(**request)  # Pure validation before recording a possible submission.
    except (ValueError, TypeError, OverflowError):
        return {"ok": False, "reason": "invalid_order", "journaled": False}
    pending = mark_outcome_unknown(decision, coid)
    pending["order_type"] = request["type_"]
    if request.get("reduce_only") is True:
        pending["reduce_only_ioc"] = True
    if "expiration_ts" in request:
        pending["expiration_ts"] = request["expiration_ts"]
    try:
        journal.reserve(pending, policy_check=policy_check)
    except Exception as exc:
        return _journal_refusal(exc)

    unknown = dict(result, ok=False, reason="outcome_unknown", client_order_id=coid, journaled=True)

    def unconfirmed() -> dict:
        # The pending record blocks this journal. Also stop siblings in a
        # scoped run, including writers using a different journal or route.
        stop_current_run()
        return unknown

    def reserved() -> bool:
        return journal.reserved(pending, policy_check=policy_check)

    try:
        # Reserving the journal may have waited for another local writer.
        opts = {}
        if quote is not None:
            if quote.ticker != request["ticker"] or not quote.current():
                raise KalshiOrderBlocked("MARKET_STALE")
            opts["guarded_quote"] = quote
            opts["guarded_intent"] = reserved
            opts["guarded_runtime"] = journal.runtime
            if entry_check is not None:
                opts["guarded_entry"] = entry_check
            if exit_review is not None:
                opts["guarded_exit"] = exit_review
        response = await client.place_order(**request, **opts)
    except asyncio.CancelledError:
        stop_current_run()
        raise
    except Exception as exc:
        if not order_definitely_rejected(exc):
            return unconfirmed()
        try:
            journal.finish(pending, None)
        except Exception:
            if isinstance(exc, KalshiOrderBlocked) and str(exc) == "RESERVATION_CHANGED":
                # No request left. Preserve conflicting evidence for review.
                stop_current_run()
                raise KalshiOrderBlocked("RESERVATION_CHANGED") from None
            return unconfirmed()
        if isinstance(exc, KalshiOrderBlocked):
            raise KalshiOrderBlocked(order_veto_code(exc)) from None
        return dict(unknown, reason="order_rejected")

    try:
        oid, filled = _acknowledged_order(response, request)
    except Exception:
        return unconfirmed()
    if request.get("reduce_only") is True and filled is not None:
        state = "unfilled" if not filled else "filled" if filled == request["count"] else "partial"
        result = dict(result, execution_status=state)
    try:
        journal.finish(pending, oid, reduce_only_ioc=response.get("reduce_only_ioc") is True)
    except SubmissionHold:
        return unconfirmed()
    except Exception:
        stop_current_run()
        try:
            logger.warning("Could not confirm the local acknowledgement. Reconcile before any retry.")
        except Exception:
            # Preserve the verified receipt even if diagnostics use the same failed disk.
            pass
        return dict(
            result, order_id=oid, fill_count=filled, journaled=False, client_order_id=coid,
            warning="Order acknowledged. Journal update failed. Check the exchange and do not resend.",
        )
    return dict(result, order_id=oid, fill_count=filled, journaled=True)


@dataclass(frozen=True, repr=False)
class _Commitments:
    cents: int
    opposite: bool
    evidence: bytes | None


async def _committed_cents(kalshi_client, ticker: str, price_cents: int) -> int:
    """Previews and historical simulations can still read legacy exports."""
    review = await _entry_commitments(kalshi_client, ticker, price_cents, snapshot=False)
    return review.cents


async def _entry_commitments(kalshi_client, ticker: str, price_cents: int, *,
                             snapshot: bool, side: str | None = None) -> _Commitments:
    """A cheaper new order must never discount existing commitments.

    Use the larger of the proposed price and the actual basis or resting
    limit. Count the full contract face when the cost is unavailable.
    Include both sides and never net a resting exit against a holding.
    """
    options = dict(ticker=ticker, page_size=None, max_pages=_EXPOSURE_MAX_PAGES)
    held = await fetch_all_pages(kalshi_client.get_positions, "market_positions", **options)
    resting = await fetch_all_pages(kalshi_client.get_orders, "orders", status="resting", **options)
    position = position_for(held, ticker)
    total = Decimal(0)
    context = money_math()
    orders = {}
    opposite = False
    if position is not None:
        size, cost = holding_cost(position, ticker)
        signed = position_size(position, ticker) if snapshot else holding_quantity(position, ticker)
        # A buy against an existing holding can reduce or flip it. Only
        # explicit closes should be used to request a reduction.
        opposite = (side == "yes" and signed < 0) or (side == "no" and signed > 0)
        total = max(context.multiply(cost, 100), context.multiply(size, price_cents))
    for order in resting:
        if matches_market(order, ticker):
            size, cost = resting_cost(order)
            if snapshot:
                oid = identifier(order.get("order_id"))
                if oid in orders:
                    raise ValueError("Repeated resting order")
                orders[oid] = order
            outcome = direction(order) if snapshot else resting_terms(order)[0]
            if side is not None and outcome is not None and side != outcome:
                opposite = True
            reserve = max(context.multiply(cost, 100), context.multiply(size, price_cents))
            total = context.add(total, reserve)
    # A cost alone can hide a position flip, a replacement or a changed
    # limit. Compare complete rows independent of page order. Keep private
    # account evidence in memory only, outside the journal and order body.
    evidence = evidence_key([position, orders]) if snapshot else None
    return _Commitments(math.ceil(total), opposite, evidence)


async def account_brief(kalshi_client, governor=None) -> Dict[str, Any]:
    """Structured situational awareness: governor verdict, equity, positions,
    resting orders. Read-only. ``read_errors`` names reads this noticed failed, came back
    malformed or were cut short. It holds tickers, so don't publish it as is. An empty
    list isn't proof of completeness: it only means none of these checks tripped.

    The built-in governor provides an in-memory preview. It never initializes a
    baseline here. Third-party check adapters must provide their own read-only
    implementation. Account values and identifiers in this result stay private.
    """
    from kalshi_toolbox.risk.preview import Preview, governor_preview
    from kalshi_toolbox.risk.risk_governor import RiskGovernor

    gov = governor if governor is not None else RiskGovernor()
    builtin = isinstance(gov, RiskGovernor)
    before = Preview.capture(gov) if builtin else None

    read_errors = []
    try:
        cash, pv = balance_cents(await kalshi_client.get_balance())
    except Exception:
        cash = pv = 0
        read_errors.append("balance")

    async def position_page(**params):
        response = await kalshi_client.get_positions(**params)
        if not isinstance(response, dict):
            raise ValueError
        if not isinstance(response.get("market_positions"), list):
            read_errors.append("positions: no list")
            return {**response, "market_positions": []}
        return response

    def position_money(row, key):
        try:
            return float(fixed_amount(str(row[key])))
        except (KeyError, ValueError):
            read_errors.append("position: unreadable dollar field")
            return None

    positions, tickers = [], set()
    try:
        page_stream = iter_pages(position_page, "market_positions", max_pages=30)
        async with aclosing(page_stream):
            async for rows in page_stream:
                for mp in rows:
                    if not isinstance(mp, dict):
                        read_errors.append("positions: bad row")
                        continue
                    ticker = mp.get("ticker")
                    if not isinstance(ticker, str) or not ticker.strip() or ticker in tickers:
                        read_errors.append("positions: missing or duplicate ticker")
                        continue
                    tickers.add(ticker)
                    try:
                        fp = position_size(mp, ticker)
                    except (KeyError, ValueError):
                        read_errors.append(f"position {ticker}")
                        continue
                    if fp:
                        positions.append({
                            "ticker": ticker,
                            "side": "YES" if fp > 0 else "NO",
                            "count": int(fp.copy_abs()) if fp == int(fp) else float(fp.copy_abs()),
                            "exposure": position_money(mp, "market_exposure_dollars"),
                            "traded": position_money(mp, "total_traded_dollars"),
                        })
    except PageLimitReached:
        read_errors.append("positions: page cap")
    except Exception:
        read_errors.append("positions: incomplete read")

    resting, order_ids = [], set()
    try:
        page_stream = iter_pages(kalshi_client.get_orders, "orders", status="resting")
        async with aclosing(page_stream):
            async for rows in page_stream:
                for order in rows:
                    if not isinstance(order, dict):
                        read_errors.append("resting_orders: bad row")
                        continue
                    identity = order.get("order_id")
                    if not isinstance(identity, str) or not identity.strip() or identity in order_ids:
                        read_errors.append("resting_orders: missing or duplicate ID")
                        continue
                    order_ids.add(identity)
                    remaining = order.get("remaining_count_fp")
                    try:
                        if not fixed_count(remaining):
                            raise ValueError
                        resting_terms(order)
                    except ValueError:
                        remaining = None
                        read_errors.append("resting_orders: unreadable count")
                    ticker = order.get("ticker")
                    if not isinstance(ticker, str) or not ticker.strip():
                        ticker = None
                        read_errors.append("resting_orders: missing ticker")
                    resting.append({
                        "ticker": ticker,
                        "outcome_side": order.get("outcome_side"),
                        "no_price": order.get("no_price_dollars"),
                        "remaining": remaining,
                        "order_id": identity,
                    })
    except Exception:
        read_errors.append("resting_orders")

    if builtin:
        current = None if "balance" in read_errors else cash + pv
        summary = governor_preview(gov, before, current)
        if current is not None and summary["daily_pnl_cents"] is None:
            read_errors.append("governor")
    else:
        # Preserve the public injection point for custom check adapters.
        summary = (await gov.check(current_equity_cents=cash + pv)).to_dict()

    return {
        "governor": summary,
        "cash": cash / 100.0 if "balance" not in read_errors else None,
        "portfolio": pv / 100.0 if "balance" not in read_errors else None,
        "equity": (cash + pv) / 100.0 if "balance" not in read_errors else None,
        "positions": positions,
        "resting_orders": resting,
        "read_errors": list(dict.fromkeys(read_errors)),
    }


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
    method: Optional[str] = None,
    *,
    submission_route: str = "python",
) -> Dict[str, Any]:
    """Place ONE order through the full guard stack, journaling the prediction.

    Guards (abort on first failure): governor not halted -> Edge Policy gate
    (block a category/method your settled record proves loses; haircut an
    overconfident est_prob) -> market active & tradeable -> price in 1..99c ->
    size capped to position+cash limits >= 1. A submission first persists a
    pending decision. A dry run leaves the journal untouched.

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
    from kalshi_toolbox.agent.policy import (load_policy, apply_policy, policy_matches,
                                  DEFAULT_POLICY_PATH)
    from kalshi_toolbox.agent.settle import series_category

    from kalshi_toolbox.config.settings import settings

    if submission_route not in SUBMISSION_ROUTES:
        return {"ok": False, "reason": "invalid submission route"}
    if type(dry) is not bool or type(override_policy) is not bool:
        return {"ok": False, "reason": "dry and override_policy must be booleans"}
    # The caller may only tighten the configured per-position cap, never widen it.
    configured = settings.trading.max_position_size_pct
    if type(configured) not in (float, int) or not 0 < configured <= 100:
        return {"ok": False, "reason": "invalid configured position cap"}
    cap_pct = float(Fraction(str(configured)) / 100)
    if type(max_position_pct) not in (float, int) or not 0 < max_position_pct <= 1:
        return {"ok": False, "reason": "invalid position cap fraction"}
    max_position_pct = min(max_position_pct, cap_pct)

    clean = _normalize_ticker(ticker)
    if clean is None:
        return {"ok": False, "reason": f"invalid ticker {ticker!r}"}
    ticker = clean
    side = side.lower() if isinstance(side, str) else ""
    if side not in ("yes", "no"):
        return {"ok": False, "reason": "side must be 'yes' or 'no'"}
    if type(count) is not int or count <= 0:
        return {"ok": False, "reason": "count must be a positive whole number"}
    if est_prob is not None and (type(est_prob) not in (float, int) or not 0 <= est_prob <= 1):
        return {"ok": False, "reason": "est_prob must be a probability from 0 to 1"}
    if not dry:
        try:
            journal = SubmissionJournal.snapshot(journal_path)
        except Exception as exc:
            return _journal_refusal(exc)
    if submission_route == "simulation":
        # Never relax exchange checks based on a caller-supplied route alone.
        from kalshi_toolbox.sim.exchange import SimExchange

        if type(kalshi_client) is not SimExchange:
            return {"ok": False, "reason": "invalid submission route"}
    # Edge Policy gate — the settled record constrains the next decision.
    policy_note: Optional[Dict[str, Any]] = None
    haircut_applied = False
    resolved_policy_path = str(runtime_file(DEFAULT_POLICY_PATH, policy_path).absolute())
    policy_check = None
    try:
        policy = load_policy(resolved_policy_path, strict=True)
        policy_check = partial(policy_matches, resolved_policy_path, policy)
    except RecordError:
        if submission_route == "mcp":
            # A model cannot review an unreadable rule. Keep the path local.
            return {"ok": False, "reason": "policy_unreadable"}
        if not override_policy:
            return {"ok": False, "reason": "policy_unreadable",
                    "policy_path": resolved_policy_path}
        policy_note = {"overridden_unreadable_policy": resolved_policy_path}
        policy = None

    gov = governor or RiskGovernor(kalshi_client=kalshi_client)
    decision = await gov.check()
    if decision.halted:
        return {"ok": False, "reason": "governor_halted", "governor": decision.to_dict()}

    if policy:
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

    quote = None
    try:
        if submission_route == "simulation":
            # Replays use a historical clock and their own simulated depth model.
            ask = kalshi_client.replay_ask(ticker, side)
        else:
            quote = await fetch_active_quote(kalshi_client, ticker)
            ask = quote.at_touch(side, "buy")
    except (ValueError, OverflowError):
        return {"ok": False, "reason": "market_not_tradeable"}
    if ask is None:
        return {"ok": False, "reason": "no ask to buy from"}
    chosen = price if price is not None else ask
    price_cents = _limit_cents(chosen)
    if price_cents is None:
        return {"ok": False, "reason": "price out of range 1..99 whole cents"}

    bal = await kalshi_client.get_balance()
    try:
        cash = amount_cents(bal, "balance")
    except ValueError:
        return {"ok": False, "reason": "cash_unreadable"}
    try:
        commitments = await _entry_commitments(
            kalshi_client, ticker, price_cents,
            snapshot=quote is not None and (not dry or submission_route in ("cli", "mcp")),
            side=side if quote is not None else None,
        )
    except Exception:
        return {"ok": False, "reason": "exposure_unreadable"}
    if quote is not None and not quote.current():
        return {"ok": False, "reason": "market_not_tradeable"}
    if commitments.opposite:
        return {"ok": False, "reason": "opposite_exposure"}
    n, cap_reason = cap_count(count, price_cents, decision.current_equity_cents,
                              cash, max_position_pct, commitments.cents)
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

    result = {
        "ok": True, "dry": dry, "ticker": ticker, "side": side, "count": n,
        "price_cents": price_cents, "edge": edge, "cap_reason": cap_reason,
        "order_id": None, "journaled": False,
    }
    if policy_note:
        result["policy_note"] = policy_note
    if dry:
        if policy_check is not None and policy_check() is not True:
            return {"ok": False, "reason": "policy_changed", "journaled": False}
        return result

    kwargs = {"ticker": ticker, "client_order_id": str(uuid.uuid4()), "side": side,
              "action": "buy", "count": n, "type_": type_}
    kwargs["no_price" if side == "no" else "yes_price"] = price_cents
    if expiration_ts is not None:
        kwargs["expiration_ts"] = expiration_ts
    record = make_decision_record(
        ticker=ticker, side=side, count=n, price=price_cents / 100.0, est_prob=est_prob,
        edge=edge, rationale=rationale, category=category, submission_route=submission_route,
        method=method, policy_note=policy_note,
    )

    async def unchanged(equity: int) -> bool:
        # A journal reservation cannot lock the exchange. Re-read after
        # the final governor check and refuse to resize a recorded order.
        if equity != decision.current_equity_cents or commitments.evidence is None:
            return False
        latest = await _entry_commitments(kalshi_client, ticker, price_cents, snapshot=True, side=side)
        now, marks = balance_cents(await kalshi_client.get_balance())
        limit = settings.trading.max_position_size_pct
        return (now == cash and now + marks == equity and latest == commitments
                and type(limit) is type(configured) and limit == configured)

    return await _submit_journaled(
        kalshi_client, journal, kwargs, record, result, quote=quote, policy_check=policy_check,
        entry_check=unchanged,
    )


def resolve_sell(position_fp, requested_count: Optional[int] = None):
    """Resolve a close request to (side, count). Sells the side actually held
    (YES if position_fp>0 else NO) and never more than is held. Returns
    (None, 0) for a flat position."""
    fp = signed_count(str(position_fp))
    if not fp:
        return None, 0
    side = "yes" if fp > 0 else "no"
    held = int(fp.copy_abs())  # Never round a fractional holding up.
    count = held if requested_count is None else min(int(requested_count), held)
    return side, max(0, count)


async def close_position(
    kalshi_client,
    ticker: str,
    count: Optional[int] = None,
    price: Optional[float] = None,
    rationale: str = "close position",
    dry: bool = True,
    journal_path: Optional[str] = None,
    *,
    submission_route: str = "python",
) -> Dict[str, Any]:
    """Preview or request a reduce-only IOC sale with a whole-cent price floor.

    Limit quantity to whole contracts held net of prior orders. The caller
    must establish ownership separately. A manual stop blocks dispatch. An
    acknowledgement can report zero or partial execution. Reconcile fills
    and residual inventory independently before taking any further action.
    """
    if submission_route not in SUBMISSION_ROUTES:
        return {"ok": False, "reason": "invalid submission route"}
    if type(dry) is not bool:
        return {"ok": False, "reason": "dry must be a boolean"}
    clean = _normalize_ticker(ticker)
    if clean is None:
        return {"ok": False, "reason": f"invalid ticker {ticker!r}", "ticker": ticker}
    ticker = clean
    if count is not None and (type(count) is not int or count <= 0):
        return {"ok": False, "reason": "count must be a positive whole number", "ticker": ticker}
    if not dry:
        try:
            journal = SubmissionJournal.snapshot(journal_path)
        except Exception as exc:
            return _journal_refusal(exc)
    if submission_route == "simulation":
        return {"ok": False, "reason": "invalid submission route"}
    try:
        rows = await fetch_all_pages(kalshi_client.get_positions, "market_positions",
                                     ticker=ticker, page_size=None)
        mine = position_for(rows, ticker)
        fp = position_size(mine, ticker) if mine is not None else Decimal(0)
    except Exception:
        return {"ok": False, "reason": "position_unreadable", "ticker": ticker}
    side, n = resolve_sell(fp, count)
    if not side:
        return {"ok": False, "reason": "no position to close", "ticker": ticker}
    if n < 1:
        return {"ok": False, "reason": "fractional holding only", "ticker": ticker}

    try:
        initial = evidence_key(mine)
        sale = await available_to_sell(kalshi_client, ticker, side, with_evidence=True)
        if sale.position_key != initial:
            raise ValueError("Position changed during review")
        sellable = sale.available
    except Exception:
        return {"ok": False, "reason": "sellable_unreadable", "ticker": ticker, "side": side}
    n = min(n, math.floor(sellable))
    if n < 1:
        return {"ok": False, "reason": "nothing sellable (resting orders cover the holding)",
                "ticker": ticker, "side": side}

    try:
        quote = await fetch_active_quote(kalshi_client, ticker)
    except (ValueError, OverflowError):
        return {"ok": False, "reason": "market_not_tradeable"}
    bid = quote.at_touch(side, "sell")
    if bid is None:
        return {"ok": False, "reason": "no bid to sell into",
                "ticker": ticker, "side": side, "count": n}
    sell_price = price if price is not None else bid
    price_cents = _limit_cents(sell_price)
    if price_cents is None:
        return {"ok": False, "reason": "price out of range 1..99 whole cents",
                "ticker": ticker, "side": side, "count": n}

    result = {"ok": True, "dry": dry, "ticker": ticker, "side": side, "action": "sell",
              "reduce_only_ioc": True, "execution_status": "preview" if dry else "unverified",
              "count": n, "price_cents": price_cents, "order_id": None, "journaled": False}
    if dry:
        return result

    kwargs = {"ticker": ticker, "client_order_id": str(uuid.uuid4()), "side": side,
              "action": "sell", "count": n, "type_": "limit", "reduce_only": True}
    kwargs["yes_price" if side == "yes" else "no_price"] = price_cents
    record = make_decision_record(
        ticker=ticker, side=side, count=n, price=price_cents / 100.0, action="sell",
        rationale=rationale, submission_route=submission_route,
    )
    return await _submit_journaled(
        kalshi_client, journal, kwargs, record, result, quote=quote, exit_review=sale
    )

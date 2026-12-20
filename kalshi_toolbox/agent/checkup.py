"""Read-only account and local evidence checks. Only fixed review codes leave this module."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timezone
from decimal import Decimal

from kalshi_toolbox.agent.journal import DEFAULT_JOURNAL_PATH
from kalshi_toolbox.agent.order_links import OrderReferences
from kalshi_toolbox.agent.outcome_review import history_matches
from kalshi_toolbox.agent.policy import load_policy, policy_is_well_formed
from kalshi_toolbox.agent.receipt_check import REVIEW as RECEIPT_REVIEW, check_database
from kalshi_toolbox.agent.settle import load_settlements
from kalshi_toolbox.agent.submissions import read_submission_rows, unresolved, validate_claims
from kalshi_toolbox.risk.risk_governor import RiskGovernor, evaluate_risk, roll_state, runtime_file
from kalshi_toolbox.utils.balances import (
    balance_cents, exact_amounts, fixed_count, signed_count,
)
from kalshi_toolbox.utils.exposure import holding_cost, matches_market, resting_cost
from kalshi_toolbox.utils.order_evidence import position_size
from kalshi_toolbox.utils.daily_receipts import DailyReceipts
from kalshi_toolbox.utils.pagination import fetch_all_pages

REVIEW = {
    "account_read": "Could not verify the account. Check credentials, environment and connection.",
    "balance": "Balance fields are incomplete or equity is unusable.",
    "positions": "Holdings could not be read completely. Check all pages in the exchange.",
    "orders": "Resting orders could not be verified. Check order activity.",
    "resting_match": "An open order overlaps a local claim. Verify request IDs, partial fills and remaining size.",
    "receipt_overlap": "Local records share an order or request ID. Reconcile before combining their totals.",
    "gross_size": "Gross face value on a market exceeds the position threshold. Review possible fills.",
    "basis": "Held cost basis could not be verified. Check the exchange position data.",
    "held_size": "Held cost on a market exceeds the position threshold. Review existing exposure.",
    "cash": "Gross resting face value exceeds cash. Check commitments and fees.",
    "halt": "Inspect the local halt flag and loss limits before taking risk.",
    "baseline": "Verify the governor baseline and cash flows. No state has been initialized or reset.",
    "policy": "Verify the saved policy and its date before relying on it.",
    "journal": "Decision journal unavailable or malformed. Verify and reconcile from original records.",
    "pending": "Unknown order outcomes need reconciliation. Check the exchange before retrying.",
    **RECEIPT_REVIEW,
    "daily": "Review pending or incomplete daily order receipts against exchange records.",
    "history": "Check journal coverage, settlements and saved policy inputs. Review order IDs with attribution.",
    "runtime": "Local state is unreadable. Verify the runtime directory and file permissions.",
}


@exact_amounts()
def _face(rows: list, *, resting: bool) -> dict[str, Decimal]:
    """Gross $1 contract face. Deliberately do not net resting orders against holdings."""
    totals = defaultdict(Decimal)
    seen = set()
    for row in rows:
        ticker = row["ticker"]
        identity = row["order_id"] if resting else ticker
        if (
            not all(isinstance(k, str) and k.strip() for k in (ticker, identity))
            or identity in seen
        ):
            raise ValueError("missing or duplicate identity")
        seen.add(identity)
        matches_market(row, ticker)
        if resting:
            # The account check requires the current fixed-point field.
            fixed_count(row["remaining_count_fp"])
            # Check any reported prices but keep the entire face as committed.
            count, _ = resting_cost(row)
        else:
            count = position_size(row, ticker)
        if count:
            totals[ticker] += abs(count)
    return dict(totals)


@exact_amounts()
def _history_checks(
    today: date, holdings: dict[str, Decimal] | None
) -> tuple[list[str], OrderReferences]:
    issues = []
    policy = load_policy()
    try:
        if not policy_is_well_formed(policy):
            raise ValueError
        meta = policy["meta"]
        generated = date.fromisoformat(meta["generated_date"])
        if not 0 <= (today - generated).days <= 7:
            issues.append("policy")
    except (TypeError, KeyError, ValueError):
        policy = {}
        issues.append("policy")

    try:
        path = runtime_file(DEFAULT_JOURNAL_PATH)
        if not path.is_file():
            raise ValueError
        recorded = defaultdict(Decimal)
        rows = read_submission_rows(path)
        if any(map(unresolved, rows)):
            issues.append("pending")
        validate_claims(rows, allow_open=False)
        references = OrderReferences.collect(rows)
        for row in rows:
            if unresolved(row) or row.get("voided"):
                continue
            side = {"yes": 1, "no": -1}[row["side"]]
            direction = {"buy": 1, "sell": -1}[row["action"]]
            size = fixed_count(str(row["count"]))
            if size <= 0:
                raise ValueError
            if row.get("outcome") is not None:
                if not isinstance(row["outcome"], dict) or not row["outcome"]:
                    raise ValueError
                continue
            recorded[row["ticker"]] += side * direction * size
        # Unfilled orders, manual trades and partial closes can all explain
        # differences. Only flag them. Never infer fills or rewrite the journal.
        net = {k: v for k, v in recorded.items() if v}
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError):
        return issues + ["journal"], OrderReferences()

    try:
        matches = history_matches(rows, load_settlements(strict=True), policy)
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError):
        matches = False
    if not matches or (holdings is not None and holdings != net):
        issues.append("history")
    return issues, references


def _basis_above(rows: list, holdings: dict[str, Decimal], cap: Decimal) -> bool:
    """Compare the exchange's remaining cost basis, excluding fees, with the cap in dollars."""
    above = False
    for row in rows:
        if row["ticker"] in holdings:
            if "market_exposure_dollars" not in row:
                raise ValueError("missing cost basis")
            _, cost = holding_cost(row, row["ticker"])
            if cost > holdings[row["ticker"]]:
                raise ValueError("invalid cost basis")
            above |= cost > cap
    return above


def _baseline_checks(governor: RiskGovernor, today: date, equity: int) -> list[str]:
    issues = []
    if governor.is_manually_halted():
        issues.append("halt")
    state = governor.load_state()
    if not state or not equity:
        return issues + ["baseline"]
    last = date.fromisoformat(state["date"])
    if not 0 <= (today - last).days <= 1 or int(state["peak_equity_cents"]) <= 0:
        issues.append("baseline")
    # Preview the normal UTC rollover in memory only. check() would save it.
    preview = roll_state(state, equity, today.isoformat())
    decision = evaluate_risk(
        equity,
        preview["sod_equity_cents"],
        preview["peak_equity_cents"],
        governor.max_daily_loss_pct,
        governor.max_drawdown_pct,
    )
    if decision.halted and "halt" not in issues:
        issues.append("halt")
    return issues


async def checkup(client, *, today: date | None = None) -> list[str]:
    """Only balance, position and resting-order GETs. Never return exchange values or errors."""
    from kalshi_toolbox.config.settings import settings

    today = today or datetime.now(timezone.utc).date()
    issues = []
    cash = equity = 0
    try:
        available, value = balance_cents(await client.get_balance())
        if available + value <= 0:
            raise ValueError
        cash, equity = available, available + value
    except Exception:
        issues.append("balance")

    positions, orders = {}, {}
    signed = None
    try:
        position_rows = await fetch_all_pages(client.get_positions, "market_positions")
        positions = _face(position_rows, resting=False)
        signed = {
            r["ticker"]: signed_count(r["position_fp"])
            for r in position_rows
            if r["ticker"] in positions
        }
    except Exception:
        issues.append("positions")
    resting = OrderReferences()
    try:
        order_rows = await fetch_all_pages(client.get_orders, "orders", status="resting")
        orders = _face(order_rows, resting=True)
        resting = OrderReferences.collect(order_rows)
    except Exception:
        order_rows = []
        issues.append("orders")

    try:
        if equity:
            with exact_amounts():
                limit = Decimal(str(settings.trading.max_position_size_pct))
                if not Decimal(0) < limit <= 100:
                    raise ValueError
                cap = equity * limit / 10000
                if signed is not None:
                    try:
                        if _basis_above(position_rows, positions, cap):
                            issues.append("held_size")
                    except (KeyError, ValueError, ArithmeticError):
                        issues.append("basis")
                if any(
                    positions.get(k, 0) + orders.get(k, 0) > cap
                    for k in positions.keys() | orders.keys()
                ):
                    issues.append("gross_size")
                if sum(orders.values()) * 100 > cash:
                    issues.append("cash")
        issues.extend(_baseline_checks(RiskGovernor(), today, equity))
        history, recorded = _history_checks(today, signed)
        issues.extend(history)
        # Matching net quantities cannot rule out a live remainder or a
        # duplicate claim. Compare exact IDs only, never infer ownership.
        if recorded.overlaps(resting):
            issues.append("resting_match")
        try:
            daily = DailyReceipts()
            daily_ids = OrderReferences(frozenset(daily.orders), frozenset(daily.requests))
            if recorded.overlaps(daily_ids):
                issues.append("receipt_overlap")
            recorded = recorded.combined(daily_ids)
            if any(daily.conflicts_with_resting(row) for row in order_rows):
                issues.append("resting_match")
        except Exception:
            issues.append("daily")
        issues.extend(check_database(resting=resting, recorded=recorded))
    except Exception:
        issues.append("runtime")
    return list(dict.fromkeys(issues))


async def run_checkup() -> list[str]:
    from kalshi_toolbox.clients.kalshi_client import KalshiClient

    client = KalshiClient()
    try:
        return await checkup(client)
    finally:
        await client.close()

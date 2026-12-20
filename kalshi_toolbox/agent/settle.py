"""Track recent primary-account settlements in a private log.

Recorded payouts are one component of account results. They cannot establish
the operator, verify a trade's origin or establish a strategy's performance.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, List, Optional

from kalshi_toolbox.agent.settlement_math import settlement_cash
from kalshi_toolbox.risk.risk_governor import runtime_file
from kalshi_toolbox.utils.balances import exact_amounts, fixed_amount, fixed_count
from kalshi_toolbox.utils.order_evidence import identifier, require_primary
from kalshi_toolbox.utils.pagination import PaginationError, portfolio_cursor, successful_read
from kalshi_toolbox.utils.records import RecordError, append_locked, read_records, same_records, writer_lock

DEFAULT_SETTLEMENTS_PATH = "data/runtime/settlements.jsonl"


class SettlementEvidenceError(RecordError):
    """A fixed diagnostic category, safe to show without the underlying record."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def verify_settlement_scope(row: dict) -> None:
    """Check optional adapter metadata before a record can contribute to results."""
    if not isinstance(row, dict):
        raise SettlementEvidenceError("format", "Invalid settlement row")
    if not successful_read(row):
        raise SettlementEvidenceError("reply", "Incomplete settlement reply")
    try:
        require_primary(row)
    except ValueError:
        raise SettlementEvidenceError(
            "scope", "Unverified settlement account or exchange partition"
        ) from None
    if "market_ticker" in row:
        try:
            ticker = identifier(row.get("ticker"))
        except ValueError:
            raise SettlementEvidenceError("market", "Invalid settlement market") from None
        if row["market_ticker"] != ticker:
            raise SettlementEvidenceError("market", "Conflicting settlement market")


def verify_settlement_cash(row: dict) -> None:
    try:
        settlement_cash(row)
    except (KeyError, TypeError, ArithmeticError, ValueError):
        raise RecordError("Unverified settlement cash flows. Review the original statement.") from None


def _ledger_number(value: Decimal) -> float:
    number = float(value)
    if Decimal(str(number)) != value:
        raise RecordError("Settlement cannot be recorded without rounding")
    return number


def _amount(rec: dict, key: str) -> Decimal:
    try:
        parse = fixed_count if key in ("yes_count_fp", "no_count_fp") else fixed_amount
        return parse(str(rec.get(key)))
    except ValueError:
        raise RecordError(f"Missing or invalid settlement field {key}") from None


def _revenue(rec: dict) -> Decimal:
    """Use the exact payout. The deprecated integer value drops fractional cents."""
    cents = rec.get("revenue")
    if "revenue" in rec and (type(cents) is not int or cents < 0):
        raise RecordError("Invalid settlement revenue")
    if "revenue_dollars" in rec:
        dollars = _amount(rec, "revenue_dollars")
        if cents is not None and int(dollars * 100) != cents:
            raise RecordError("Conflicting settlement revenue fields")
        return dollars
    if cents is None:
        raise RecordError("Missing settlement revenue")
    return Decimal(cents) / 100


@exact_amounts()
def settlement_pnl(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Realized outcome for one settlement record, or None if no position held.

    Payout less entry cost and fees. Only binary outcomes have a win label.
    https://docs.kalshi.com/api-reference/portfolio/get-settlements
    """
    verify_settlement_scope(rec)
    yc, nc = _amount(rec, "yes_count_fp"), _amount(rec, "no_count_fp")
    if yc <= 0 and nc <= 0:
        fields = ("yes_total_cost_dollars", "no_total_cost_dollars", "fee_cost")
        if _revenue(rec) or any(_amount(rec, key) for key in fields if key in rec):
            raise RecordError("Cash movement without a settled quantity")
        return None
    mixed = yc > 0 and nc > 0
    held_side = "yes" if yc >= nc else "no"
    x = yc if held_side == "yes" else nc
    count = int(x) if x == int(x) else _ledger_number(x)
    result = rec.get("market_result")
    cost = _amount(rec, "yes_total_cost_dollars") + _amount(rec, "no_total_cost_dollars")
    fee = _amount(rec, "fee_cost")
    revenue = _revenue(rec)
    row = {
        "ticker": rec.get("ticker"),
        "event": rec.get("event_ticker"),
        "held_side": held_side,
        **({"mixed_sides": True} if mixed else {}),
        "count": count,
        "won": held_side == result if not mixed and result in ("yes", "no") else None,
        "result": result,
        "cost": _ledger_number(cost),
        "revenue": _ledger_number(revenue),
        "fee": _ledger_number(fee),
        "pnl": _ledger_number(revenue - cost - fee),
        "settled_time": rec.get("settled_time"),
    }
    verify_settlement_cash(row)
    return row


def series_category(ticker: Optional[str]) -> str:
    """The Kalshi *series* code — the natural category for a market.

    Kalshi tickers are ``SERIES-<event>-<market>`` (e.g. ``KXCPI-26JUN-3.2``,
    ``KXNBA-26-SAS``). The series prefix (``KXCPI``, ``KXNBA``) is exactly the
    granularity real edge lessons live at — economic-data buckets, sports
    brackets — so we use it verbatim as the category. Deterministic, no
    hand-maintained taxonomy. Empty string when the ticker is missing.
    """
    if not ticker:
        return ""
    return str(ticker).split("-", 1)[0]


def settlement_to_record(settlement: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Turn one *normalized* settlement (``settlement_pnl`` shape) into a
    journal-shaped SETTLED record so the learnings/policy pipeline can learn from
    authoritative outcomes, not just my own journaled trades.

    ``side`` = the held side; ``category`` = the Kalshi series; ``outcome`` =
    ``{won, pnl}`` from the settlement. ``est_prob`` is None — a settlement
    carries no *prediction*, so these records inform blocks/side-warnings (from
    realized pnl) but never calibration/haircuts (which need a real est_prob).
    Provenance is tagged ``source="settlement"`` — deliberately NOT ``method``,
    which means *research method* ("manual"/"workflow") and is a blockable
    dimension; a data source must not masquerade as a losing strategy. ``price``
    is the average entry price (cost/count). Returns None when no side was held.
    PURE.
    """
    verify_settlement_scope(settlement)
    if settlement.get("mixed_sides"):
        return None
    side = settlement.get("held_side")
    result = settlement.get("result")
    if side not in ("yes", "no") or result not in ("yes", "no"):
        return None
    verify_settlement_cash(settlement)
    x = fixed_count(str(settlement["count"]))
    count = int(x) if x == int(x) else _ledger_number(x)
    price = round(float(settlement["cost"]) / count, 6)
    return {
        "ticker": settlement.get("ticker"),
        "side": side,
        "action": "buy",
        "count": count,
        "price": price,
        "est_prob": None,
        "edge": None,
        "rationale": "",
        "category": series_category(settlement.get("ticker")),
        "order_id": None,
        "source": "settlement",
        "outcome": {
            # Recompute from (held side == result) rather than trusting the
            # upstream ``won`` — this drives the policy's block signal, so keep it
            # decoupled from any future change to settlement_pnl's semantics.
            "won": side == result,
            "pnl": float(settlement["pnl"]),
            "settled_time": settlement.get("settled_time"),
        },
    }


async def fetch_settlements(kalshi_client, limit: int = 200) -> List[Dict[str, Any]]:
    """Bounded recent primary history. Validate the last page before applying the limit."""
    if type(limit) is not int or limit < 1:
        raise RecordError("Invalid settlement limit")
    out: List[Dict[str, Any]] = []
    seen = set()
    cursor = None
    for _ in range(10):
        # The endpoint otherwise defaults to every accessible subaccount.
        params = {"limit": min(limit, 200), "subaccount": 0}
        if cursor:
            params["cursor"] = cursor
        resp = await kalshi_client._make_authenticated_request(
            "GET", "/trade-api/v2/portfolio/settlements", params=params)
        if not isinstance(resp, dict) or not isinstance(resp.get("settlements"), list):
            raise RecordError("Malformed settlements page")
        try:
            cursor = portfolio_cursor(resp)
        except PaginationError:
            raise RecordError("Invalid settlements page or cursor") from None
        if cursor in seen:
            raise RecordError("Invalid or repeated settlements cursor")
        out.extend(unseen_settlements(out, resp["settlements"]))
        if cursor == "" or len(out) >= limit:
            return out[:limit]
        seen.add(cursor)
    raise RecordError("Settlement page limit reached before requested coverage")


def load_settlements(path: str = DEFAULT_SETTLEMENTS_PATH, *, strict: bool = False) -> List[Dict[str, Any]]:
    p = runtime_file(DEFAULT_SETTLEMENTS_PATH, path)
    rows = read_records(p, strict=strict, exact_numbers=strict)
    if not strict:
        return rows
    unique = unseen_settlements([], rows)
    for row in unique:
        verify_settlement_cash(row)
    return unique


def unseen_settlements(existing: list[dict], rows: list[dict]) -> list[dict]:
    """Accept exact repeats once. A case variant needs review, never a second payout."""
    seen = {}
    new = []
    for i, row in enumerate((*existing, *rows)):
        verify_settlement_scope(row)
        try:
            key = identifier(row.get("ticker")).upper()
        except ValueError:
            raise RecordError("Missing or invalid settlement market") from None
        if key in seen:
            if not same_records([seen[key]], [row]):
                raise RecordError("Changed settlement. Reconcile a copy of the local records.")
            continue
        seen[key] = row
        if i >= len(existing):
            new.append(row)
    return new


def record_settlements(rows: List[Dict[str, Any]], path: str = DEFAULT_SETTLEMENTS_PATH) -> List[Dict[str, Any]]:
    """Append unique market settlements after checking account scope and corrections."""
    if not rows:
        return []
    p = runtime_file(DEFAULT_SETTLEMENTS_PATH, path)
    with writer_lock(p):
        new = unseen_settlements(load_settlements(path, strict=True), rows)
        for row in new:
            verify_settlement_cash(row)
        if new:
            append_locked(p, new)
    return new


@exact_amounts()
def summarize_settlements(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Count a named settlement once, with the same conflict checks as the log.

    An entirely anonymous set of rows supports arithmetic examples only. As
    soon as one row identifies a market, every row must identify its market.
    """
    if any(isinstance(row, dict) and row.get("ticker") is not None for row in rows):
        rows = unseen_settlements([], rows)
    n = len(rows)
    binary_n = wins = 0
    pnl = Decimal(0)
    by_side: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        verify_settlement_scope(r)
        verify_settlement_cash(r)
        side = "mixed" if r.get("mixed_sides") else r.get("held_side", "?")
        d = by_side.setdefault(side, {"n": 0, "binary_n": 0, "wins": 0, "pnl": Decimal(0)})
        d["n"] += 1
        if (side != "mixed" and type(r.get("won")) is bool
                and ("result" not in r or r["result"] in ("yes", "no"))):
            binary_n += 1
            d["binary_n"] += 1
            wins += int(r["won"])
            d["wins"] += int(r["won"])
        amount = Decimal(str(r["pnl"]))
        if not amount.is_finite():
            raise RecordError("Invalid settlement result")
        pnl += amount
        d["pnl"] += amount
    for d in by_side.values():
        d["pnl"] = _ledger_number(d["pnl"])
    return {
        "n": n,
        "wins": wins,
        "win_rate": (wins / binary_n if binary_n else None),
        "binary_n": binary_n,
        "pnl": _ledger_number(pnl),
        "by_side": by_side,
    }

"""Evidence for order origins on one shared primary account. No trade actions or writes."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import aclosing
from datetime import date, datetime, timezone
from pathlib import Path

from kalshi_toolbox.agent.fill_terms import Fill, check_execution, execution_time, read_fill
from kalshi_toolbox.agent.journal import compatible_with_account, is_rejection
from kalshi_toolbox.agent.order_terms import verify_saved_terms
from kalshi_toolbox.utils.account_scope import require_primary
from kalshi_toolbox.utils.balances import exact_amounts
from kalshi_toolbox.utils.order_evidence import (
    identifier as _identifier,
    order_path_id,
    requested_direction as _legacy,
    require_primary_subaccount as _primary,
)
from kalshi_toolbox.utils.pagination import iter_pages, successful_read
from kalshi_toolbox.utils.records import read_records

MESSAGES = {
    "journal_linked": "Matched an exchange order to a journal entry. The operator is unverified.",
    "manual_confirmed": "An owner-supplied manual order ID matched.",
    "unassigned": "Some orders have no matching evidence. Leave them unassigned.",
    "conflict": "Inconsistent evidence. Recheck order receipts, quantities and direction.",
    "mixed": "Different sources share a market. Keep its settlement out of strategy results.",
    "market_spelling": "Market labels differ only by case. Verify them before attributing any results.",
    "empty": "No fills in this sample. Verify the account, dates and export.",
    "journal_gap": "Some journal entries lack an exchange ID or are unresolved.",
    "manual_gap": "Some manual IDs are missing from these fills. Verify the window.",
    "journal_required": "Supply --journal with the private decision journal for this account.",
    "input": "Check private JSONL files, primary account scope, IDs and fixed-point fields.",
    "demo_only": "Use --html with --demo alone. The investigation accepts fictional data only.",
    "html": "Could not write the investigation. Choose a new .html path in a writable folder.",
    "account_read": "Could not verify every requested page. Check access, UTC date and cutoff.",
}


@exact_amounts()
def _classify(parts: list[Fill], decisions: list[dict], manual: bool) -> str:
    first = parts[0]
    requests = {p.request for p in parts if p.request is not None}
    if (
        len({(p.ticker, p.exchange, p.direction) for p in parts}) != 1
        or len(decisions) > 1
        or len(requests) > 1
    ):
        return "conflict"
    if not decisions:
        return "manual_confirmed" if manual else "unassigned"
    row = decisions[0]
    if not compatible_with_account(row):
        return "conflict"
    if (
        manual
        or row.get("voided", False) is not False
        or row.get("status") in ("pending", "rejected")
        or row.get("order_outcome") in ("outcome_unknown", "rejected")
        or (requests and row.get("client_order_id") not in requests)
        or ("order_type" in row and first.exchange not in (None, 0))
    ):
        return "conflict"
    # The journal stores requested or reconciled size. A window may contain
    # only a subset of an order's fills. Never infer the remainder.
    try:
        verify_saved_terms(row, allow_open=True)
        if (
            first.ticker == row["ticker"]
            and first.direction == _legacy(row)
            and (
                "exchange_index" not in row
                or (type(row["exchange_index"]) is int and row["exchange_index"] == first.exchange)
            )
        ):
            check_execution(row, parts)
            return "journal_linked"
    except (KeyError, ValueError, TypeError, ArithmeticError, OSError):
        pass
    return "conflict"


def review_sources(
    fills: list[dict], journal: list[dict], manual: list[dict], *, totals: bool = False
) -> dict:
    """Match only exchange order IDs, never local pending markers.

    Never return IDs, market names, cash, rates or text.
    """
    flags = set()
    decisions = defaultdict(list)
    markets: defaultdict[str, set[str]] = defaultdict(set)
    # A request ID can disprove an order link but can never supply a missing one.
    claims = defaultdict(set)
    for row in journal:
        _primary(row)
        oid = row.get("order_id")
        if oid is not None and oid != "":
            oid = order_path_id(oid)
        if "client_order_id" in row:
            request = _identifier(row["client_order_id"])
            # Two journal claims conflict even without a fill in this window.
            # Repeated fills of a single order are handled separately below.
            if request in claims:
                flags.add("conflict")
            claims[request].add(oid)
        if is_rejection(row):
            continue
        # An earlier journal order can raise a spelling warning without
        # supplying an owner or a fill in the current window.
        if isinstance(row.get("ticker"), str):
            markets.setdefault(row["ticker"], set())
        if (
            not oid
            or row.get("status") in ("pending", "rejected")
            or row.get("order_outcome") in ("outcome_unknown", "rejected")
        ):
            flags.add("journal_gap")
        if oid:
            if oid in decisions:
                flags.add("conflict")
            decisions[oid].append(row)
    owner = set()
    for row in manual:
        if set(row) != {"order_id"}:
            raise ValueError("expected only a manual order ID")
        owner.add(order_path_id(row["order_id"]))

    seen: dict[str, Fill] = {}
    orders = defaultdict(list)
    for row in fills:
        fid, fill = _identifier(row["fill_id"]), read_fill(row)
        if fid in seen:
            if seen[fid] != fill:
                raise ValueError("inconsistent repeated fill")
            continue
        seen[fid] = fill
        orders[fill.order].append(fill)
        if fill.request is not None:
            claims[fill.request].add(fill.order)

    disputed = {oid for group in claims.values() if len(group) > 1 for oid in group}
    if not orders:
        flags.add("empty")
    if owner.intersection(decisions):
        flags.add("conflict")
    if owner.difference(orders):
        flags.add("manual_gap")
    counts: Counter[str] = Counter()
    routes: Counter[str] = Counter()
    for oid, parts in orders.items():
        rows = decisions.get(oid, [])
        if oid in disputed:
            source = "conflict"
        else:
            source = _classify(parts, rows, oid in owner)
        counts[source] += 1
        if source == "journal_linked":
            routes[decisions[oid][0].get("submission_route") or "unrecorded"] += 1
        for part in parts:
            markets[part.ticker].add(source)
    if len({ticker.upper() for ticker in markets}) != len(markets):
        flags.add("market_spelling")
    if any(len(sources) > 1 for sources in markets.values()):
        flags.add("mixed")
    flags.update(set(counts) & {"unassigned", "conflict"})
    result = {"observed": sorted(counts), "issues": sorted(flags), "review_required": bool(flags)}
    if totals:
        result["orders"] = dict(sorted(counts.items()))
        result["journal_routes"] = dict(sorted(routes.items()))
    return result


async def _fill_pages(
    client, path: str, lower: int, upper: int
) -> tuple[list[dict], dict[str, Fill]]:
    """Freeze each row before the next await. Overlap belongs between sources only."""

    async def fetch(limit, cursor):
        params = {"subaccount": 0, "min_ts": lower, "max_ts": upper, "limit": limit}
        if cursor:
            params["cursor"] = cursor
        return await client._make_authenticated_request("GET", path, params=params)

    rows, seen = [], {}
    async with aclosing(iter_pages(fetch, "fills")) as stream:
        async for page in stream:
            for raw in page:
                if not isinstance(raw, dict):
                    raise ValueError("invalid fill page")
                row = raw.copy()
                try:
                    fid = _identifier(row.get("fill_id"))
                    execution = read_fill(row)
                except (KeyError, ValueError, TypeError, OSError, ArithmeticError):
                    raise ValueError("invalid fill evidence") from None
                if fid in seen:
                    raise ValueError("repeated fill within source")
                if (
                    execution.created is None
                    or execution.second is None
                    or not lower <= execution.second <= upper
                ):
                    raise ValueError("outside requested window")
                seen[fid] = execution
                rows.append(row)
    return rows, seen


async def primary_fills(client, since: str, now: datetime) -> list[dict]:
    """GET one bounded window across live and archived fills. Never return partial pages."""
    day = date.fromisoformat(since)
    if day.isoformat() != since or now.utcoffset() is None:
        raise ValueError("expected YYYY-MM-DD")
    start = int(datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc).timestamp())
    end = int(now.astimezone(timezone.utc).replace(microsecond=0).timestamp()) - 1
    if not 0 <= start <= end:
        raise ValueError("invalid date range")

    async def cutoff():
        response = await client._make_authenticated_request(
            "GET", "/trade-api/v2/historical/cutoff"
        )
        if not isinstance(response, dict) or not successful_read(response):
            raise ValueError("archive cutoff unavailable")
        require_primary(response)
        return execution_time(response.get("trades_created_ts"))

    # https://docs.kalshi.com/api-reference/historical/get-historical-cutoff-timestamps
    # A fill can appear on both endpoints. Require the source responsible
    # for the exact instant. A matching copy on the other side is allowed.
    boundary = await cutoff()
    split = int(boundary.replace(microsecond=0).timestamp())
    archived: list[dict] = []
    current: list[dict] = []
    history: dict[str, Fill] = {}
    recent: dict[str, Fill] = {}
    if start <= split:
        archived, history = await _fill_pages(
            client, "/trade-api/v2/historical/fills", start, min(end, split + 1)
        )
    if end >= split:
        current, recent = await _fill_pages(
            client, "/trade-api/v2/portfolio/fills", max(start, split - 1), end
        )
    if await cutoff() != boundary:
        raise ValueError("archive cutoff changed")
    for fid in history.keys() & recent.keys():
        if history[fid] != recent[fid]:
            raise ValueError("conflicting archived fill")
    for fid, execution in (history | recent).items():
        if execution.created is None:
            raise ValueError("missing execution time")
        if fid not in (history if execution.created < boundary else recent):
            raise ValueError("fill missing from required source")
    # Preserve the original copies for review_sources to count each fill once.
    return archived + current


async def account_fills(since: str) -> list[dict]:
    from kalshi_toolbox.clients.kalshi_client import KalshiClient

    client = KalshiClient(max_retries=1)
    try:
        return await primary_fills(client, since, datetime.now(timezone.utc))
    finally:
        await client.close()


def load_rows(path: str) -> list[dict]:
    p = Path(path)
    if not p.is_file():
        raise ValueError("missing private file")
    return read_records(p)


def example() -> dict:
    """Use the same opening evidence as the offline investigation."""
    from kalshi_toolbox.agent.investigation import fictional_case

    return dict(fictional_case()["before"]["sources"])

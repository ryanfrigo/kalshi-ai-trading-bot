"""Validate full account lists and ticker-filtered reads.

Use complete_rows when another page means the caller must stop. For full
history, follow the cursor as described at https://docs.kalshi.com/getting_started/pagination.
"""

from collections.abc import AsyncIterator
import re

LOOKUP_PAGE_LIMIT = 200
LOOKUP_MAX_PAGES = 50


def clean_response(value: object) -> bool:
    return (
        isinstance(value, dict)
        and "error" not in value
        and "errors" not in value
        and value.get("success", True) is True
        and value.get("status_code", 200) == 200
    )


def _page_cursor(page: dict) -> str:
    cursor = page.get("cursor")
    if not isinstance(cursor, str) or not cursor.isprintable() or any(c.isspace() for c in cursor):
        raise ValueError("Invalid account cursor")
    return cursor


async def iter_account_pages(
    fetch, key: str, *, max_pages: int = LOOKUP_MAX_PAGES, **filters,
) -> AsyncIterator[list]:
    """Yield batches after checking the response and cursor. Callers validate individual rows.

    Use fetch_all_pages for decisions that require a complete list. The interactive
    close command separately accounts for errors when only earlier pages were read.
    """
    cursor = None
    seen = set()
    for _ in range(max_pages):
        page = await fetch(limit=LOOKUP_PAGE_LIMIT, cursor=cursor, **filters)
        if not clean_response(page) or not isinstance(page.get(key), list):
            raise RuntimeError(f"malformed {key} page")
        try:
            cursor = _page_cursor(page)
        except ValueError:
            raise RuntimeError(f"malformed {key} page cursor") from None
        if cursor in seen:
            raise RuntimeError(f"repeated cursor while paging {key}")
        yield page[key]
        if cursor == "":
            return
        seen.add(cursor)
    raise RuntimeError(f"more than {max_pages} pages of {key}")


async def fetch_all_pages(fetch, key: str, **filters) -> list[dict]:
    """Collect the entire result or raise. Only an explicit empty cursor is terminal."""
    rows = []
    async for batch in iter_account_pages(fetch, key, **filters):
        if not all(clean_response(row) for row in batch):
            raise RuntimeError(f"malformed {key} page row")
        rows.extend(batch)
    return rows


def filtered_page(page: dict, key: str, ticker: str) -> tuple[list[dict], str]:
    """Require a well-formed response and the requested market on every row."""
    if not clean_response(page):
        raise ValueError("Invalid account page")
    cursor = _page_cursor(page)
    rows = page.get(key)
    if not isinstance(rows, list) or any(
        not clean_response(row) or row.get("ticker") != ticker for row in rows
    ):
        raise ValueError("Unreadable or mismatched account row")
    return rows, cursor


def complete_rows(page: dict, key: str, ticker: str) -> list[dict]:
    """An empty cursor is the end marker regardless of the number of rows."""
    rows, cursor = filtered_page(page, key, ticker)
    if cursor:
        raise ValueError("Incomplete account page")
    return rows


def hundredths(value: object, *, signed: bool = False) -> int:
    """Parse a quantity at two decimals without binary rounding or truncation."""
    if type(value) not in (int, float, str):
        raise ValueError("Expected a quantity")
    text = str(value)
    if not re.fullmatch(r"-?[0-9]{1,13}(?:\.[0-9]{1,2})?", text):
        raise ValueError("Invalid quantity precision")
    negative = text.startswith("-")
    if negative and not signed:
        raise ValueError("Expected a nonnegative quantity")
    integer, _, fraction = text.removeprefix("-").partition(".")
    amount = int(integer) * 100 + int(fraction.ljust(2, "0"))
    return -amount if negative else amount


def position_units(page: dict, ticker: str, *, allow_empty: bool = False) -> int:
    """Require unambiguous, signed fixed-point inventory on the requested ticker."""
    rows = complete_rows(page, "market_positions", ticker)
    if allow_empty and not rows:
        return 0
    if len(rows) != 1:
        raise ValueError("Expected a single position")
    return position_row_units(rows[0])


def position_row_units(row: dict, *, allow_legacy: bool = False) -> int:
    """Prefer the signed fixed-point amount. Reject contradictory representations."""
    if allow_legacy and "position_fp" not in row and type(row.get("position")) is int:
        return hundredths(row["position"], signed=True)
    if not isinstance(row.get("position_fp"), str):
        raise ValueError("Expected a signed fixed-point position")
    units = hundredths(row["position_fp"], signed=True)
    if "position" in row and hundredths(row["position"], signed=True) != units:
        raise ValueError("Conflicting inventory")
    return units


def account_ticker(row: dict, key: str = "ticker") -> str:
    ticker = row.get(key)
    if (not isinstance(ticker, str) or not ticker or not ticker.isprintable()
            or any(c.isspace() for c in ticker)):
        raise ValueError("Invalid account ticker")
    return ticker


def inventory_units(rows: list[dict]) -> dict[str, int]:
    """Check every position before deciding that a market is flat or absent."""
    units = {}
    for row in rows:
        ticker = account_ticker(row)
        if ticker in units:
            raise ValueError("Repeated position ticker")
        units[ticker] = position_row_units(row)
    return units


def remaining_units(row: dict) -> int:
    """A malformed remaining amount cannot be masked by a different field."""
    if row.get("status", "resting") != "resting":
        raise ValueError("Expected a resting order")
    raw = row.get("remaining_count_fp", row.get("remaining_count"))
    if "remaining_count_fp" in row and not isinstance(raw, str):
        raise ValueError("Expected fixed-point remaining count")
    units = hundredths(raw)
    if "remaining_count" in row and hundredths(row["remaining_count"]) != units:
        raise ValueError("Conflicting remaining counts")
    return units

"""Bounded reads of cursor-paginated Kalshi lists."""

from contextlib import aclosing
from copy import deepcopy
from typing import Any, AsyncGenerator, Callable

from kalshi_toolbox.utils.account_scope import require_primary
from kalshi_toolbox.utils.strict_json import successful_reply

PAGE_LIMIT = 200
MAX_PAGES = 50
_PORTFOLIO_DEFAULT = 100
_PORTFOLIO_MAX = 1000
_PORTFOLIO_LISTS = frozenset(
    {"market_positions", "event_positions", "orders", "fills", "settlements"}
)


class PaginationError(RuntimeError):
    """An incomplete or ambiguous page sequence."""


class PageLimitReached(PaginationError):
    """The page budget ended before the final cursor."""


def successful_read(response: dict) -> bool:
    """A partial or failed reply cannot prove an empty account or market list.

    Adapters may include response metadata alongside the data. If supplied,
    require the same successful read as the HTTP client, without coercion.
    """
    return successful_reply(response, expected_status=200)


def evidence_cursor(response: dict) -> str:
    """Only an explicit empty cursor can end an evidence listing.

    https://docs.kalshi.com/getting_started/pagination
    """
    cursor = response.get("cursor")
    if (
        not successful_read(response)
        or not isinstance(cursor, str)
        or not cursor.isprintable()
        or any(char.isspace() for char in cursor)
    ):
        raise PaginationError("incomplete evidence page")
    return cursor


def portfolio_cursor(response: dict) -> str:
    """A different account or exchange in the envelope invalidates even an empty page.

    The rows can have their own scope rules. For example, a combined fill audit
    checks each exchange index independently within the primary account.
    """
    cursor = evidence_cursor(response)
    try:
        require_primary(response)
    except ValueError:
        raise PaginationError("unexpected portfolio page scope") from None
    return cursor


def _portfolio_limit(value: object) -> int:
    # https://docs.kalshi.com/api-reference/orders/get-orders
    if value is None:
        return _PORTFOLIO_DEFAULT
    if type(value) is not int or not 1 <= value <= _PORTFOLIO_MAX:
        raise PaginationError("invalid portfolio page size")
    return value


async def iter_pages(
    fetch: Callable,
    key: str,
    *,
    allow_null: bool = False,
    page_size: int | None = PAGE_LIMIT,
    max_pages: int = MAX_PAGES,
    **kw,
) -> AsyncGenerator[list[dict[str, Any]], None]:
    """Require an explicit list and exhaust the cursor or fail the read.

    Only callers with independent proof for every record (fills) may opt into
    treating a null list as empty. A short page can still have a successor.
    Scope direct consumption with contextlib.aclosing so validation errors
    finish the generator before the caller closes the event loop.
    """
    seen = set()
    if page_size is not None:
        kw.update(limit=page_size, cursor=None)
    limit = _portfolio_limit(kw.get("limit")) if key in _PORTFOLIO_LISTS else None
    for _ in range(max_pages):
        response = await fetch(**kw)
        if not isinstance(response, dict) or key not in response:
            raise PaginationError(f"malformed {key} page")
        cursor: object
        if key in _PORTFOLIO_LISTS:
            cursor = portfolio_cursor(response)
        elif key == "markets":
            cursor = evidence_cursor(response)
        else:
            cursor = response.get("cursor")
        page = response[key]
        if page is None and allow_null:
            page = []
        if not isinstance(page, list):
            raise PaginationError(f"malformed {key} page")
        if limit is not None:
            # https://docs.kalshi.com/api-reference/portfolio/get-positions
            # The limit counts events, including when the caller wants markets.
            # Older adapters may omit the event totals altogether.
            counted = response.get("event_positions", []) if key == "market_positions" else page
            if not isinstance(counted, list):
                raise PaginationError("malformed event positions")
            if len(counted) > limit:
                raise PaginationError(f"oversized {key} page")
        yield page
        if cursor is None or cursor == "":
            return
        if not isinstance(cursor, str) or not cursor.strip():
            raise PaginationError(f"malformed cursor while paging {key}")
        if cursor in seen:
            raise PaginationError(f"repeated cursor while paging {key}")
        seen.add(cursor)
        kw["cursor"] = cursor
    raise PageLimitReached(f"more than {max_pages} pages of {key}")


async def fetch_all_pages(fetch: Callable, key: str, **kw) -> list[dict[str, Any]]:
    """Return rows only after the final page. Use this for all exposure checks."""
    rows = []
    async with aclosing(iter_pages(fetch, key, **kw)) as page_stream:
        async for page in page_stream:
            # A client can reuse a response buffer on its next read.
            rows.extend(deepcopy(page) if key in _PORTFOLIO_LISTS else page)
    return rows

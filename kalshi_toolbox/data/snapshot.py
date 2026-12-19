"""Schema of a daily market snapshot, shared by capture and offline review.

Sources: https://docs.kalshi.com/api-reference/events/get-events
https://docs.kalshi.com/getting_started/fixed_point_migration
"""

from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal

from kalshi_toolbox.utils.balances import fixed_amount, fixed_count
from kalshi_toolbox.utils.order_evidence import identifier
from kalshi_toolbox.utils.pagination import PaginationError
from kalshi_toolbox.utils.records import same_records

PRICES = {
    "yes_ask": "yes_ask_dollars",
    "yes_bid": "yes_bid_dollars",
    "no_ask": "no_ask_dollars",
    "no_bid": "no_bid_dollars",
    "last": "last_price_dollars",
}
VOLUMES = {"vol24": "volume_24h_fp", "vol": "volume_fp", "oi": "open_interest_fp"}
SIZE_KEYS = ("yes_bid_size_fp", "yes_ask_size_fp")
INACTIVE = {"initialized", "inactive", "closed", "determined", "disputed", "amended", "finalized"}


class SnapshotError(PaginationError):
    """A fixed error code. Never include raw market data in a diagnostic."""


def utc_time(value: str) -> datetime:
    if not isinstance(value, str):
        raise SnapshotError("timestamp")
    try:
        stamp = datetime.fromisoformat(
            value.removesuffix("Z") + ("+00:00" if value.endswith("Z") else "")
        )
        if stamp.utcoffset() is not None:
            return stamp.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        pass
    raise SnapshotError("timestamp")


def _price(value: str) -> Decimal:
    price = fixed_amount(value)
    if price > 1 or price.as_tuple().exponent < -4:
        raise ValueError("invalid price")
    return price


def _fields(row: dict, *, wire: bool) -> dict:
    """The API supplies fixed-point strings. The gzip format stores numeric dollars."""
    values = {}
    for names, convert, code in (
        (PRICES, _price, "price_schema"),
        (VOLUMES, fixed_count, "volume_schema"),
    ):
        try:
            for key, source in names.items():
                raw = row[source if wire else key]
                if not wire and type(raw) not in (float, int):
                    raise ValueError
                values[key] = convert(raw if wire else str(raw))
        except (ValueError, KeyError):
            raise SnapshotError(code) from None
    for side, other in (("yes", "no"), ("no", "yes")):
        bid, ask = values[side + "_bid"], values[side + "_ask"]
        opposite = values[other + "_ask"]
        if (ask and bid > ask) or (0 < bid < 1 and 0 < opposite < 1 and bid + opposite != 1):
            raise SnapshotError("conflicting_quotes")
    return {key: float(value) for key, value in values.items()}


def _id(value) -> str:
    try:
        return identifier(value)
    except ValueError:
        raise SnapshotError("identity") from None


def snapshot_rows(events, captured_at: str, *, seen: set | None = None) -> list[dict]:
    """Normalize active markets. A renamed field cannot silently become zero."""
    seen = set() if seen is None else seen
    rows = []
    for event in events:
        if not isinstance(event, dict) or not isinstance(event.get("markets"), list):
            raise SnapshotError("nested_markets")
        category = event.get("category", "")
        if not isinstance(category, str):
            raise SnapshotError("nested_markets")
        for market in event["markets"]:
            if not isinstance(market, dict):
                raise SnapshotError("nested_markets")
            ticker = _id(market.get("ticker"))
            if ticker in seen:
                raise SnapshotError("duplicate_market")
            seen.add(ticker)
            status = market.get("status")
            if isinstance(status, str) and status in INACTIVE:
                continue
            if status != "active":
                raise SnapshotError("market_status")
            extra = {}
            if "event_ticker" in market or "event_ticker" in event:
                parent = _id(event.get("event_ticker", market.get("event_ticker")))
                if market.get("event_ticker", parent) != parent:
                    raise SnapshotError("identity")
                extra["event_ticker"] = parent
            for key in SIZE_KEYS:
                if key in market:
                    try:
                        fixed_count(market[key])
                    except ValueError:
                        raise SnapshotError("size_schema") from None
                    extra[key] = market[key]
            utc_time(market.get("close_time"))
            rows.append(
                {
                    "ts": captured_at,
                    "ticker": ticker,
                    "cat": category,
                    **extra,
                    **_fields(market, wire=True),
                    "close": market["close_time"],
                }
            )
    return rows


def checked_snapshot(events, captured_at: str) -> list[dict]:
    """Require a complete source page and an aware capture time."""
    utc_time(captured_at)
    return snapshot_rows(events, captured_at)


def date_bound(raw: str) -> date | None:
    if raw == "":
        return None
    if not isinstance(raw, str) or len(raw) != 8 or not raw.isascii() or not raw.isdigit():
        raise ValueError("Expected YYYYMMDD")
    return date.fromisoformat(raw)


@dataclass
class Day:
    at: datetime
    rows: list[dict]
    warnings: set[str]


def check_rows(day: date, rows: list[dict], parents: dict[str, str]) -> Day:
    """Validate a whole file before exposing one market to a strategy."""
    if not rows:
        raise SnapshotError("empty")
    stamp = rows[0].get("ts")
    at = utc_time(stamp)
    start = rows[0].get("capture_started_at")
    if at.date() != day:
        raise SnapshotError("timestamp")
    warnings = set()
    if "capture_started_at" not in rows[0]:
        warnings.add("legacy_time")
    elif not (utc_time(start).date() == day and utc_time(start) <= at):
        raise SnapshotError("timestamp")

    unique, links = {}, {}
    quoted = False
    for row in rows:
        if (
            row.get("ts") != stamp
            or row.get("capture_started_at") != start
            or (("capture_started_at" in row) != ("capture_started_at" in rows[0]))
        ):
            raise SnapshotError("timestamp")
        if any(
            k in row
            for k in (
                "result",
                "settlement_ts",
                "settled_ts",
                "settlement_value",
                "yes_settlement_value_dollars",
                "settlement_value_dollars",
                "yes_value",
                "outcome",
                "won",
                "pnl",
            )
        ):
            raise SnapshotError("outcomes_in_input")
        ticker = _id(row.get("ticker"))
        if ticker in unique:
            if not same_records([unique[ticker]], [row]):
                raise SnapshotError("duplicate_market")
            warnings.add("duplicate_row")
            continue
        unique[ticker] = row
        if "event_ticker" in row:
            event = _id(row["event_ticker"])
            if event != parents.get(ticker, event):
                raise SnapshotError("identity")
            links[ticker] = event
        else:
            warnings.add("missing_events")
        prices = _fields(row, wire=False)
        if not isinstance(row.get("cat", ""), str):
            raise SnapshotError("identity")
        for key in SIZE_KEYS:
            if key not in row:
                warnings.add("missing_depth")
                continue
            try:
                fixed_count(row[key])
            except ValueError:
                raise SnapshotError("size_schema") from None
        if utc_time(row.get("close")) <= at:
            warnings.add("past_close")
        elif any(0 < prices[key] < 1 for key in ("yes_ask", "no_ask")):
            quoted = True
    if not quoted:
        raise SnapshotError("unquoted")
    parents.update(links)
    return Day(at, list(unique.values()), warnings)

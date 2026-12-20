"""JSON boundary for externally supplied evidence. Never accept duplicate fields."""
import json
import math
from decimal import Decimal, DecimalException


def successful_reply(response: dict, *, expected_status: int) -> bool:
    """Check optional adapter metadata against this operation's HTTP contract."""
    status = response.get("status_code", expected_status)
    return (
        "error" not in response
        and type(status) is int
        and status == expected_status
        and response.get("empty_body", False) is False
        and response.get("success", True) is True
    )


def unique_fields(pairs):
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError("Duplicate field")
        values[key] = value
    return values


def reject_constant(_):
    raise ValueError("Non-finite number")


def _finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("Non-finite number")
    return value


def _exact_float(raw: str) -> float:
    """Require a ledger amount to survive the JSON reader's numeric conversion."""
    value = _finite_float(raw)
    try:
        if Decimal(raw) == Decimal(str(value)):
            return value
    except DecimalException:
        pass
    raise ValueError("Number would change during parsing")


def loads(payload: bytes | bytearray | str, *, exact_numbers: bool = False):
    return json.loads(
        payload, object_pairs_hook=unique_fields, parse_constant=reject_constant,
        parse_float=_exact_float if exact_numbers else _finite_float,
    )


def _check_depth(container: dict | list, remaining: int) -> None:
    if remaining < 1:
        raise ValueError("Exchange response exceeds nesting limit")
    for item in container.values() if isinstance(container, dict) else container:
        if isinstance(item, (dict, list)):
            _check_depth(item, remaining - 1)


def exchange_object(payload: bytes | bytearray | str) -> dict:
    """Keep accepted response structure independent of interpreter recursion settings."""
    data = loads(payload)
    if not isinstance(data, dict):
        raise ValueError("Expected an exchange response object")
    _check_depth(data, 64)
    return data

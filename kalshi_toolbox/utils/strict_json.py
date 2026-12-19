"""JSON boundary for externally supplied evidence. Never accept duplicate fields."""
import json
import math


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


def loads(payload: bytes | bytearray | str):
    return json.loads(
        payload, object_pairs_hook=unique_fields, parse_constant=reject_constant,
        parse_float=_finite_float,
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

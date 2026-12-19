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

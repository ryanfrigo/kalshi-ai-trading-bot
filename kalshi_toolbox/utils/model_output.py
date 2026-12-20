"""Strict boundary for model responses that could influence an entry."""

import json
import math
import re
from decimal import Decimal, DecimalException

from kalshi_toolbox.utils.strict_json import reject_constant, unique_fields


def one_object(text: object) -> dict | None:
    """Accept one complete JSON object with optional prose or code fences.

    Do not repair missing braces, select between multiple proposals or
    silently take the last duplicate key. Ignore a prose example like {foo}.
    """
    if not isinstance(text, str) or len(text) > 100_000:
        return None
    start = text.find("{")
    if start < 0 or "[" in text[:start]:
        return None
    decoder = json.JSONDecoder(
        object_pairs_hook=unique_fields, parse_constant=reject_constant, parse_float=Decimal
    )
    try:
        data, end = decoder.raw_decode(text, start)
    except (ValueError, RecursionError, DecimalException):
        return None
    if not isinstance(data, dict):
        return None
    # Extra object-shaped JSON (even a truncated second decision) is ambiguous.
    for suffix in text[end:].split("{")[1:]:
        if suffix.lstrip().startswith(('"', "}", "'")):
            return None
    return data


def reference_cents(market: dict, side: str) -> float | None:
    """Midpoint in cents from dollar or legacy cent quotes, or an internal dollar price.

    A missing quote stays missing. Never mix representations within a pair.
    """
    for suffix, scale in (("_dollars", 100), ("", 1)):
        bid, ask = (f"{side}_{field}{suffix}" for field in ("bid", "ask"))
        if bid in market or ask in market:
            try:
                low, high = (Decimal(str(market[k])) * scale for k in (bid, ask))
                if low.is_finite() and high.is_finite() and 0 < low <= high < 100:
                    return float((low + high) / 2)
            except (KeyError, DecimalException, OverflowError, ValueError):
                pass
            return None
    price = market.get(side + "_price")
    if type(price) in (int, float) and 0 < price < 1:
        return float(Decimal(str(price)) * 100)
    return None


def finite_number(raw: object) -> float:
    """Support numeric strings, rejecting booleans, infinities and missing values."""
    if type(raw) not in (str, int, float, Decimal):
        raise ValueError("Expected a number")
    if isinstance(raw, str) and not re.fullmatch(
        r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", raw
    ):
        raise ValueError("Expected decimal digits")
    value = float(raw)
    # A fractional cent must not round to an integer on the way through float().
    if not math.isfinite(value) or Decimal(str(value)) != Decimal(str(raw)):
        raise ValueError("Expected a finite number")
    return value

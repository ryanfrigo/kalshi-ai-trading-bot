"""Contradictory execution metadata cannot become a confirmed creation."""

from decimal import Decimal

import httpx
import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiOrderOutcomeUnknown
from kalshi_toolbox.utils.direct_receipts import verify_acknowledgement
from kalshi_toolbox.utils.entry_receipts import entry_receipt
from tests.test_creation_reply_status import FILLED, SENT, send
from tests.test_order_post_retry import (
    ARCHIVE_PATH,
    ORDERS_PATH,
    POST_PATH,
    _patches as _patches,
)


def reject(payload):
    with pytest.raises(ValueError):
        verify_acknowledgement(payload, SENT)
    result = entry_receipt(payload, submitted=SENT)
    assert result.state == "review" and result.order_id is None


@pytest.mark.parametrize("field", ["status", "average_fee_paid", "average_fill_price"])
def test_null_in_outer_object_is_not_an_absent_field(field):
    inner = dict(FILLED)
    inner.pop(field, None)
    verify_acknowledgement({"order": inner}, SENT)
    reject({"order": inner, field: None})


@pytest.mark.parametrize(
    "change",
    [
        {"ts_ms": 2**63},
        {"ts_ms": 0},
        {"ts_ms": True},
        {"ts_ms": 1.0},
        {"ts_ms": "200"},
        {"ts_ms": None},
        {"price": "0.46000"},
        {"yes_price_dollars": "0.46000"},
        {"no_price_dollars": "0.540000"},
        {"yes_price_dollars": "0.46000", "yes_price": 46},
        {"no_price_dollars": "0.54000", "no_price": 54},
    ],
)
def test_invalid_metadata_cannot_be_hidden_by_a_valid_fill_or_cent_alias(change):
    reject(FILLED | change)
    reject({"order": FILLED | change})
    reject({"order": FILLED, **change})


@pytest.mark.parametrize("stamp", [1, 1_925_000_000_123, 2**63 - 1])
def test_matching_echoes_preserve_execution_and_fee_precision(stamp):
    data = dict(
        FILLED,
        ts_ms=stamp,
        status="executed",
        price="0.4600",
        yes_price=46,
        no_price=54,
        yes_price_dollars="0.4600",
        no_price_dollars="0.5400",
        average_fill_price="0.456123",
        average_fee_paid="0.001234",
    )
    row = verify_acknowledgement({"order": data, **data}, SENT)
    assert row.yes_average == Decimal("0.456123")
    assert row.average_fee == Decimal("0.001234")
    reject({"order": data, "ts_ms": stamp + 1})
    reject({"order": data, "ts_ms": True})


def test_supplied_limit_needs_the_same_precision_check_as_an_echo():
    with pytest.raises(ValueError):
        verify_acknowledgement(FILLED, dict(SENT, price="0.46000"))


@pytest.mark.parametrize(
    "payload",
    [
        {"order": FILLED, "status": None},
        FILLED | {"ts_ms": 2**63},
        FILLED | {"no_price": 54, "no_price_dollars": "0.540000"},
    ],
)
async def test_uncertain_metadata_forces_read_back_without_another_submission(payload):
    trace = []
    with pytest.raises(KalshiOrderOutcomeUnknown):
        await send(httpx.Response(201, json=payload), [], trace)
    assert trace == [("POST", POST_PATH), ("GET", ORDERS_PATH), ("GET", ARCHIVE_PATH)]

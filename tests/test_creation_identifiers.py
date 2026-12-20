"""Every accepted exchange order ID must be usable by the follow-up reader."""

import httpx
import pytest

from kalshi_toolbox.agent.pending import resolve_pending
from kalshi_toolbox.clients.kalshi_client import KalshiOrderOutcomeUnknown
from kalshi_toolbox.utils.entry_receipts import entry_receipt
from kalshi_toolbox.utils.order_evidence import (
    checked_order_response,
    find_order_by_request,
    order_path_id,
    verify_identity,
)
from tests.test_creation_reply_status import FILLED, SENT, send
from tests.test_direct_receipts import both_refuse, reply
from tests.test_order_post_retry import (
    ARCHIVE_PATH,
    ORDERS_PATH,
    POST_PATH,
    _patches as _patches,
    receipt,
)
from tests.test_pending_resolver import FakeClient, _order, _rec

UNUSABLE = ("coid:pending", "order/other", "order?copy", "order#copy", "x" * 129)
READ_BACK = [("POST", POST_PATH), ("GET", ORDERS_PATH), ("GET", ARCHIVE_PATH)]


@pytest.mark.parametrize("value", UNUSABLE)
def test_direct_and_nested_creation_cannot_prove_an_unreadable_order(value):
    with pytest.raises(ValueError):
        order_path_id(value)
    for wrap in (lambda item: item, lambda item: {"order": item}):
        both_refuse(wrap(reply(order_id=value)))
        result = entry_receipt(wrap(dict(FILLED, order_id=value)), submitted=SENT)
        assert (
            result.state == "review"
            and result.fill_count is None
            and result.order_id is None
        )


@pytest.mark.parametrize("value", UNUSABLE)
def test_same_identifier_rule_on_the_listing_and_the_detail(value):
    row = receipt(value)
    with pytest.raises(ValueError):
        verify_identity(row, row["ticker"], "yes", "buy")
    with pytest.raises(ValueError):
        checked_order_response({"order": row}, value)


@pytest.mark.parametrize("source", ["live", "archived"])
@pytest.mark.parametrize("value", UNUSABLE)
async def test_pending_request_stays_unresolved_until_its_order_can_be_checked(
    source, value
):
    original = _rec()
    row = dict(_order("7.00", "canceled"), order_id=value)
    history = FakeClient(**{source: [row]})
    result = await resolve_pending([dict(original)], history)
    assert result == ([original], [])
    with pytest.raises(ValueError):
        await find_order_by_request(
            original["client_order_id"], original["ticker"], history
        )


@pytest.mark.parametrize("value", UNUSABLE)
async def test_invalid_direct_receipt_uses_only_read_only_recovery(value):
    trace = []
    body = dict(FILLED, order_id=value)
    with pytest.raises(KalshiOrderOutcomeUnknown) as error:
        await send(httpx.Response(201, json=body), [], trace)
    assert trace == READ_BACK
    assert value not in str(error.value)


@pytest.mark.parametrize("value", UNUSABLE)
async def test_unreadable_order_in_history_cannot_resolve_a_timeout(value):
    trace = []
    row = receipt(value, time_in_force=SENT["time_in_force"])
    with pytest.raises(KalshiOrderOutcomeUnknown):
        await send(httpx.ReadTimeout("uncertain"), [row], trace)
    assert trace == READ_BACK


async def test_readable_boundary_id_survives_lookup_exactly_but_is_not_an_entry_fill():
    value = "A90-._:b" + "9" * 120
    assert len(value) == 128 and order_path_id(value) == value
    trace = []
    direct = dict(FILLED, order_id=value)
    assert await send(httpx.Response(201, json=direct), [], trace) == direct
    assert trace == [READ_BACK[0]]
    assert entry_receipt(direct, submitted=SENT).state == "filled"

    trace = []
    row = receipt(value, time_in_force=SENT["time_in_force"])
    assert verify_identity(row, row["ticker"], "yes", "buy") == value
    assert checked_order_response({"order": row}, value) == {"order": row}
    response = await send(
        httpx.Response(201, json=dict(FILLED, order_id="bad/id")), [row], trace
    )
    assert trace == READ_BACK and response["order_id"] == value
    assert response["recovered_by_client_order_id"] is True
    assert entry_receipt(response, submitted=SENT).state == "review"

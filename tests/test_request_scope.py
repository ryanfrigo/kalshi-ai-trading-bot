"""Account scope applies to both halves of a receipt. No exchange or real keys."""

import httpx
import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiOrderBlocked
from kalshi_toolbox.utils.direct_receipts import verify_acknowledgement
from kalshi_toolbox.utils.entry_receipts import entry_receipt
from kalshi_toolbox.utils.exit_receipts import direct_exit
from kalshi_toolbox.utils.order_evidence import verify_submission
from tests.test_creation_reply_status import FILLED, SENT
from tests.test_order_post_retry import (
    POST_PATH,
    _client,
    _patches as _patches,
    _router,
    receipt,
)

OTHER = [
    {"subaccount": 1},
    {"subaccount_number": 2, "subaccount": 0},
    {"exchange_index": 1},
    {"subaccount": False},
    {"subaccount_number": "0"},
    {"exchange_index": None},
]
PRIMARY = {"subaccount": 0, "subaccount_number": 0, "exchange_index": 0}
ACK = dict(FILLED, client_order_id=SENT["client_order_id"])
READ = receipt(time_in_force=SENT["time_in_force"])


@pytest.mark.parametrize("fields", OTHER)
def test_direct_receipt_cannot_cross_accounts(fields):
    request = SENT | fields
    with pytest.raises(ValueError):
        verify_acknowledgement(ACK, request)
    decision = entry_receipt({"order": ACK | PRIMARY}, submitted=request)
    assert decision.state == "review" and decision.order_id is None
    with pytest.raises(ValueError):
        direct_exit(ACK | PRIMARY, request)


@pytest.mark.parametrize("fields", OTHER)
def test_recovered_identity_must_be_in_the_same_scope(fields):
    with pytest.raises(ValueError):
        verify_submission(READ | PRIMARY, SENT | fields)


@pytest.mark.parametrize("bad", [None, []])
def test_missing_request_cannot_certify_either_reply(bad):
    with pytest.raises(ValueError):
        verify_acknowledgement(ACK, bad)
    with pytest.raises(ValueError):
        verify_submission(READ, bad)


@pytest.mark.parametrize("fields", [{}, PRIMARY])
def test_primary_and_legacy_evidence_still_agree(fields):
    request = SENT | fields
    verify_submission(READ | PRIMARY, request)
    assert entry_receipt(ACK, submitted=request).state == "filled"
    assert direct_exit(ACK | PRIMARY, request).state == "terminal"


@pytest.mark.parametrize("fields", OTHER)
@pytest.mark.parametrize("in_query", [False, True])
async def test_wrong_partition_stops_before_signing_transport_or_recovery(fields, in_query):
    route, seen = _router([httpx.Response(201, json=ACK)], [])
    client = _client(route)
    signed = []
    client._sign_request = lambda *args: signed.append(1) or "fake"
    try:
        with pytest.raises(KalshiOrderBlocked):
            await client._make_authenticated_request(
                "POST", POST_PATH,
                json_data=dict(SENT) if in_query else SENT | fields,
                params=fields if in_query else None,
            )
    finally:
        await client.close()
    assert not signed and not seen

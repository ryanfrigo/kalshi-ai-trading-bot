"""Readers release an interrupted stream before returning control to the caller."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiAPIError
from kalshi_toolbox.data import corpus
from kalshi_toolbox.data.snapshot import SnapshotError
from kalshi_toolbox.jobs import exit_review
from kalshi_toolbox.paper.public import PublicMarkets
from kalshi_toolbox.utils import order_evidence
from tests.test_public_capture import capture, response


def interrupted(monkeypatch, owner, name, first):
    closed = []
    # Keep a strong reference. Cleanup must not depend on a later garbage collection.
    streams = []

    async def generate():
        try:
            yield first
            pytest.fail("a rejected record requested another block")
        finally:
            closed.append(True)

    def mock(*args, **kwargs):
        stream = generate()
        streams.append(stream)
        return stream

    monkeypatch.setattr(owner, name, mock)
    return closed


@pytest.mark.parametrize("reader", ["capture", "request", "archive", "fill"])
async def test_bad_first_page_closes_immediately(monkeypatch, reader):
    if reader == "capture":
        closed = interrupted(monkeypatch, corpus, "iter_pages", [{}])
        with pytest.raises(SnapshotError):
            await capture()
    elif reader == "request":
        closed = interrupted(monkeypatch, order_evidence, "iter_pages", [None])
        client = SimpleNamespace(get_orders=AsyncMock(), get_historical_orders=AsyncMock())
        with pytest.raises(ValueError):
            await order_evidence.find_order_by_request("demo", "demo", client)
    elif reader == "archive":
        closed = interrupted(
            monkeypatch,
            exit_review,
            "iter_pages",
            [{"order_id": "demo"}, {"order_id": "demo", "conflict": True}],
        )
        client = SimpleNamespace(
            get_order=AsyncMock(side_effect=KalshiAPIError("gone", status_code=404)),
            get_historical_orders=AsyncMock(),
        )
        with pytest.raises(LookupError):
            await exit_review.read_exit_order("demo", "test", client)
    else:
        closed = interrupted(
            monkeypatch, exit_review, "iter_pages", [{"fill_id": "demo", "ticker": "other"}]
        )
        with pytest.raises(ValueError):
            await exit_review.PrimaryHistory(object()).fills({"market_id": "test"}, "demo")
    assert closed == [True]


@pytest.mark.parametrize("source", ["paper", "corpus"])
async def test_oversized_response_closes_the_byte_stream_and_the_http_response(monkeypatch, source):
    monkeypatch.setattr(corpus, "_MAX_PAGE_BYTES", 100)
    reply = response(b"")
    closed = interrupted(monkeypatch, reply, "aiter_bytes", b"0" * 1_048_577)
    if source == "corpus":
        with pytest.raises(SnapshotError):
            await capture(reply)
    else:
        markets = PublicMarkets(transport=httpx.MockTransport(lambda request: reply))
        try:
            with pytest.raises(ValueError, match="Oversize"):
                await markets.get_market("DEMO")
        finally:
            await markets.close()
    assert closed == [True]
    assert reply.is_closed

"""Paper quotes and payouts require one complete and fresh market reply."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from kalshi_toolbox.paper import public, runner, tracker
from kalshi_toolbox.paper.public import PublicMarkets
from kalshi_toolbox.paper.signals import ScanError
from kalshi_toolbox.utils.settlement import final_settlement
from tests.test_paper_public import clock, example


@pytest.mark.parametrize(
    "status,extra",
    [
        (201, []),
        (202, []),
        (204, []),
        (206, []),
        (200, [("Content-Range", "bytes 0-99/150")]),
        (200, [("Date", clock(-120))]),
        (200, [("Age", "01"), ("Age", "02")]),
        (200, [("Age", "-0")]),
        (200, [("Age", "+3")]),
        (200, [("Age", "1_2")]),
    ],
)
async def test_valid_json_cannot_repair_an_incomplete_or_ambiguous_reply(status, extra):
    reply = httpx.Response(status, json={"market": example()}, headers=[("Date", clock()), *extra])
    client = PublicMarkets(transport=httpx.MockTransport(lambda req: reply))
    try:
        with pytest.raises(ValueError):
            await client.get_market("DEMO-ABC")
        assert reply.is_closed
    finally:
        await client.close()


@pytest.mark.parametrize("age", [None, "00", "1", "60"])
async def test_complete_reply_within_the_local_cache_limit(age):
    headers = {"Date": clock()}
    if age is not None:
        headers["Age"] = age
    body = {"market": example()}
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json=body, headers=headers))
    client = PublicMarkets(transport=transport)
    try:
        assert await client.get_market("DEMO-ABC") == body
    finally:
        await client.close()


@pytest.mark.parametrize("elapsed", [-1, 61, float("nan")])
async def test_market_read_requires_a_trustworthy_elapsed_clock(monkeypatch, elapsed):
    stub = SimpleNamespace(time=public.time.time, monotonic=Mock(side_effect=[0, elapsed]))
    monkeypatch.setattr(public, "time", stub)
    reply = httpx.Response(200, json={"market": example()}, headers={"Date": clock()})
    client = PublicMarkets(transport=httpx.MockTransport(lambda req: reply))
    try:
        with pytest.raises(ValueError):
            await client.get_market("DEMO-ABC")
    finally:
        await client.close()


def settled():
    return {
        "ticker": "DEMO-ABC",
        "status": "finalized",
        "settlement_ts": datetime.now(timezone.utc).isoformat(),
        "result": "yes",
    }


BAD = [
    {"error": None},
    {"status_code": 206},
    {"empty_body": True},
    {"success": False},
    {"ticker": "OTHER"},
    {"market_ticker": None},
]


@pytest.mark.parametrize("change", BAD)
def test_even_direct_payout_checks_reject_an_invalid_market(change):
    opened = datetime.now(timezone.utc) - timedelta(days=1)
    assert final_settlement(settled() | change, "DEMO-ABC", opened) is None


@pytest.mark.parametrize("change", BAD)
@pytest.mark.parametrize("nested", [True, False])
async def test_bad_completion_remains_pending_until_a_clean_read(
    tmp_path, monkeypatch, change, nested
):
    monkeypatch.setattr(tracker, "DB_PATH", str(tmp_path / "paper.db"))
    tracker.log_signal("DEMO-ABC", "Fictional", "YES", 0.5, 0.6, "example")
    reader = AsyncMock()
    monkeypatch.setattr(runner, "PublicMarkets", lambda: reader)
    market = settled()
    bad = {"market": market | change} if nested else {"market": market, **change}
    reader.get_market.side_effect = [bad, {"market": market}]
    saved = tracker.get_pending_signals()
    assert len(saved) == 1
    with pytest.raises(ScanError):
        await runner.check_settlements(strict=True)
    assert tracker.get_pending_signals() == saved
    assert await runner.check_settlements(strict=True) == 1
    assert not tracker.get_pending_signals()
    assert tracker.get_all_signals()[0]["outcome"] == "win"
    assert reader.close.await_count == 2

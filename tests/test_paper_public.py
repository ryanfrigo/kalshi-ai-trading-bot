"""The paper reader only needs one public HTTP route. No network or auth."""
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import httpx
import pytest

from kalshi_toolbox.paper.public import PublicMarkets, book


def stamp(offset=0):
    return (datetime.now(timezone.utc) + timedelta(seconds=offset)).isoformat()


def example(**changes):
    market = dict(
        ticker="DEMO-ABC", event_ticker="DEMO", status="active", market_type="binary",
        title="Is the fictional ferry early?", rules_primary="Use the harbor clock.",
        close_time=stamp(86400), latest_expiration_time=stamp(90000), volume_fp="2500.00",
        notional_value_dollars="1.0000", yes_bid_dollars="0.5600", yes_ask_dollars="0.5900",
        no_bid_dollars="0.4100", no_ask_dollars="0.4400",
        yes_ask_size_fp="4.00", yes_bid_size_fp="1.00",
    )
    return dict(market, **changes)


def clock(seconds=0):
    return format_datetime(datetime.now(timezone.utc) + timedelta(seconds=seconds), usegmt=True)


@pytest.mark.asyncio
async def test_reader_public_get_only_no_account_headers_cookies_or_implicit_credentials(monkeypatch):
    calls = []
    monkeypatch.setenv("KALSHI_API_KEY", "sentinel")

    def handle(req):
        assert req.method == "GET" and not req.content
        assert str(req.url) == "https://external-api.kalshi.com/trade-api/v2/markets/DEMO-ABC"
        assert not any(k.startswith(("kalshi-", "cookie", "authorization")) for k in req.headers)
        calls.append(req)
        return httpx.Response(200, json={"market": example()},
                              headers={"Date": clock(), "Set-Cookie": "bad=cookie"})

    client = PublicMarkets(transport=httpx.MockTransport(handle))
    try:
        for _ in range(2):
            data = await client.get_market("DEMO-ABC")
            assert data["market"]["ticker"] == "DEMO-ABC"
        assert len(calls) == 2
        assert not hasattr(client, "get_positions")
        assert not hasattr(client, "get_balance")
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("ticker", ["../orders", "/positions", "/", "%2e", "", None,
                                     "x?status=all", "x\n", ".", "..", "X"*400])
async def test_untrusted_identifiers_cannot_change_routes(ticker):
    client = PublicMarkets(transport=httpx.MockTransport(lambda req: pytest.fail("request sent")))
    try:
        with pytest.raises(ValueError):
            await client.get_market(ticker)
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["redirect", "stale", "future", "cache", "wrong",
                                  "empty", "broken_clock", "no_clock", "huge", "plain"])
async def test_inconclusive_response_has_no_usable_payload_or_redirect(bad):
    seen = []

    def response(req):
        seen.append(req)
        headers = {"Date": clock()}
        if bad == "redirect":
            return httpx.Response(302, headers={"Location": "https://example.invalid/orders"})
        if bad == "stale":
            headers["Date"] = clock(-3600)
        if bad == "future":
            headers["Date"] = clock(3600)
        if bad == "cache":
            headers["Age"] = "120"
        if bad == "broken_clock":
            headers["Date"] = "yesterday"
        if bad == "no_clock":
            headers = {}
        if bad == "huge":
            return httpx.Response(200, headers=headers, json={"market": example(title="*"*2_000_000)})
        row = example(ticker="WRONG" if bad == "wrong" else "DEMO-ABC")
        body = row if bad == "plain" else {"market": None if bad == "empty" else row}
        return httpx.Response(200, headers=headers, json=body)

    client = PublicMarkets(transport=httpx.MockTransport(response))
    try:
        with pytest.raises((ValueError, httpx.HTTPError)):
            await client.get_market("DEMO-ABC")
        assert len(seen) == 1
    finally:
        await client.close()


def test_v2_dollar_book_and_side_specific_capacity():
    checked = book(example(yes_bid_size_fp="0.99"), "DEMO-ABC")
    assert float(checked.ask("YES")) == .59
    assert float(checked.ask("NO")) == .44
    assert checked.has_unit("YES")
    assert not checked.has_unit("NO")
    checked = book(example(yes_ask_size_fp="0.10"), "DEMO-ABC")
    assert checked.has_unit("NO") and not checked.has_unit("YES")


def test_rejects_conflicting_legacy_prices_and_sizes():
    with pytest.raises(ValueError):
        book(example(yes_ask=1, no_ask=99), "DEMO-ABC")
    with pytest.raises(ValueError):
        book(example(no_bid_size_fp="2.50"), "DEMO-ABC")
    with pytest.raises(ValueError):
        book(example(yes_ask_dollars="0.59000"), "DEMO-ABC")
    assert book(example(yes_ask=59, no_ask=44), "DEMO-ABC").has_unit("YES")


@pytest.mark.parametrize("change", [
    {"event_ticker": ""}, {"ticker": "OTHER"}, {"yes_ask_dollars": None},
    {"no_ask_dollars": 44}, {"yes_bid_dollars": "NaN"}, {"yes_bid_size_fp": True},
    {"no_bid_dollars": "0.61"}, {"no_ask_dollars": "0.4500"},
    {"no_ask_dollars": "0.4100", "yes_bid_dollars": "0.5900"},
    {"notional_value_dollars": "10.00"}, {"status": "halted"},
    {"yes_bid_size_fp": "-1"}, {"yes_ask_size_fp": "0.0001"},
    {"yes_ask_dollars": True}, {"market_type": "scalar"}, {"result": "no"},
    {"settlement_ts": timedelta(seconds=-1000)}, {"quote_time": timedelta(seconds=-900)},
    {"close_time": timedelta(seconds=-10)}, {"close_time": "2020-01-01T00:00:00"},
    {"open_time": timedelta(seconds=60)}, {"rules_primary": ""}, {"title": None},
    {"mve_collection_ticker": "X"}, {"mve_selected_legs": [{}]},
])
def test_invalid_or_unverifiable_book_does_not_become_a_signal(change):
    # Build relative timestamps when the test runs. Collection can precede it by minutes.
    change = {k: stamp(v.total_seconds()) if isinstance(v, timedelta) else v
              for k, v in change.items()}
    with pytest.raises(ValueError):
        book(example(**change), "DEMO-ABC")

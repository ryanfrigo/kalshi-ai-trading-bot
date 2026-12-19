"""A private price history capture uses only unauthenticated public event pages."""
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import httpx
import pytest

from kalshi_toolbox.data import corpus
from kalshi_toolbox.data.snapshot import SnapshotError
from kalshi_toolbox.utils.pagination import PaginationError
from tests.test_capture_corpus import _market

START = datetime(2026, 7, 4, 12, tzinfo=timezone.utc)
FINISH = START + timedelta(seconds=4)


def page(ticker="FIRST", cursor="", **updates):
    return {"events": [{"event_ticker": "DEMO", "markets": [_market(ticker, **updates)]}],
            "cursor": cursor}


def response(body, *, when=START, status=200, age="0"):
    return httpx.Response(status, headers={"Date": format_datetime(when, usegmt=True),
                                         "Age": age, "Set-Cookie": "tracking=example"},
                          **({"content": body} if isinstance(body, bytes) else {"json": body}))


async def capture(*replies, finish=FINISH, max_pages=3):
    remaining = iter(replies)

    def route(req):
        assert req.method == "GET"
        assert req.url.host == "external-api.kalshi.com" and req.url.scheme == "https"
        assert req.url.path == "/trade-api/v2/events"
        assert req.url.params["status"] == "open" and req.url.params["with_nested_markets"] == "true"
        assert all("kalshi-" not in k and k not in {"authorization", "cookie"} for k in req.headers)
        return next(remaining)

    return await corpus.fetch_snapshot(
        START, clock=lambda: finish, transport=httpx.MockTransport(route), max_pages=max_pages,
    )


async def test_paged_history_marks_completion_and_keeps_no_auth_or_market_titles(monkeypatch):
    monkeypatch.setenv("KALSHI_API_KEY_ID", "never-use-this")
    monkeypatch.setenv("HTTPS_PROXY", "http://unused.invalid")
    rows = await capture(response(page(cursor="next", title="do not copy")), response(page("SECOND")))
    assert [r["ticker"] for r in rows] == ["FIRST", "SECOND"]
    assert all(r["ts"] == FINISH.isoformat() and r["capture_started_at"] == START.isoformat() for r in rows)
    assert all(r["event_ticker"] == "DEMO" for r in rows)
    assert "do not copy" not in str(rows) and "tracking" not in str(rows)


@pytest.mark.parametrize("bad,code", [
    ({"events": []}, "cursor"),
    ({"events": [], "cursor": None}, "cursor"),
    ({"events": [], "cursor": ""}, "empty"),
    (page(status="inactive"), "empty"),
    (page(close_time=START.isoformat()), "empty"),
    (page(event_ticker="WRONG"), "identity"),
    (page(yes_bid_size_fp="1.234"), "size_schema"),
    (page(volume_fp=False), "volume_schema"),
    (page(yes_ask_dollars="0.09"), "conflicting_quotes"),
    (page(yes_bid_dollars="0", no_bid_dollars="0", yes_ask_dollars="1", no_ask_dollars="1"), "unquoted"),
    (page(close_time="2026-07-04T12:00:01"), "timestamp"),
    (b'{"events": [], "events": [], "cursor": ""}', "payload"),
])
async def test_capture_distinguishes_renamed_data_from_a_quiet_book(bad, code):
    with pytest.raises(SnapshotError, match=code):
        await capture(response(bad))


@pytest.mark.parametrize("bad", [
    response(page(), when=START - timedelta(minutes=2)), response(page(), age="200"),
    response(page(), age="bad"), httpx.Response(200, json=page()),
])
async def test_missing_or_stale_transport_time_stops_new_capture(bad):
    with pytest.raises(SnapshotError, match="stale"):
        await capture(bad)


@pytest.mark.parametrize("finish", [START - timedelta(seconds=1), START + timedelta(hours=12)])
async def test_clock_regression_or_midnight_rollover_cannot_backdate_pages(finish):
    with pytest.raises(SnapshotError, match="timestamp"):
        await capture(response(page(), when=finish), finish=finish)


@pytest.mark.parametrize("bad", [302, 404, 429, 500])
async def test_redirects_and_http_failures_are_not_retried(bad):
    with pytest.raises(httpx.HTTPStatusError):
        await capture(response(page(), status=bad))


async def test_page_overlap_and_unfinished_sequence_produce_no_snapshot():
    with pytest.raises(SnapshotError, match="duplicate_market"):
        await capture(response(page(cursor="next")), response(page()))
    with pytest.raises(PaginationError):
        await capture(response(page(cursor="next")), max_pages=1)


async def test_force_cannot_replace_good_history_when_feed_fails(tmp_path, monkeypatch, capsys):
    from sys import argv

    async def broken(_):
        raise SnapshotError("price_schema")

    name = datetime.now(timezone.utc).strftime("markets_%Y%m%d.jsonl.gz")
    good = tmp_path / name
    good.write_bytes(b"earlier version")
    monkeypatch.setattr(corpus, "fetch_snapshot", broken)
    monkeypatch.setattr("sys.argv", [argv[0], "--out-dir", str(tmp_path), "--force"])
    assert await corpus.main() == 1
    assert good.read_bytes() == b"earlier version"
    notice = capsys.readouterr().out
    assert "price_schema" in notice and str(tmp_path) not in notice

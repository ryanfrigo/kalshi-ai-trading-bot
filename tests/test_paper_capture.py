"""Anonymous HTTP fixtures. The test suite never opens a connection."""

from datetime import datetime, timezone
import json

import pytest

from kalshi_toolbox.paper import capture, records
from kalshi_toolbox.paper.study import evaluate
from kalshi_toolbox.workbench import Rule

NOW = datetime(2031, 3, 1, 1, tzinfo=timezone.utc)
MARKET = {
    "ticker": "SIM-X",
    "event_ticker": "SIM",
    "market_type": "binary",
    "status": "active",
    "open_time": "2031-03-01T00:00:00Z",
    "close_time": "2031-03-01T02:00:00Z",
    "notional_value_dollars": "1.0000",
    "title": "omit-this",
    "unused": 0.5,
    "result": "",
}
BOOK = {
    "orderbook_fp": {"yes_dollars": [["0.3700", "3.05"]], "no_dollars": [["0.6000", "5.00"]]},
    "unused": "omit-this",
}
SETTLED = {
    **MARKET,
    "status": "finalized",
    "result": "yes",
    "settlement_value_dollars": "1.0000",
    "settlement_ts": "2031-03-01T03:00:00Z",
}


@pytest.fixture
def feed(monkeypatch):
    queue = [dict(market=MARKET), BOOK]
    calls = []
    closed = []

    class Connection:
        def __init__(self, host, timeout):
            assert host == "external-api.kalshi.com"
            assert 0 < timeout <= 15

        def request(self, method, path, headers):
            assert method == "GET" and set(headers) <= {"User-Agent", "Accept"}
            assert "secret" not in str(headers)
            calls.append(path)

        def getresponse(self):
            obj = queue.pop(0)
            if isinstance(obj, Exception):
                raise obj
            self.status = obj if type(obj) is int else 200
            self.raw = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
            return self

        def read(self, n):
            assert n <= records.MAX_LINE + 1
            return self.raw[:n]

        def close(self):
            closed.append(1)

    monkeypatch.setenv("KALSHI_API_KEY_ID", "secret")
    monkeypatch.setattr(capture, "HTTPSConnection", Connection)
    monkeypatch.setattr(capture, "_now", lambda: NOW)
    return queue, calls, closed


def test_python_snapshot_reads_the_same_anonymous_book(feed):
    queue, calls, closed = feed
    snap = capture.read_snapshot("SIM-X")
    assert len(calls) == len(closed) == 2 and not queue
    assert snap.at == NOW and snap.book.quote.yes_depth == 5
    for error in (OSError("omit-this"), {"market": {"ticker": "omit-this"}}, 429):
        queue.append(error)
        with pytest.raises(ValueError) as rejected:
            capture.read_snapshot("SIM-X")
        assert "omit-this" not in str(rejected.value)


def test_capture_and_replay_without_an_account(feed, monkeypatch, capsys):
    queue, calls, closed = feed
    capture.main(["SIM-X"])
    raw = capsys.readouterr().out
    assert len(raw.splitlines()) == 1 and "omit-this" not in raw
    assert calls == ["/trade-api/v2/markets/SIM-X", "/trade-api/v2/markets/SIM-X/orderbook?depth=1"]
    assert len(closed) == 2
    snap = records.snapshot(json.loads(raw))
    assert snap.at == NOW and snap.ticker == "SIM-X"
    assert snap.book.quote.yes_ask == 40
    monkeypatch.setattr(capture, "_now", lambda: NOW.replace(hour=4))
    queue.append(dict(market=SETTLED))
    capture.main(["SIM-X", "--settlement"])
    outcome = records.outcome(json.loads(capsys.readouterr().out))
    assert len(calls) == len(closed) == 3 and calls[-1] == calls[0]
    report = evaluate([snap], [], [outcome], rule=Rule("yes", size=5))
    assert report.summary["net_cents"] == 291


def refused(capsys, *args):
    with pytest.raises(SystemExit) as err:
        capture.main(list(args))
    assert err.value.code == 2
    result = capsys.readouterr()
    assert not result.out and result.err and "Traceback" not in result.err
    assert "omit-this" not in result.err and "SIM-X" not in result.err
    return result.err


@pytest.mark.parametrize(
    "name", ["", ".", "..", "SIM-X/../account", "X?size=20", "é", "x", "A" * 129]
)
def test_ticker_has_no_url_controls(feed, capsys, name):
    refused(capsys, name)
    assert not feed[1]


@pytest.mark.parametrize(
    "error",
    [
        301,
        401,
        500,
        TimeoutError("omit-this"),
        b"[]",
        b"null",
        b"{" + b" " * records.MAX_LINE,
        b'{"market":{},"market":"omit-this"}',
        b'{"market":NaN}',
        b"<html>omit-this",
        b"\xff",
    ],
)
def test_bad_public_response_is_atomic_and_redacted(feed, capsys, error):
    feed[0][0] = error
    refused(capsys, "SIM-X")
    assert len(feed[1]) == len(feed[2]) == 1


def test_rate_limit_does_not_make_a_partial_row_or_retry(feed, capsys):
    feed[0][1] = 429
    assert "429" in refused(capsys, "SIM-X")
    assert len(feed[1]) == len(feed[2]) == 2


@pytest.mark.parametrize(
    "overrides",
    [
        {"ticker": "SIM-Y"},
        {"event_ticker": ""},
        {"market_type": "scalar"},
        {"notional_value_dollars": "0.5000"},
        {"status": "inactive"},
        {"is_provisional": True},
        {"open_time": "2031-03-01T01:30:00Z"},
        {"close_time": NOW.isoformat()},
        {"result": "no"},
        {"settlement_ts": NOW.isoformat()},
    ],
)
def test_only_open_unresolved_binary_markets(feed, capsys, overrides):
    feed[0][0] = {"market": {**MARKET, **overrides}}
    refused(capsys, "SIM-X")
    assert len(feed[1]) == 1


def test_close_during_network_call_cannot_become_a_paper_fill(feed, capsys, monkeypatch):
    clock = iter([NOW, NOW.replace(hour=2)])
    monkeypatch.setattr(capture, "_now", lambda: next(clock))
    refused(capsys, "SIM-X")
    assert len(feed[1]) == 2


def test_keep_an_empty_ladder_for_the_skipped_decision(feed, capsys):
    feed[0][1] = {"orderbook_fp": {"yes_dollars": [], "no_dollars": []}}
    capture.main(["SIM-X"])
    assert records.snapshot(json.loads(capsys.readouterr().out)).book is None


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"orderbook": {}},
        {"orderbook_fp": {"yes_dollars": []}},
        {"orderbook_fp": {"yes_dollars": [["0.8", "2"]], "no_dollars": [["0.7", "2"]]}},
        {"orderbook_fp": {"yes_dollars": [], "no_dollars": [[0.6, 10]]}},
    ],
)
def test_bad_book_emits_no_snapshot(feed, capsys, bad):
    feed[0][1] = bad
    refused(capsys, "SIM-X")


@pytest.mark.parametrize(
    "overrides",
    [
        {"result": "scalar"},
        {"result": "no"},
        {"status": "determined"},
        {"settlement_ts": None},
        {"settlement_ts": "2032-01-01T00:00:00Z"},
        {"settlement_value_dollars": "0.5000"},
        {"settlement_value_dollars": None},
        {"settlement_ts": "2031-02-01T00:00:00Z"},
    ],
)
def test_settlements_require_consistent_final_payout(feed, capsys, overrides, monkeypatch):
    monkeypatch.setattr(capture, "_now", lambda: NOW.replace(hour=4))
    feed[0][0] = {"market": {**SETTLED, **overrides}}
    refused(capsys, "SIM-X", "--settlement")
    assert len(feed[1]) == 1


def test_final_no_settlement(feed, capsys, monkeypatch):
    monkeypatch.setattr(capture, "_now", lambda: NOW.replace(hour=4))
    feed[0][0] = {"market": {**SETTLED, "result": "no", "settlement_value_dollars": "0.0000"}}
    capture.main(["SIM-X", "--settlement"])
    assert not records.outcome(json.loads(capsys.readouterr().out)).yes


def test_reject_mismatched_book_if_a_ticker_is_present(feed, capsys):
    feed[0][1] = {**BOOK, "ticker": "SIM-Y"}
    refused(capsys, "SIM-X")


OTHER = {**MARKET, "ticker": "SIM-Y"}
MANY = {"markets": [OTHER, MARKET], "cursor": ""}
DEEP = {"yes_dollars": [["0.1000", "4"], ["0.4200", "2.50"]],
        "no_dollars": [["0.0200", "3"], ["0.5400", "1.00"]]}
BOOKS = {"orderbooks": [
    {"ticker": "SIM-X", "orderbook_fp": DEEP, "title": "omit-this"},
    {"ticker": "SIM-Y", "orderbook_fp": {"yes_dollars": [], "no_dollars": [["0.46", "2"]]}},
]}


def test_ordered_basket_uses_one_response_and_outputs_validated_tops(feed, capsys):
    queue, calls, closed = feed
    queue[:] = [MANY, BOOKS]
    capture.main(["SIM-X", "SIM-Y"])
    raw = capsys.readouterr().out
    assert "omit-this" not in raw
    assert calls == [
        "/trade-api/v2/markets?tickers=SIM-X,SIM-Y",
        "/trade-api/v2/markets/orderbooks?tickers=SIM-X&tickers=SIM-Y",
    ]
    assert len(closed) == 2
    first, other = [json.loads(s) for s in raw.splitlines()]
    assert first["ticker"] == "SIM-X" and other["ticker"] == "SIM-Y"
    assert first["orderbook_fp"] == {k: v[-1:] for k, v in DEEP.items()}
    a, b = records.snapshot(first), records.snapshot(other)
    assert a.event == b.event and a.at == b.at == NOW
    assert a.book.quote.yes_ask == 46
    summary = evaluate([a, b], rule=Rule("yes")).summary
    assert summary["events"] == 1 and summary["contracts"] == 1
    assert summary["book_issues"] == {"missing_yes_bids": 1}


@pytest.mark.parametrize("tickers", [
    ["SIM-X", "SIM-X"], ["SIM-X", "omit-this"], ["SIM-X", "A,B"],
    ["SIM-X", "../account"], ["SIM-X", "Y?depth=0"], [f"SIM-{i}" for i in range(21)],
])
def test_whole_list_is_validated_before_any_request(feed, capsys, tickers):
    refused(capsys, *tickers)
    assert not feed[1]


@pytest.mark.parametrize("patch", [
    {"cursor": "pending"}, {"cursor": None}, {"cursor": 0}, {"cursor": False},
    {"error": "omit-this"}, {"success": False}, {"status_code": 400}, {"markets": None},
    {"markets": [MARKET]}, {"markets": [MARKET, MARKET]}, {"markets": [MARKET, OTHER, MARKET]},
    {"markets": [MARKET, dict(OTHER, ticker="SIM-Z")]}, {"markets": [MARKET, dict(OTHER, result="no")]},
    {"markets": [MARKET, dict(OTHER, market_type="scalar")]},
    {"markets": [MARKET, dict(OTHER, errors=["omit-this"])]},
])
def test_bad_metadata_stops_before_requesting_any_books(feed, capsys, patch):
    feed[0][:] = [{**MANY, **patch}, BOOKS]
    refused(capsys, "SIM-X", "SIM-Y")
    assert len(feed[1]) == 1


@pytest.mark.parametrize("bad", [
    {"markets": [MARKET, OTHER]},
    {"markets": [MARKET, None], "cursor": ""},
])
def test_reject_missing_pagination_or_non_object_market(feed, capsys, bad):
    feed[0][:] = [bad, BOOKS]
    refused(capsys, "SIM-X", "SIM-Y")
    assert len(feed[1]) == 1


LEFT, RIGHT = BOOKS["orderbooks"]


@pytest.mark.parametrize("response", [
    429, TimeoutError("omit-this"), {"orderbooks": []}, {"orderbooks": [LEFT]},
    {"orderbooks": None}, {"orderbooks": [LEFT, LEFT]}, {"orderbooks": [RIGHT, LEFT]},
    {"orderbooks": [LEFT, RIGHT, RIGHT]}, {"orderbooks": [LEFT, dict(RIGHT, ticker="SIM-Z")]},
    {"orderbooks": [LEFT, BOOK]}, {"orderbooks": [LEFT, dict(RIGHT, error="omit-this")]},
    {**BOOKS, "errors": ["omit-this"]}, {**BOOKS, "cursor": "next"},
    {"orderbooks": [LEFT, dict(RIGHT, orderbook_fp=dict(DEEP, success=False))]},
    {"orderbooks": [LEFT, dict(RIGHT, orderbook_fp=dict(
        DEEP, yes_dollars=[["0.45", "1"], ["0.42", "2"]]))]},
])
def test_malformed_last_book_is_not_hidden_by_truncation_or_partial_output(feed, capsys, response):
    feed[0][:] = [MANY, response]
    refused(capsys, "SIM-X", "SIM-Y")
    assert len(feed[1]) == len(feed[2]) == 2


def test_no_book_if_any_market_closes_before_receipt(feed, capsys, monkeypatch):
    feed[0][:] = [
        {"markets": [MARKET, dict(OTHER, close_time="2031-03-01T01:00:01Z")], "cursor": ""},
        BOOKS,
    ]
    clock = iter([NOW, NOW.replace(second=1)])
    monkeypatch.setattr(capture, "_now", lambda: next(clock))
    refused(capsys, "SIM-X", "SIM-Y")
    assert len(feed[1]) == 2


@pytest.mark.parametrize("pending", [True, False])
def test_settlement_group_requires_every_payout(feed, capsys, monkeypatch, pending):
    monkeypatch.setattr(capture, "_now", lambda: NOW.replace(hour=4))
    y = dict(SETTLED, ticker="SIM-Y", result="no", settlement_value_dollars="0.0000")
    if pending:
        y["status"] = "determined"
    feed[0][:] = [{"markets": [y, SETTLED], "cursor": ""}]
    args = ["SIM-X", "SIM-Y", "--settlement"]
    if pending:
        refused(capsys, *args)
    else:
        capture.main(args)
        rows = [records.outcome(json.loads(line)) for line in capsys.readouterr().out.splitlines()]
        assert [(item.ticker, item.yes) for item in rows] == [("SIM-X", True), ("SIM-Y", False)]
    assert len(feed[1]) == 1


@pytest.mark.parametrize("index,update", [
    (0, {"error": "omit-this"}), (0, {"market": dict(MARKET, success=False)}),
    (1, {"errors": ["omit-this"]}), (1, {"orderbook_fp": dict(DEEP, status_code=500)}),
])
def test_single_ticker_rejects_explicit_failures_too(feed, capsys, index, update):
    feed[0][index] = {**feed[0][index], **update}
    refused(capsys, "SIM-X")

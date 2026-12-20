"""Only fictional IDs and fake clients. Shared-account activity stays outside strategy P&L."""

import json
import sys
from copy import deepcopy
from datetime import datetime, timezone

import pytest

from kalshi_toolbox import cli
from kalshi_toolbox.agent import attribution as subject
from kalshi_toolbox.utils.pagination import PaginationError


PRIVATE = "PRIVATE-MARKET"
FILL = {
    "fill_id": "receipt-1",
    "order_id": "private-1",
    "ticker": PRIVATE,
    "count_fp": "0.25",
    "outcome_side": "yes",
    "exchange_index": 3,
}
DECISION = {
    "order_id": "private-1",
    "ticker": PRIVATE,
    "action": "buy",
    "side": "yes",
    "count": 0.5,
    "strategy": "claude",
    "method": "manual",
    "rationale": "secret-note",
}
MANUAL = {"order_id": "private-2"}
NOW = datetime(2026, 6, 5, 12, tzinfo=timezone.utc)
CUTOFF = "2026-06-03T12:00:00.500Z"


def test_window_counts_orders_once_and_protects_shared_market():
    fills = [
        FILL,
        dict(FILL, fill_id="receipt-2"),
        FILL,
        dict(FILL, **MANUAL, fill_id="receipt-3"),
        dict(FILL, fill_id="receipt-4", order_id="unlinked", ticker="OTHER"),
    ]
    args = fills, [DECISION], [MANUAL]
    original = deepcopy(args)
    result = subject.review_sources(*args, totals=True)
    assert args == original
    assert result["orders"] == {"journal_linked": 1, "manual_confirmed": 1, "unassigned": 1}
    assert result["issues"] == ["mixed", "unassigned"]
    assert result["review_required"]
    assert not any(
        v in str(result) for v in (PRIVATE, "receipt", "secret", "private-", "0.25", "claude")
    )
    assert "orders" not in subject.review_sources(*args)


@pytest.mark.parametrize(
    "extra",
    [
        {"outcome_side": "yes"},
        {"book_side": "bid"},
        {"action": "buy", "side": "yes"},
        {"action": "sell", "side": "no"},
        {"outcome_side": "yes", "book_side": "bid", "action": "sell", "side": "yes"},
    ],
)
def test_equivalent_directions_and_canonical_precedence(extra):
    fields = {k: v for k, v in FILL.items() if k not in ("outcome_side", "ticker")}
    row = dict(fields, market_ticker=PRIVATE, **extra)
    assert subject.review_sources([row], [DECISION], []) == {
        "observed": ["journal_linked"],
        "issues": [],
        "review_required": False,
    }


def test_no_inference_from_market_method_client_id_trade_id_or_missing_journal():
    other = dict(
        FILL,
        fill_id="private-1",
        order_id="other",
        trade_id="private-1",
        client_order_id="private-1",
    )
    bare = {k: v for k, v in DECISION.items() if k != "order_id"}
    evidence = subject.review_sources([other], [DECISION, bare], [MANUAL])
    assert evidence["issues"] == ["journal_gap", "manual_gap", "unassigned"]
    assert evidence["observed"] == ["unassigned"]
    assert subject.review_sources([], [], [])["issues"] == ["empty"]


@pytest.mark.parametrize(
    "change",
    [
        {"side": "no"},
        {"ticker": "other"},
        {"count": 0.24},
        {"original_count": 0.1},
        {"voided": True},
        {"status": "pending"},
        {"action": "sell"},
        {"count": "NaN"},
        {"exchange_index": 2},
        {"exchange_index": False},
        {"action": None},
    ],
)
def test_conflicting_evidence_never_qualifies_as_link(change):
    result = subject.review_sources([FILL], [dict(DECISION, **change)], [])
    assert result["observed"] == ["conflict"]
    assert result["review_required"]


def test_boolean_partition_marker_cannot_match_an_integer():
    for flag in (False, True):
        fill = dict(FILL, exchange_index=int(flag))
        result = subject.review_sources([fill], [dict(DECISION, exchange_index=flag)], [])
        assert result["observed"] == ["conflict"]


def test_owner_collision_duplicate_journal_and_too_many_fills():
    same = [{"order_id": DECISION["order_id"]}]
    assert subject.review_sources([FILL], [DECISION], same)["issues"] == ["conflict"]
    assert subject.review_sources([FILL], [DECISION] * 2, [])["issues"] == ["conflict"]
    extra = [dict(FILL, fill_id=str(i)) for i in range(3)]
    assert subject.review_sources(extra, [DECISION], [])["issues"] == ["conflict"]
    for change in ({"ticker": "other"}, {"outcome_side": "no"}, {"exchange_index": 4}):
        rows = [FILL, dict(FILL, fill_id="b", **change)]
        assert subject.review_sources(rows, [], same)["observed"] == ["conflict"]


@pytest.mark.parametrize(
    "change",
    [
        {"subaccount_number": 1},
        {"subaccount": False},
        {"exchange_index": -1},
        {"book_side": "ask"},
        {"outcome_side": None},
        {"count_fp": "0.0001"},
        {"count_fp": "0.00"},
        {"order_id": ""},
        {"fill_id": " "},
        {"market_ticker": "OTHER"},
        {"ticker": " "},
    ],
)
def test_bad_fill_rejected(change):
    with pytest.raises(ValueError):
        subject.review_sources([dict(FILL, **change)], [DECISION], [])


def test_conflicting_duplicate_ids_and_malformed_owner_file_fail():
    with pytest.raises(ValueError):
        subject.review_sources([FILL, dict(FILL, count_fp="0.24")], [], [])
    with pytest.raises(ValueError):
        subject.review_sources([FILL], [], [DECISION])
    with pytest.raises(ValueError):
        subject.review_sources([FILL], [dict(DECISION, subaccount_number=1)], [])


class Fake:
    def __init__(self, *, boundary=CUTOFF, changed=False, page=None):
        self.calls = []
        self.boundary = boundary
        self.changed = changed
        self.page = page

    async def _make_authenticated_request(self, method, path, params=None):
        assert method == "GET"
        self.calls.append((path, params))
        if path == "/trade-api/v2/historical/cutoff":
            return {
                "trades_created_ts": "2026-06-04T00:00:00Z"
                if self.changed and len(self.calls) > 1
                else self.boundary
            }
        assert path in ("/trade-api/v2/portfolio/fills", "/trade-api/v2/historical/fills")
        assert (
            params["subaccount"] == 0 and params["limit"] == 200 and "exchange_index" not in params
        )
        if self.page is not None:
            return self.page
        if "cursor" in params:
            assert params["cursor"] == "opaque"
            return {"fills": [], "cursor": ""}
        return {"fills": [dict(FILL, created_time=CUTOFF)], "cursor": "opaque"}


async def test_split_window_follows_short_pages_and_deduplicates_cutover():
    client = Fake()
    rows = await subject.primary_fills(client, "2026-06-01", NOW)
    assert [x.split("/v2/")[1] for x, _ in client.calls] == [
        "historical/cutoff",
        "historical/fills",
        "historical/fills",
        "portfolio/fills",
        "portfolio/fills",
        "historical/cutoff",
    ]
    first, second = client.calls[1][1], client.calls[3][1]
    assert first["min_ts"] == int(datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp())
    assert first["max_ts"] - second["min_ts"] == 2
    assert second["max_ts"] == int(NOW.timestamp()) - 1
    assert len(rows) == 2
    assert subject.review_sources(rows, [DECISION], [], totals=True)["orders"] == {
        "journal_linked": 1
    }


@pytest.mark.parametrize(
    ("boundary", "expect"),
    [
        ("2026-05-01T00:00:00+00:00", "portfolio/fills"),
        ("2026-06-06T12:00:00Z", "historical/fills"),
    ],
)
async def test_one_endpoint_window(boundary, expect):
    client = Fake(boundary=boundary)
    assert await subject.primary_fills(client, "2026-06-01", NOW)
    assert [p for p, params in client.calls if params] == ["/trade-api/v2/" + expect] * 2


@pytest.mark.parametrize(
    "option",
    [
        {"changed": True},
        {"boundary": "2026-06-03"},
        {"page": {"fills": []}},
        {"page": {"fills": None, "cursor": ""}},
        {"page": {"fills": [], "cursor": "repeated"}},
        {"page": {"fills": [{"created_time": "2026-06-30T12:00:00Z"}], "cursor": ""}},
        {"page": {"fills": [{"created_time": CUTOFF, "subaccount_number": 1}], "cursor": ""}},
    ],
)
async def test_incomplete_reads_never_return_partial_evidence(option):
    with pytest.raises((ValueError, PaginationError)):
        await subject.primary_fills(Fake(**option), "2026-06-01", NOW)


@pytest.mark.parametrize("day", ["20260601", "2026-6-1", "2030-01-01", "nope"])
async def test_bad_dates_before_network(day):
    client = Fake()
    with pytest.raises(ValueError):
        await subject.primary_fills(client, day, NOW)
    assert client.calls == []


def run_cmd(*args):
    parsed = cli.build_parser().parse_args(["attribution", *map(str, args)])
    parsed.func(parsed)


def test_legacy_and_local_routes_do_not_predict_a_device_or_leak_text():
    hidden = subject.review_sources([FILL], [DECISION], [])
    assert "journal_routes" not in hidden
    for route in (None, "python", "cli", "mcp"):
        row = DECISION if route is None else dict(DECISION, submission_route=route)
        local = subject.review_sources([FILL], [row], [], totals=True)
        assert local["observed"] == ["journal_linked"]
        assert local["journal_routes"] == {route or "unrecorded": 1}
    for route in ("simulation", "secret-note"):
        result = subject.review_sources(
            [FILL], [dict(DECISION, submission_route=route)], [], totals=True
        )
        assert result["issues"] == ["conflict"] and result["journal_routes"] == {}
        assert route not in str(result)


@pytest.mark.parametrize("command", ["trade", "close"])
def test_cli_sets_its_own_submission_route_and_stays_dry(monkeypatch, command, capsys):
    from unittest.mock import AsyncMock
    from kalshi_toolbox.agent import toolbelt
    from kalshi_toolbox.clients import kalshi_client
    from kalshi_toolbox.utils import logging_setup

    monkeypatch.setattr(logging_setup, "setup_logging", lambda **_: None)
    client = AsyncMock()
    monkeypatch.setattr(kalshi_client, "KalshiClient", lambda: client)
    helper = AsyncMock(return_value={"ok": True, "dry": True})
    name = "place_guarded_order" if command == "trade" else "close_position"
    monkeypatch.setattr(toolbelt, name, helper)
    extra = ["--side", "yes", "--count", "1"] if command == "trade" else []
    parsed = cli.build_parser().parse_args([command, "--ticker", "FAKE", *extra])
    parsed.func(parsed)
    assert helper.await_args.kwargs["dry"] is True
    assert helper.await_args.kwargs["submission_route"] == "cli"
    assert json.loads(capsys.readouterr().out)["dry"]
    client.close.assert_awaited_once()


async def test_nonstandard_submission_route_is_rejected_before_client_calls():
    from kalshi_toolbox.agent.journal import make_decision_record
    from kalshi_toolbox.agent.toolbelt import close_position, place_guarded_order

    with pytest.raises(ValueError):
        make_decision_record("T", "yes", 1, 0.4, submission_route="arbitrary text")
    for result in (
        await place_guarded_order(None, "T", "yes", 1, submission_route="arbitrary text"),
        await close_position(None, "T", submission_route="arbitrary text"),
    ):
        assert result == {"ok": False, "reason": "invalid submission route"}


def test_cli_default_redacts_and_leaves_files_alone(tmp_path, monkeypatch, capsys):
    async def no_network(_):
        pytest.fail("unexpected account request")

    monkeypatch.setattr(subject, "account_fills", no_network)
    run_cmd("--demo", "--json")
    demo = json.loads(capsys.readouterr().out)
    assert demo["source"] == "fictional" and "mixed" in demo["issues"]
    rows = [FILL, DECISION, MANUAL]
    files = [tmp_path / f"private-{i}.jsonl" for i in range(3)]
    for f, row in zip(files, rows):
        f.write_text(json.dumps(row))
    opts = ["--fills", files[0], "--journal", files[1]]
    run_cmd(*opts, "--json")
    assert json.loads(capsys.readouterr().out) == {
        "source": "local",
        "review_required": False,
        "issues": [],
        "observed": ["journal_linked"],
    }
    with pytest.raises(SystemExit, match="1"):
        run_cmd(*opts, "--manual-ids", files[2], "--local-totals")
    output = capsys.readouterr()
    assert "journal_linked · 1" in output.out and "manual_gap" in output.out
    assert "private" not in output.out and not output.err
    assert {p: p.read_text() for p in tmp_path.iterdir()} == {
        p: json.dumps(r) for p, r in zip(files, rows)
    }


def test_cli_missing_malformed_and_noisy_failure_private(tmp_path, monkeypatch, capsys):
    async def failing(_):
        print("private", file=sys.stderr)
        print("private")
        raise OSError("private")

    monkeypatch.setattr(subject, "account_fills", failing)
    path = tmp_path / "private"
    for journal, issue in [
        (None, "input"),
        ("private", "input"),
        (json.dumps(DECISION), "account_read"),
    ]:
        if journal:
            path.write_text(journal)
        with pytest.raises(SystemExit, match="1"):
            run_cmd("--account-since", "2026-06-01", "--journal", path, "--json")
        text = capsys.readouterr()
        assert not text.err and "private" not in text.out
        assert json.loads(text.out) == {
            "source": "primary",
            "review_required": True,
            "issues": [issue],
            "observed": [],
        }
    with pytest.raises(SystemExit, match="1"):
        run_cmd("--demo", "--journal", path)
    assert "input" in capsys.readouterr().out


def test_explicit_account_cli_closes_and_stays_quiet(tmp_path, monkeypatch, capsys):
    from kalshi_toolbox.clients import kalshi_client

    clients = []

    class Reader(Fake):
        def __init__(self, max_retries):
            super().__init__(boundary="2023-02-02T12:00:00Z")
            clients.append(self)
            self.closed = False
            self.page = {"fills": [dict(FILL, created_time="2023-05-02T00:00:00Z")], "cursor": ""}
            assert max_retries == 1

        async def close(self):
            print("private")
            self.closed = True

    monkeypatch.setattr(kalshi_client, "KalshiClient", Reader)
    opts = ["--account-since", "2023-05-01", "--json"]
    with pytest.raises(SystemExit, match="1"):
        run_cmd(*opts)
    assert "journal_required" in capsys.readouterr().out and not clients
    path = tmp_path / "private"
    path.write_text(json.dumps(DECISION))
    run_cmd(*opts, "--journal", path)
    output = capsys.readouterr()
    assert not output.err and "private" not in output.out
    assert json.loads(output.out) == {
        "source": "primary",
        "observed": ["journal_linked"],
        "issues": [],
        "review_required": False,
    }
    assert len(clients) == 1 and clients[0].closed and len(clients[0].calls) == 3
    with pytest.raises(SystemExit, match="1"):
        run_cmd("--account-since", "bad", "--journal", path)
    assert "private" not in capsys.readouterr().out
    assert clients[1].closed and clients[1].calls == []

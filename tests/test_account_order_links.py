"""Cross-check fictional open orders and local evidence without acting on either."""

import json

import pytest

from kalshi_toolbox import cli
from kalshi_toolbox.agent.checkup import checkup
from kalshi_toolbox.agent.journal import write_journal
from kalshi_toolbox.clients import kalshi_client
from kalshi_toolbox.utils.daily_receipts import DailyReceipts
from tests import test_account_checkup as fixtures
from tests.test_account_checkup import CANARY, TODAY, _active, _void
from tests.test_exit_intents import open_case, read, run
from tests.test_receipt_inventory import add_entry
from tests.test_request_terms import request

book = fixtures.book


def snapshot(root):
    return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in root.rglob("*") if p.is_file()}


def resting(**changes):
    return dict(
        {
            "ticker": CANARY,
            "order_id": "still-open",
            "client_order_id": "other-request",
            "status": "resting",
            "remaining_count_fp": "0.50",
        },
        **changes,
    )


def pages(book, *rows):
    seen = []

    async def orders(**kwargs):
        assert kwargs["status"] == "resting"
        index = int(kwargs.get("cursor") or 0)
        seen.append(index)
        return {
            "cursor": str(index + 1) if index + 1 < len(rows) else "",
            "orders": [rows[index]],
        }

    book.get_orders = orders
    return seen


@pytest.mark.parametrize("match", ["order_id", "client_order_id"])
@pytest.mark.parametrize("ticker", [CANARY, "OTHER"])
async def test_a_matching_position_does_not_clear_an_open_order(book, tmp_path, match, ticker):
    row = _active(client_order_id="recorded-request")
    write_journal([row])
    second = resting(ticker=ticker, **{match: row[match]})
    calls = pages(book, resting(order_id="one", client_order_id="first"), second)
    before = snapshot(tmp_path)
    assert await checkup(book, today=TODAY) == ["resting_match"]
    assert calls == [0, 1]
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("claim", ["void", "rejection"])
async def test_rejected_or_zero_filled_requests_cannot_be_open(book, claim):
    row = (
        _void()
        if claim == "void"
        else request(
            client_order_id="refused", status="rejected", order_outcome="rejected", voided=True
        )
    )
    write_journal([_active(), row])
    pages(book, resting(client_order_id=row["client_order_id"]))
    assert await checkup(book, today=TODAY) == ["resting_match"]


async def test_every_ledger_and_both_sides_of_an_order_are_checked_once(book, tmp_path):
    write_journal([_active(client_order_id="collision")])
    daily = DailyReceipts()
    daily.begin("collision", CANARY, 3, 50)
    daily.reject("collision")
    pages(book, resting(order_id="example", client_order_id="collision"))
    before = snapshot(tmp_path)
    issues = await checkup(book, today=TODAY)
    assert sorted(issues) == ["receipt_overlap", "resting_match"]
    assert before == snapshot(tmp_path)


@pytest.mark.parametrize("key", ["order_id", "client_order_id"])
@pytest.mark.parametrize("kind", ["daily", "journal"])
async def test_review_overlap_only_within_the_same_identifier_namespace(book, key, kind):
    daily = DailyReceipts()
    daily.begin("request-a", CANARY, 3, 50)
    daily.acknowledge("request-a", "order-a", "0.50")
    values = {"order_id": "request-a", "client_order_id": "order-a"}
    if kind == "journal":
        write_journal([_active(**values)])
    else:
        pages(book, resting(**values))
    assert await checkup(book, today=TODAY) == []
    values[key] = {"order_id": "order-a", "client_order_id": "request-a"}[key]
    if kind == "journal":
        write_journal([_active(**values)])
        assert await checkup(book, today=TODAY) == ["receipt_overlap"]
    else:
        pages(book, resting(**values))
        assert await checkup(book, today=TODAY) == ["resting_match"]


@pytest.mark.parametrize(
    "change",
    [
        {"order_id": "bad id"},
        {"client_order_id": ""},
        {"client_order_id": None},
        {"client_order_id": False},
        {"client_order_id": "bad id"},
        {"client_order_id": "\t"},
    ],
)
async def test_invalid_reported_identifiers_do_not_produce_a_clean_check(book, change):
    pages(book, resting(**change))
    assert await checkup(book, today=TODAY) == ["orders"]


async def test_duplicate_client_id_across_pages_requires_review(book):
    pages(book, resting(order_id="1"), resting(order_id="2"))
    assert await checkup(book, today=TODAY) == ["orders"]


async def test_omitted_client_ids_never_create_an_imaginary_match(book):
    one, two = resting(order_id="one"), resting(order_id="two")
    del one["client_order_id"], two["client_order_id"]
    pages(book, one, two)
    assert await checkup(book, today=TODAY) == []


@pytest.mark.parametrize(
    "change",
    [
        {"ticker": "OTHER"},
        {"remaining_count_fp": "2.51"},
        {"fill_count_fp": "0.49"},
        {"fill_count_fp": "0.51", "remaining_count_fp": "2.50"},
        {"initial_count_fp": "3.01"},
        {"initial_count": 4},
        {"fill_count": "0.25"},
        {"client_order_id": "unrecognized"},
        {"order_id": "elsewhere"},
    ],
)
async def test_inconsistent_daily_acknowledgement_is_flagged(book, tmp_path, change):
    daily = DailyReceipts()
    daily.begin("other-request", CANARY, 3, 50)
    daily.acknowledge("other-request", "still-open", "0.50")
    pages(book, resting(**change))
    before = snapshot(tmp_path)
    assert await checkup(book, today=TODAY) == ["resting_match"]
    assert before == snapshot(tmp_path)


@pytest.mark.parametrize("request_id", [True, False])
@pytest.mark.parametrize("quantity,filled", [("2.50", "0.50"), ("1", "2"), ("0.01", "2.99")])
async def test_an_acknowledged_order_can_still_have_a_remaining_quantity(
    book, request_id, quantity, filled
):
    daily = DailyReceipts()
    daily.begin("other-request", CANARY, 3, 50)
    daily.acknowledge("other-request", "still-open", "0.50")
    row = resting(remaining_count_fp=quantity, fill_count_fp=filled)
    if not request_id:
        del row["client_order_id"]
    pages(book, row)
    assert await checkup(book, today=TODAY) == []


@pytest.mark.parametrize("source", ["resting", "daily", "journal"])
@pytest.mark.parametrize("origin", ["entry", "exit"])
@pytest.mark.parametrize("field", ["order_id", "client_order_id"])
async def test_database_links_checked_in_one_inactive_snapshot(
    book, tmp_path, origin, source, field
):
    path = tmp_path / "trading_system.db"
    case = await open_case(path)
    add_entry(path)
    pair = dict(client_order_id="fictional-request", order_id="fictional-purchase")
    if origin == "exit":
        assert await run(case)
        [pair] = read(case[0])
    assert await checkup(book, today=TODAY) == []
    link = {field: pair[field]}
    if source == "resting":
        pages(book, resting(**link))
    elif source == "journal":
        write_journal([_active(**link)])
    else:
        daily = DailyReceipts()
        req = link.get("client_order_id", "daily-request")
        daily.begin(req, CANARY, 2, 50)
        daily.acknowledge(req, link.get("order_id", "daily-order"), "0")
    before = snapshot(tmp_path)
    code = "resting_match" if source == "resting" else "receipt_overlap"
    assert await checkup(book, today=TODAY) == [code]
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("machine", [True, False])
def test_no_identifiers_or_account_values_in_cross_check_output(
    book, tmp_path, monkeypatch, capsys, machine
):
    pages(book, resting(order_id="example"))
    monkeypatch.setattr(kalshi_client, "KalshiClient", lambda: book)
    original = checkup

    async def dated(client):
        return await original(client, today=TODAY)

    monkeypatch.setattr("kalshi_toolbox.agent.checkup.checkup", dated)
    before = snapshot(tmp_path)
    args = cli.build_parser().parse_args(["checkup"] + (["--json"] if machine else []))
    with pytest.raises(SystemExit) as stop:
        args.func(args)
    assert stop.value.code == 1 and book.closed
    captured = capsys.readouterr()
    assert captured.err == ""
    assert not any(
        word in captured.out
        for word in [CANARY, "example", "other-request", str(tmp_path), "9000", "2.75"]
    )
    if machine:
        assert json.loads(captured.out) == {"review_required": True, "issues": ["resting_match"]}
    else:
        assert "[resting_match]" in captured.out
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize(
    "terms,clean",
    [
        ({"book_side": "ask", "outcome_side": "no", "no_price_dollars": "0.3700"}, True),
        ({"yes_price": 63, "action": "sell", "side": "yes"}, True),
        ({"no_price": 37, "yes_price_dollars": "0.630000"}, True),
        ({"book_side": "bid", "outcome_side": "yes"}, False),
        ({"action": "sell", "side": "no"}, False),
        ({"no_price_dollars": "0.3701"}, False),
        ({"yes_price_dollars": "0.6301"}, False),
        ({"yes_price": 61}, False),
        ({"no_price": 40}, False),
    ],
)
async def test_open_acknowledgement_must_agree_on_reported_direction_and_limit(book, terms, clean):
    daily = DailyReceipts()
    daily.begin("other-request", CANARY, 3, 37)
    daily.acknowledge("other-request", "still-open", "0.50")
    pages(book, resting(**terms))
    assert await checkup(book, today=TODAY) == ([] if clean else ["resting_match"])


async def test_a_rejected_daily_request_cannot_also_be_open(book):
    daily = DailyReceipts()
    daily.begin("other-request", CANARY, 3, 37)
    daily.reject("other-request")
    pages(book, resting())
    assert await checkup(book, today=TODAY) == ["resting_match"]


async def test_a_database_change_withholds_all_matches_from_the_snapshot(
    book, tmp_path, monkeypatch
):
    from kalshi_toolbox.agent import receipt_check

    path = tmp_path / "trading_system.db"
    await open_case(path)
    add_entry(path)
    pages(book, resting(order_id="fictional-purchase"))
    assert await checkup(book, today=TODAY) == ["resting_match"]
    read_sections = receipt_check._review

    def changing(db):
        result = read_sections(db)
        (tmp_path / "trading_system.db-wal").write_bytes(b"unstable")
        return result

    monkeypatch.setattr(receipt_check, "_review", changing)
    assert await checkup(book, today=TODAY) == ["entries"]


@pytest.mark.parametrize("bad", ["bad id", "bad\tid", "bad\u200bid"])
@pytest.mark.parametrize("name", ["order_id", "client_order_id", "ticker"])
async def test_unusable_daily_reference_withholds_review(book, tmp_path, name, bad):
    daily = DailyReceipts()
    daily.begin("other-request", CANARY, 3, 37)
    daily.acknowledge("other-request", "still-open", "0.50")
    rows = [json.loads(line) for line in daily.path.read_bytes().splitlines()]
    for row in rows:
        if name in row:
            row[name] = bad
    daily.path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    before = snapshot(tmp_path)
    assert await checkup(book, today=TODAY) == ["daily"]
    assert snapshot(tmp_path) == before

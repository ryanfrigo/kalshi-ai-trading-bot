"""No real client, network or live account. A run may only read its inputs."""

import json
import sqlite3
from contextlib import closing
from datetime import date
from decimal import Context, Inexact, ROUND_DOWN, localcontext

import pytest

from kalshi_toolbox import cli
from kalshi_toolbox.agent.checkup import checkup
from kalshi_toolbox.agent.journal import write_journal
from kalshi_toolbox.agent.policy import save_policy
from kalshi_toolbox.clients import kalshi_client
from kalshi_toolbox.risk.risk_governor import RiskGovernor

TODAY = date(2026, 11, 25)
CANARY = "PRIVATE-TEST-TICKER"


class Reads:
    closed = False

    async def get_balance(self):
        return {"balance": 9000, "portfolio_value": 1000}

    async def get_positions(self, **kwargs):
        assert kwargs["limit"] == 200
        if not kwargs.get("cursor"):
            return {"market_positions": [], "cursor": "page2"}
        return {
            "cursor": "",
            "market_positions": [
                {"ticker": CANARY, "position_fp": "-2.75", "market_exposure_dollars": "1.50"}
            ]
        }

    async def get_orders(self, **kwargs):
        assert kwargs["status"] == "resting"
        return {
            "cursor": "",
            "orders": [{"ticker": CANARY, "remaining_count_fp": "7.25", "order_id": "SENSITIVE"}]
        }

    async def close(self):
        self.closed = True


@pytest.fixture()
def book(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    RiskGovernor().save_state(
        {"date": TODAY.isoformat(), "sod_equity_cents": 10000, "peak_equity_cents": 10000}
    )
    write_journal(
        [{"ticker": CANARY, "action": "buy", "side": "no", "count": 2.75,
          "order_id": "example", "rationale": "PRIVATE"}]
    )
    save_policy({"meta": {"generated_date": TODAY.isoformat()}, "blocks": []})
    return Reads()


async def test_exhausts_pages_exact_boundary_no_changes(book, tmp_path):
    def snapshot():
        return {
            p: (p.stat().st_mtime_ns, p.read_bytes()) for p in tmp_path.rglob("*") if p.is_file()
        }

    before = snapshot()
    assert await checkup(book, today=TODAY) == []
    assert before == snapshot()


async def test_both_names_and_fixed_point_only(book):
    async def balance():
        return {"balance_dollars": "90.00", "portfolio_value_dollars": "10.0099"}

    book.get_balance = balance
    assert await checkup(book, today=TODAY) == []

    async def conflict():
        return {**await balance(), "portfolio_value": 1001}

    book.get_balance = conflict
    assert "balance" in await checkup(book, today=TODAY)


async def test_daily_receipt_check_never_repairs_or_exposes_identifiers(book):
    from kalshi_toolbox.utils.daily_receipts import DailyReceipts

    log = DailyReceipts()
    log.begin("PRIVATE", CANARY, 2, 80)
    before = log.path.read_bytes()
    assert await checkup(book, today=TODAY) == ["daily"]
    assert log.path.read_bytes() == before
    log.acknowledge("PRIVATE", "exchange", "0.00")
    assert await checkup(book, today=TODAY) == []
    log.path.write_text("corrupt")
    assert await checkup(book, today=TODAY) == ["daily"]


async def test_counts_every_resting_page_without_netting(book):
    async def orders(**kw):
        if kw.get("cursor"):
            return {"cursor": "", "orders": [{"ticker": CANARY, "order_id": "2", "remaining_count_fp": "0.01"}]}
        return {**await Reads().get_orders(**kw), "cursor": "next"}

    book.get_orders = orders
    assert await checkup(book, today=TODAY) == ["gross_size"]


@pytest.mark.parametrize("extra, expected", [("7.25", []), ("7.26", ["gross_size"])])
async def test_face_and_journal_keep_every_hundredth_under_host_rounding(book, extra, expected):
    write_journal([
        {"ticker": CANARY, "action": "buy", "side": "no", "count": 3.50, "order_id": "a"},
        {"ticker": CANARY, "action": "sell", "side": "no", "count": 0.75, "order_id": "b"},
    ])

    async def orders(**kw):
        return {"cursor": "", "orders": [{"ticker": CANARY, "order_id": "o", "remaining_count_fp": extra}]}

    book.get_orders = orders
    with localcontext(Context(prec=1, rounding=ROUND_DOWN)) as ctx:
        assert await checkup(book, today=TODAY) == expected
        assert not ctx.flags[Inexact]


async def test_cash_boundary_does_not_drop_an_order_fraction(book):
    async def orders(**kw):
        return {"cursor": "", "orders": [
            {"ticker": "EMPTY", "order_id": "first", "remaining_count_fp": "90"},
            {"ticker": "EMPTY", "order_id": "next", "remaining_count_fp": "0.01"},
        ]}

    book.get_orders = orders
    with localcontext(Context(prec=2, rounding=ROUND_DOWN)):
        assert set(await checkup(book, today=TODAY)) == {"cash", "gross_size"}


async def test_disagreeing_price_fields_require_review_even_at_the_gross_boundary(book):
    async def orders(**kw):
        original = await Reads().get_orders(**kw)
        original["orders"][0].update(
            yes_price_dollars="0.3500", no_price_dollars="0.6501", book_side="bid"
        )
        return original

    book.get_orders = orders
    assert await checkup(book, today=TODAY) == ["orders"]


@pytest.mark.parametrize("price,expected", [("0.300000", []), ("0.300001", ["entries"])])
async def test_local_fill_price_respects_limit_to_the_last_decimal(book, price, expected):
    from kalshi_toolbox.utils.database import DatabaseManager

    await DatabaseManager().initialize()
    with sqlite3.connect("trading_system.db") as db:
        db.execute("""
            INSERT INTO entry_receipts
            (position_id, client_order_id, market_id, side, requested_count, limit_cents,
             state, order_id, fill_count, average_price, average_fee)
            VALUES (1, 'example', 'EXAMPLE', 'YES', 2, 30, 'filled', 'local', '2', ?, '0')
        """, (price,))
    db.close()
    with localcontext(Context(prec=2, rounding=ROUND_DOWN)):
        assert await checkup(book, today=TODAY) == expected


@pytest.mark.parametrize("cost,extra", [("9", []), ("10.01", ["held_size"]), ("NaN", ["basis"])])
async def test_gross_and_actual_cost_have_separate_flags(book, cost, extra):
    write_journal([{"ticker": CANARY, "action": "buy", "side": "yes", "count": 20, "order_id": "a"}])

    async def positions(**kw):
        return {
            "cursor": "",
            "market_positions": [
                {"ticker": CANARY, "position_fp": "20.00", "market_exposure_dollars": cost}
            ]
        }

    book.get_positions = positions
    assert set(await checkup(book, today=TODAY)) == {"gross_size", *extra}


async def test_matches_signed_size_on_a_partial_close_without_changing_the_book(book):
    buy = {"ticker": CANARY, "action": "buy", "side": "no", "count": 3.5, "order_id": "a"}
    sell = {**buy, "action": "sell", "count": 0.75, "order_id": "b"}
    void = dict(buy, order_id="c", voided=True,
                terminal_receipt={"status": "canceled", "fill_count_fp": "0"})
    write_journal([buy, sell, void])
    assert await checkup(book, today=TODAY) == []
    for rows in [
        [buy],
        [{**buy, "side": "yes", "count": 2.75}],
        [buy, sell, {**buy, "ticker": "X", "order_id": "c"}],
    ]:
        write_journal(rows)
        assert await checkup(book, today=TODAY) == ["history"]
    for rows in [[buy, buy], [buy, sell, {**buy, "voided": True}],
                 [{**buy, "count": "NaN"}], [{**buy, "side": "?"}]]:
        write_journal(rows)
        assert await checkup(book, today=TODAY) == ["journal"]


@pytest.mark.parametrize(
    "reply",
    [
        {"cursor": "", "orders": None},
        {},
        {"orders": [], "cursor": "loop"},
        {"orders": [], "cursor": 0},
        {"cursor": "", "orders": [None]},
        {"cursor": "", "orders": [{"ticker": "A", "order_id": "coid:local", "remaining_count_fp": "1"}]},
        {"cursor": "", "orders": [{"ticker": "A", "order_id": "x/y", "remaining_count_fp": "1"}]},
        {"cursor": "", "orders": [{"ticker": "A", "order_id": "o", "remaining_count_fp": "NaN"}]},
        {
            "cursor": "",
            "orders": [
                {"ticker": "A", "order_id": "o", "remaining_count_fp": "1", "remaining_count": 2}
            ]
        },
        {"cursor": "", "orders": [{"ticker": "A", "order_id": "o", "remaining_count_fp": "1", "subaccount": 4}]},
        {
            "cursor": "",
            "orders": [
                {
                    "ticker": "A",
                    "order_id": "o",
                    "remaining_count_fp": "1",
                    "book_side": "ask",
                    "outcome_side": "yes",
                }
            ]
        },
        {"cursor": "", "orders": [{"ticker": "A", "order_id": "o", "remaining_count_fp": 1}] * 2},
    ],
)
async def test_bad_pages_never_report_clear(book, reply):
    async def orders(**kw):
        return reply

    book.get_orders = orders
    assert "orders" in await checkup(book, today=TODAY)


@pytest.mark.parametrize(
    "change, issue",
    [
        ({"market_ticker": "OTHER"}, "positions"),
        ({"position": -1}, "positions"),
        ({"market_exposure": 1}, "basis"),
        ({"subaccount_number": 1}, "positions"),
    ],
)
async def test_inconsistent_holdings_block_an_account_check(book, change, issue):
    async def positions(**kw):
        return {
            "cursor": "",
            "market_positions": [
                {
                    "ticker": CANARY,
                    "position_fp": "-2.75",
                    "market_exposure_dollars": "1.50",
                    **change,
                }
            ]
        }

    book.get_positions = positions
    assert issue in await checkup(book, today=TODAY)


@pytest.mark.parametrize("reply", [{}, {"balance": True, "portfolio_value": 100}, {"balance": 100}])
async def test_incomplete_balance_blocks_review(book, reply):
    async def balance():
        return reply

    book.get_balance = balance
    assert "balance" in await checkup(book, today=TODAY)


async def test_incomplete_orders_do_not_mask_held_concentration(book):
    async def orders(**kw):
        raise OSError("offline")

    async def positions(**kw):
        return {
            "cursor": "",
            "market_positions": [
                {"ticker": CANARY, "position_fp": "30.00", "market_exposure_dollars": "24.50"}
            ]
        }

    book.get_orders, book.get_positions = orders, positions
    assert set(await checkup(book, today=TODAY)) == {"orders", "gross_size", "held_size", "history"}


@pytest.mark.parametrize("bad", ["1e-1", "", "1.005", "1_0", "--2", True, 2.3])
async def test_invalid_fixed_point_count_is_not_interpreted_as_a_position(book, bad):
    async def positions(**kw):
        return {
            "cursor": "",
            "market_positions": [
                {"ticker": CANARY, "position_fp": bad, "market_exposure_dollars": "0.10"}
            ]
        }

    book.get_positions = positions
    assert "positions" in await checkup(book, today=TODAY)


async def test_halt_pending_missing_coverage_and_stale_policy(book):
    RiskGovernor().trip_manual_halt(CANARY)
    write_journal([{"ticker": CANARY, "status": "pending", "action": "buy"}])
    issues = await checkup(book, today=date(2026, 12, 5))
    assert set(issues) == {"halt", "baseline", "policy", "pending", "history"}


async def test_loss_limit_check_does_not_reset_peak(book):
    g = RiskGovernor()
    state = {"date": TODAY.isoformat(), "sod_equity_cents": 12000, "peak_equity_cents": 12000}
    g.save_state(state)
    assert await checkup(book, today=TODAY) == ["halt"]
    assert g.load_state() == state


async def test_never_initializes_governor_or_logs_when_files_are_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert set(await checkup(Reads(), today=TODAY)) == {"journal", "policy", "baseline"}
    assert not list(tmp_path.rglob("*"))


@pytest.mark.parametrize(
    "state, fee, flagged",
    [
        ("pending", None, True),
        ("review", None, True),
        ("partial", None, True),
        ("partial", "0.0005", False),
        ("filled", "0.0125", False),
        ("filled", "-0.04", True),
        ("filled", "NaN", True),
        ("filled", "1e-2", True),
        ("unfilled", None, False),
        ("rejected", None, False),
    ],
)
async def test_checks_local_receipts_without_ids_or_writes(book, tmp_path, state, fee, flagged):
    from kalshi_toolbox.utils.database import DatabaseManager

    await DatabaseManager().initialize()
    path = tmp_path / "trading_system.db"
    with sqlite3.connect(path) as db:
        db.execute(
            """
            INSERT INTO entry_receipts
            (position_id, client_order_id, market_id, side, requested_count, limit_cents,
             state, order_id, fill_count, average_price, average_fee)
            VALUES (1, 'SENSITIVE', ?, 'YES', 1, 30, ?, ?, ?, ?, ?)
        """,
            (
                CANARY,
                state,
                None if state == "rejected" else "PRIVATE",
                {"rejected": None, "unfilled": "0", "partial": "0.35"}.get(state, "1"),
                "0.30" if state in ("filled", "partial") else None,
                fee,
            ),
        )
    db.close()
    before = {p: p.read_bytes() for p in tmp_path.glob("trading_system.db*")}
    assert await checkup(book, today=TODAY) == (["entries"] if flagged else [])
    assert before == {p: p.read_bytes() for p in tmp_path.glob("trading_system.db*")}


async def test_unreadable_legacy_database_requires_review_and_no_migration(book, tmp_path):
    path = tmp_path / "trading_system.db"
    path.write_bytes(b"broken")
    assert await checkup(book, today=TODAY) == ["entries"]
    assert path.read_bytes() == b"broken"


async def test_an_unknown_exit_in_the_default_ledger_cannot_pass_account_review(book, tmp_path):
    from tests.test_exit_intents import open_case, run

    path = tmp_path / "trading_system.db"
    db, position, exchange = await open_case(path)
    exchange.send = lambda kwargs: None
    await run((db, position, exchange))
    before = path.read_bytes()
    assert await checkup(book, today=TODAY) == ["exits"]
    assert path.read_bytes() == before
    assert len(exchange.sent) == 1


async def test_matching_position_size_cannot_clear_unconfirmed_guarded_receipt(book):
    row = dict(
        ticker=CANARY,
        action="buy",
        side="no",
        count=2.75,
        price=0.42,
        order_id="test",
        client_order_id="request",
        order_type="limit",
    )
    write_journal([row])
    assert "journal" in await checkup(Reads(), today=TODAY)
    row.pop("order_type")
    write_journal([row, dict(row, ticker="OTHER", order_id="other")])
    assert "journal" in await checkup(Reads(), today=TODAY)


async def test_wal_read_creates_no_new_sidecars(book, tmp_path):
    from kalshi_toolbox.agent.receipt_check import check_database
    from kalshi_toolbox.utils.database import DatabaseManager

    await DatabaseManager().initialize()
    path = tmp_path / "trading_system.db"
    backup = tmp_path / "consistent.db"
    db = sqlite3.connect(path)
    try:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        db.execute("CREATE TABLE fake (n INTEGER)")
        db.commit()
        assert await checkup(book, today=TODAY) == ["entries"]
        with closing(sqlite3.connect(backup)) as copy:
            db.backup(copy)
    finally:
        db.close()

    # SQLite builds can retain a zero-length WAL and shared memory after close.
    # Both artifacts require review. The backup must be readable on either build.
    before = {p: p.read_bytes() for p in tmp_path.glob("*.db*")}
    retained = any(p.name.startswith(path.name + "-") for p in before)
    assert await checkup(book, today=TODAY) == (["entries"] if retained else [])
    assert check_database(backup) == []
    assert before == {p: p.read_bytes() for p in tmp_path.glob("*.db*")}


def test_cli_does_not_echo_keys_holdings_or_exception_text(book, monkeypatch, capsys):
    async def fail(**kw):
        print("SENSITIVE")
        raise RuntimeError(CANARY)

    book.get_orders = fail
    monkeypatch.setattr(kalshi_client, "KalshiClient", lambda: book)
    args = cli.build_parser().parse_args(["checkup", "--json"])
    with pytest.raises(SystemExit) as stop:
        args.func(args)
    assert stop.value.code == 1 and book.closed
    captured = capsys.readouterr()
    assert captured.err == ""
    assert not any(word in captured.out for word in [CANARY, "SENSITIVE", "PRIVATE", "9000"])
    data = json.loads(captured.out)
    assert data["review_required"] and "orders" in data["issues"]


def test_no_mutation_switch():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["checkup", "--live"])


def _active(**changes):
    row = dict(ticker=CANARY, action="buy", side="no", count=2.75, order_id="example")
    return dict(row, **changes)


def _assert_submission_hold():
    from kalshi_toolbox.agent.submissions import SubmissionJournal

    with pytest.raises(ValueError):
        SubmissionJournal.snapshot(None)


@pytest.mark.parametrize("change", [
    {"order_id": None}, {"order_id": ""}, {"order_id": "id with spaces"},
    {"order_id": "coid:local"}, {"order_id": "part/other"}, {"order_id": ".."},
    {"order_id": "x" * 129}, {"order_id": "order?other"},
    {"submission_route": "simulation"}, {"submission_route": "unknown"},
    {"status": "rejected"}, {"order_outcome": "rejected"},
    {"market_ticker": "OTHER"}, {"subaccount": 1},
    {"client_order_id": None}, {"voided": 0}, {"original_count": 2},
    {"terminal_receipt": {"status": "executed", "fill_count_fp": "1"}},
    {"terminal_receipt": None},
])
async def test_equivalent_size_cannot_repair_damaged_order_identity(book, change):
    write_journal([_active(**change)])
    assert await checkup(book, today=TODAY) == ["journal"]
    _assert_submission_hold()


async def test_missing_order_id_requires_review_even_in_legacy_journals(book):
    row = _active()
    del row["order_id"]
    write_journal([row])
    assert await checkup(book, today=TODAY) == ["journal"]
    _assert_submission_hold()


@pytest.mark.parametrize("state", [dict(order_outcome="outcome_unknown"), dict(status="pending")])
async def test_either_unresolved_marker_still_requires_order_review(book, state):
    write_journal([_active(**state)])
    assert set(await checkup(book, today=TODAY)) == {"pending", "history"}
    _assert_submission_hold()


async def test_unknown_claim_does_not_hide_an_id_collision(book):
    write_journal([_active(), _active(order_outcome="outcome_unknown")])
    assert set(await checkup(book, today=TODAY)) == {"pending", "journal"}
    _assert_submission_hold()


async def test_read_only_review_checks_private_journal_mode(book):
    import os
    from pathlib import Path
    from kalshi_toolbox.agent.journal import DEFAULT_JOURNAL_PATH

    if os.name != "posix":
        pytest.skip("POSIX mode bits only")
    path = Path(DEFAULT_JOURNAL_PATH)
    path.chmod(0o640)
    assert await checkup(book, today=TODAY) == ["journal"]
    _assert_submission_hold()
    assert path.stat().st_mode & 0o777 == 0o640


def _void():
    from kalshi_toolbox.agent.pending import apply_receipt
    from tests.test_request_terms import order, request

    row, change = apply_receipt(request(), order(fill_count_fp="0", taker_fill_cost_dollars="0"))
    assert change and row["voided"] is True
    return row


async def test_real_zero_fill_and_rejection_shapes_are_exempt_from_holdings(book):
    from kalshi_toolbox.agent.submissions import SubmissionJournal
    from tests.test_request_terms import request

    rejected = request(client_order_id="refused", status="rejected",
                       order_outcome="rejected", voided=True)
    rows = [_void(), rejected, _active()]
    write_journal(rows)
    assert await checkup(book, today=TODAY) == []
    assert SubmissionJournal.snapshot(None).before == rows


@pytest.mark.parametrize("change", [
    {"order_id": "example"}, {"voided": 1}, {"status": "rejected"},
    {"order_outcome": "rejected"}, {"outcome": {"won": True}},
    {"terminal_receipt": {}}, {"requested_price": 0.5}, {"original_count": 5},
    {"order_type": "market"}, {"client_order_id": "changed"},
])
async def test_void_flag_is_insufficient_to_discard_an_order(book, change):
    write_journal([_active(), dict(_void(), **change)])
    assert await checkup(book, today=TODAY) == ["journal"]
    _assert_submission_hold()


@pytest.mark.parametrize("change", [
    {"fill_count_fp": "0.01"}, {"remaining_count_fp": "0.01"},
    {"taker_fees_dollars": "0.01"}, {"status": "resting"},
    {"initial_count_fp": "4"}, {"client_order_id": "elsewhere"},
    {"book_side": "bid"}, {"yes_price_dollars": "0.41"},
])
async def test_cancel_receipt_must_still_prove_zero_fills(book, change):
    row = _void()
    row["terminal_receipt"].update(change)
    write_journal([_active(), row])
    assert await checkup(book, today=TODAY) == ["journal"]
    _assert_submission_hold()

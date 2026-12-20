"""A clean read-only report needs stable evidence across the observation window."""

import json
from datetime import datetime, timedelta

import pytest

from kalshi_toolbox import cli
from kalshi_toolbox.agent.checkup import checkup
from kalshi_toolbox.clients import kalshi_client
from kalshi_toolbox.risk.risk_governor import RiskGovernor
from kalshi_toolbox.utils.daily_receipts import DailyReceipts
from tests import test_account_checkup as fixtures
from tests.test_account_checkup import CANARY, TODAY
from tests.test_account_order_links import snapshot

book = fixtures.book


class Moving:
    def __init__(self, change=None):
        self.calls = []
        self.round = 0
        self.change = change or (lambda *_: None)
        self.closed = False

    async def get_balance(self):
        self.round += 1
        self.calls.append("balance")
        reply = {"balance_dollars": "90.000100", "portfolio_value_dollars": "10.00"}
        self.change(self.round, "balance", reply)
        return reply

    async def get_positions(self, **params):
        self.calls.append("positions")
        rows = [
            {"ticker": CANARY, "market_exposure_dollars": "1.50", "position_fp": "-2.75"},
            {"ticker": "OTHER", "market_exposure_dollars": "0.00", "position_fp": "0.00"},
        ]
        self.change(self.round, "positions", rows)
        return {"cursor": "", "market_positions": rows}

    async def get_orders(self, **params):
        assert params["status"] == "resting"
        page = int(params.get("cursor") or 0)
        self.calls.append(f"orders-{page}")
        rows = [
            {
                "ticker": CANARY,
                "remaining_count_fp": "0.75",
                "order_id": "A",
                "client_order_id": "X",
            },
            {
                "ticker": CANARY,
                "remaining_count_fp": "0.75",
                "order_id": "B",
                "client_order_id": "Y",
            },
        ]
        self.change(self.round, "resting", rows)
        return {"cursor": "1" if page == 0 else "", "orders": [rows[page]]}

    async def close(self):
        self.closed = True


async def test_two_clean_passes_exhaust_cursors_without_writing(book, tmp_path):
    client = Moving()
    before = snapshot(tmp_path)
    assert await checkup(client, today=TODAY) == []
    assert client.calls == ["balance", "positions", "orders-0", "orders-1"] * 2
    assert before == snapshot(tmp_path)


@pytest.mark.parametrize("phase", [1, 2])
@pytest.mark.parametrize("area", ["orders", "positions"])
@pytest.mark.parametrize("metadata", [{"exchange_index": 1}, {"subaccount_number": "PRIVATE"}])
async def test_wrong_page_scope_invalidates_either_observation(book, tmp_path, phase, area, metadata):
    client = Moving()
    method = "get_" + area
    original = getattr(client, method)

    async def scoped(**params):
        response = await original(**params)
        if client.round == phase and response["cursor"] == "":
            response.update(metadata)
        return response

    setattr(client, method, scoped)
    before = snapshot(tmp_path)
    issues = await checkup(client, today=TODAY)
    assert area in issues and "PRIVATE" not in str(issues)
    assert ("snapshot_changed" in issues) is (phase == 2)
    assert client.round == phase and before == snapshot(tmp_path)


async def test_shuffled_rows_and_page_order_do_not_invalidate_the_report(book):
    def change(n, stage, rows):
        if n == 2 and isinstance(rows, list):
            rows.reverse()

    client = Moving(change)
    assert await checkup(client, today=TODAY) == []
    assert client.round == 2


@pytest.mark.parametrize(
    "area,update",
    [
        ("balance", {"balance_dollars": "90.000101"}),
        ("balance", {"portfolio_value_dollars": "10.01"}),
        ("balance", {"updated_ts": 1777777777}),
        ("positions", {"market_exposure_dollars": "1.500001"}),
        ("positions", {"position_fp": "-2.74"}),
        ("positions", {"total_traded_dollars": "5.00"}),
        ("positions", {"fees_paid_dollars": "0.0001"}),
        ("positions", {"realized_pnl_dollars": "-0.01"}),
        ("positions", {"last_updated_ts": "2026-11-25T00:00:01Z"}),
        ("resting", {"order_id": "other"}),
        ("resting", {"client_order_id": "other"}),
        ("resting", {"remaining_count_fp": "0.74"}),
        ("resting", {"fill_count_fp": "0.01"}),
        ("resting", {"no_price_dollars": "0.74"}),
        ("resting", {"outcome_side": "yes", "book_side": "bid"}),
        ("resting", {"ticker": "OTHER"}),
    ],
)
async def test_equal_exposure_totals_cannot_hide_activity_between_reads(
    book, tmp_path, area, update
):
    def change(n, stage, rows):
        if n == 2 and stage == area:
            target = rows if area == "balance" else rows[0 if area == "positions" else 1]
            target.update(update)

    before = snapshot(tmp_path)
    client = Moving(change)
    result = await checkup(client, today=TODAY)
    assert "snapshot_changed" in result
    assert client.round == 2 and before == snapshot(tmp_path)
    assert CANARY not in str(result)


@pytest.mark.parametrize("area", ["balance", "positions", "resting"])
async def test_failed_confirmation_is_not_retried_or_echoed(book, area):
    def change(n, stage, rows):
        if n == 2 and stage == area:
            raise TimeoutError("fictional sensitive information")

    client = Moving(change)
    issues = await checkup(client, today=TODAY)
    assert ("orders" if area == "resting" else area) in issues
    assert "snapshot_changed" in issues and client.round == 2
    assert "fictional" not in str(issues)


async def test_initial_review_issue_needs_no_confirmation_or_retry(book):
    def change(n, stage, rows):
        if stage == "resting":
            rows[1]["order_id"] = "example"

    client = Moving(change)
    assert await checkup(client, today=TODAY) == ["resting_match"]
    assert client.round == 1


@pytest.mark.parametrize("round_no", [1, 2])
@pytest.mark.parametrize(
    "name",
    [
        "decision_journal.jsonl",
        "decision_journal.jsonl.requests.jsonl",
        "edge_policy.json",
        "risk_governor_state.json",
        "daily_orders.jsonl",
    ],
)
async def test_identical_replacement_of_a_local_input_during_a_read_blocks_a_clean_report(
    book, tmp_path, round_no, name
):
    daily = DailyReceipts()
    daily.begin("local-request", CANARY, 3, 45)
    daily.reject("local-request")
    target = RiskGovernor().state_path.parent / name
    if name.endswith(".requests.jsonl"):
        from kalshi_toolbox.agent.request_index import entry

        journal = target.parent / "decision_journal.jsonl"
        row = dict(json.loads(journal.read_text()), request_index=1, client_order_id="TEST")
        journal.write_text(json.dumps(row) + "\n")
        target.write_text(json.dumps(entry(row)) + "\n")
        target.chmod(0o600)
    old = target.read_bytes()
    swaps = []

    def change(n, stage, rows):
        if n == round_no and stage == "positions" and not swaps:
            copy = target.with_name("later")
            copy.write_bytes(old)
            copy.chmod(0o600)
            copy.replace(target)
            swaps.append(True)

    assert "snapshot_changed" in await checkup(Moving(change), today=TODAY)
    assert swaps and target.read_bytes() == old


async def test_database_created_during_the_first_read_cannot_certify_earlier_account_rows(
    book, tmp_path
):
    from tests.test_exit_intents import open_case

    backup = tmp_path / "spare.db"
    await open_case(backup)

    def change(n, stage, rows):
        if n == 1 and stage == "positions":
            backup.rename(tmp_path / "trading_system.db")

    assert await checkup(Moving(change), today=TODAY) == ["snapshot_changed"]


async def test_manual_halt_appearing_at_confirmation_is_observed_without_reset(book):
    governor = RiskGovernor()
    old = governor.state_path.read_bytes()

    def change(n, stage, rows):
        if n == 2 and stage == "balance":
            governor.trip_manual_halt("example")

    result = await checkup(Moving(change), today=TODAY)
    assert set(result) == {"halt", "snapshot_changed"}
    assert governor.state_path.read_bytes() == old and governor.is_manually_halted()


async def test_an_error_object_with_old_values_cannot_pass_as_a_balance(book):
    def change(n, stage, reply):
        if stage == "balance":
            reply["error"] = {"message": "example"}

    client = Moving(change)
    assert await checkup(client, today=TODAY) == ["balance", "baseline"]
    assert client.round == 1


def test_cli_confirms_with_one_client_and_never_prints_input_or_error_details(
    book, monkeypatch, capsys
):
    def change(n, stage, rows):
        if n == 2 and stage == "positions":
            rows[0]["fees_paid_dollars"] = "0.012345"

    client = Moving(change)
    calls = []

    def get_client():
        calls.append(True)
        return client

    async def dated(account):
        return await checkup(account, today=TODAY)

    monkeypatch.setattr(kalshi_client, "KalshiClient", get_client)
    monkeypatch.setattr("kalshi_toolbox.agent.checkup.checkup", dated)
    args = cli.build_parser().parse_args(["checkup", "--json"])
    with pytest.raises(SystemExit) as failure:
        args.func(args)
    assert failure.value.code == 1 and calls == [True] and client.closed
    text = capsys.readouterr()
    assert not text.err and "0.012345" not in text.out and CANARY not in text.out
    assert json.loads(text.out) == {"review_required": True, "issues": ["snapshot_changed"]}


@pytest.mark.parametrize("tick", [1, 2])
async def test_midnight_during_either_pass_requires_a_new_review(book, monkeypatch, tick):
    client = Moving()

    class Clock:
        @staticmethod
        def now(zone):
            day = TODAY + timedelta(days=int(client.round >= tick))
            return datetime.combine(day, datetime.min.time(), tzinfo=zone)

    monkeypatch.setattr("kalshi_toolbox.agent.checkup.datetime", Clock)
    assert await checkup(client) == ["snapshot_changed"]
    assert client.round == tick


@pytest.mark.parametrize("field", ["max_position_size_pct", "max_daily_loss_pct"])
async def test_configuration_changes_during_confirmation_are_detected(book, monkeypatch, field):
    from kalshi_toolbox.config.settings import settings

    def change(n, stage, rows):
        if n == 2 and stage == "balance":
            setting = getattr(settings.trading, field)
            monkeypatch.setattr(settings.trading, field, setting + 0.25)

    assert await checkup(Moving(change), today=TODAY) == ["snapshot_changed"]


async def test_late_local_database_activity_invalidates_the_review(book, tmp_path):
    def change(n, stage, rows):
        if n == 2 and stage == "positions":
            (tmp_path / "trading_system.db-wal").touch()

    result = await checkup(Moving(change), today=TODAY)
    # An unreadable default database uses the existing account code.
    assert result == ["entries", "snapshot_changed"]


async def test_client_reusing_the_same_mutated_dictionary_cannot_erase_the_change(book):
    class Reused(Moving):
        async def get_balance(self):
            if self.round == 0:
                self.payload = await super().get_balance()
            else:
                self.round += 1
                self.payload["updated_ts"] = 123456789
            return self.payload

    assert await checkup(Reused(), today=TODAY) == ["snapshot_changed"]


@pytest.mark.parametrize("mark", [None, "0", "0.000001", "0.99", "10.00"])
@pytest.mark.parametrize("include_flat_row", [True, False])
async def test_flat_inventory_cannot_back_a_positive_mark(book, tmp_path, mark, include_flat_row):
    from kalshi_toolbox.agent.journal import write_journal

    write_journal([])
    client = Moving()
    initial = {"balance": 10000, "portfolio_value": 0}
    if mark is not None:
        initial = {"balance": 10000, "portfolio_value_dollars": mark}

    async def balance():
        client.round += 1
        return initial

    async def positions(**params):
        flat = {"ticker": CANARY, "position_fp": "0.00", "market_exposure_dollars": "0"}
        return {"market_positions": [flat] if include_flat_row else [], "event_positions": [], "cursor": ""}

    async def orders(**params):
        return {"orders": [], "cursor": ""}

    client.get_balance = balance
    client.get_positions = positions
    client.get_orders = orders
    before = snapshot(tmp_path)
    issues = await checkup(client, today=TODAY)
    assert issues == ([] if mark in (None, "0") else ["positions"])
    assert client.round == (2 if not issues else 1)
    assert before == snapshot(tmp_path)


@pytest.mark.parametrize("bad", [
    {"market_exposure_dollars": "0.000001"},
    {"market_exposure_dollars": "PRIVATE"},
    {"market_exposure": 2},
    {"market_exposure": False},
])
async def test_flat_history_cannot_conceal_bad_basis_on_another_market(book, tmp_path, bad):
    def change(_, section, rows):
        if section == "positions":
            rows[1].update(bad)

    client = Moving(change)
    before = snapshot(tmp_path)
    assert await checkup(client, today=TODAY) == ["basis"]
    assert client.round == 1 and before == snapshot(tmp_path)


async def test_flat_history_without_basis_and_open_contracts_at_zero_mark_are_supported(book):
    def change(_, section, rows):
        if section == "positions":
            del rows[1]["market_exposure_dollars"]
        elif section == "balance":
            rows.update(balance_dollars="100.00", portfolio_value_dollars="0.00")

    client = Moving(change)
    assert await checkup(client, today=TODAY) == []
    assert client.round == 2

"""scripts/sync_positions.py on fakes and a temp database. It replaces local position
rows, so nothing may be deleted until every read has worked. The fake has no order methods."""
import asyncio
import runpy
import sqlite3
from pathlib import Path

import pytest

from scripts import sync_positions as sp
from kalshi_toolbox.utils.database import DatabaseManager


def _row(ticker, fp="5.00"):
    return {"ticker": ticker, "position_fp": fp}


MARKET = {"market": {"yes_bid_dollars": "0.40", "yes_ask_dollars": "0.44",
                     "no_bid_dollars": "0.56", "no_ask_dollars": "0.60"}}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A temp database holding one old row, and a fake client serving `world.pages`."""
    db_path = str(tmp_path / "t.db")

    class World:
        pages = {None: {"market_positions": [], "cursor": ""}}
        markets = {}
        closed = 0

    class Db(DatabaseManager):
        def __init__(self):
            super().__init__(db_path=db_path)

    class Fake:
        async def get_positions(self, cursor=None, **_):
            reply = World.pages[cursor]
            if isinstance(reply, Exception):
                raise reply
            return reply

        async def get_market(self, ticker):
            reply = World.markets.get(ticker, MARKET)
            if isinstance(reply, Exception):
                raise reply
            return reply

        async def close(self):
            World.closed += 1

    monkeypatch.setattr(sp, "KalshiClient", Fake)
    monkeypatch.setattr(sp, "DatabaseManager", Db)
    World.fake_client, World.fake_db = Fake, Db
    World.db_path = db_path
    return World


async def _seed(path):
    db = DatabaseManager(db_path=path)
    await db.initialize()
    con = sqlite3.connect(path)
    con.execute("INSERT INTO positions (market_id, side, entry_price, quantity, timestamp, status, "
                "live, stop_loss_price) VALUES ('OLD', 'YES', 0.33, 7, '2026-01-01', 'open', 1, 0.2)")
    con.execute("INSERT INTO markets (market_id, title, yes_price, no_price, volume, expiration_ts, "
                "category, status, last_updated, has_position) VALUES "
                "('NEW1', 't', 0.5, 0.5, 1, 1, 'c', 'active', '2026-01-01', 0)")
    con.commit()
    con.close()


def _rows(path):
    con = sqlite3.connect(path)
    try:
        return con.execute("SELECT market_id, side, quantity FROM positions ORDER BY market_id").fetchall()
    finally:
        con.close()


OLD_ONLY = [("OLD", "YES", 7)]


async def test_sync_replaces_rows_with_every_page(world):
    await _seed(world.db_path)
    world.pages = {None: {"market_positions": [_row("NEW1")], "cursor": "next"},
                   "next": {"market_positions": [_row("NEW2", "-3.00"), _row("FLAT", "0")], "cursor": ""}}
    assert await sp.sync_positions_to_database() is True
    assert _rows(world.db_path) == [("NEW1", "YES", 5), ("NEW2", "NO", 3)]
    con = sqlite3.connect(world.db_path)
    assert con.execute("SELECT has_position FROM markets WHERE market_id='NEW1'").fetchone() == (1,)
    con.close()
    assert world.closed == 1


@pytest.mark.parametrize("second_page", [ConnectionError("down"), {}, {"market_positions": None}])
async def test_a_bad_later_page_deletes_nothing(world, second_page):
    await _seed(world.db_path)
    world.pages = {None: {"market_positions": [_row("NEW1")], "cursor": "next"}, "next": second_page}
    assert await sp.sync_positions_to_database() is False
    assert _rows(world.db_path) == OLD_ONLY


@pytest.mark.parametrize("reply", [{}, None, [], {"market_positions": None}, {"market_positions": "x"}])
async def test_an_unreadable_first_reply_deletes_nothing(world, reply):
    await _seed(world.db_path)
    world.pages = {None: reply}
    assert await sp.sync_positions_to_database() is False
    assert _rows(world.db_path) == OLD_ONLY


@pytest.mark.parametrize("market", [ConnectionError("down"), {}, None])
async def test_a_failed_market_read_deletes_nothing(world, market):
    await _seed(world.db_path)
    world.pages = {None: {"market_positions": [_row("NEW1"), _row("NEW2")], "cursor": ""}}
    world.markets = {"NEW2": market}
    assert await sp.sync_positions_to_database() is False
    assert _rows(world.db_path) == OLD_ONLY


@pytest.mark.parametrize("row", [{"position_fp": "5.00"}, {"ticker": "X", "position_fp": "abc"},
                                 {"ticker": "X", "position_fp": "inf"},
                                 {"ticker": "X", "position_fp": "-inf"},
                                 {"ticker": "X", "position_fp": "0.00", "position": 5},
                                 {"ticker": "X", "position_fp": "nan"}])
async def test_an_unreadable_row_deletes_nothing(world, row):
    await _seed(world.db_path)
    world.pages = {None: {"market_positions": [_row("NEW1"), row], "cursor": ""}}
    assert await sp.sync_positions_to_database() is False
    assert _rows(world.db_path) == OLD_ONLY


def _quotes(yes_bid="0.40", yes_ask="0.44", no_bid="0.56", no_ask="0.60"):
    return {"market": {"yes_bid_dollars": yes_bid, "yes_ask_dollars": yes_ask,
                       "no_bid_dollars": no_bid, "no_ask_dollars": no_ask}}


@pytest.mark.parametrize("fp,market", [
    ("5.00", _quotes(yes_bid="0")),
    ("5.00", _quotes(yes_ask="0")),
    ("5.00", _quotes(yes_bid="0", yes_ask="0")),
    ("5.00", _quotes(yes_bid="1.00", yes_ask="1.00")),
    ("5.00", _quotes(yes_bid="nan")),
    ("5.00", {"market": {}}),
    ("-5.00", _quotes(no_bid="0")),
    ("-5.00", _quotes(no_ask="0")),
])
async def test_a_market_without_a_two_sided_quote_on_the_held_side_deletes_nothing(world, fp, market):
    await _seed(world.db_path)
    world.pages = {None: {"market_positions": [_row("NEW1", fp)], "cursor": ""}}
    world.markets = {"NEW1": market}
    assert await sp.sync_positions_to_database() is False
    assert _rows(world.db_path) == OLD_ONLY


async def test_the_quote_check_reads_only_the_held_side(world):
    await _seed(world.db_path)
    world.pages = {None: {"market_positions": [_row("NEW1", "5.00")], "cursor": ""}}
    world.markets = {"NEW1": _quotes(no_bid="0", no_ask="0")}
    assert await sp.sync_positions_to_database() is True
    assert _rows(world.db_path) == [("NEW1", "YES", 5)]


async def test_a_failed_insert_rolls_the_delete_back(world):
    await _seed(world.db_path)
    con = sqlite3.connect(world.db_path)
    con.execute("CREATE TRIGGER boom BEFORE INSERT ON positions WHEN NEW.market_id = 'NEW2' "
                "BEGIN SELECT RAISE(ABORT, 'boom'); END")
    con.commit()
    con.close()
    world.pages = {None: {"market_positions": [_row("NEW1"), _row("NEW2")], "cursor": ""}}
    assert await sp.sync_positions_to_database() is False
    assert _rows(world.db_path) == OLD_ONLY


async def test_an_empty_list_really_does_clear_the_table(world):
    await _seed(world.db_path)
    assert await sp.sync_positions_to_database() is True
    assert _rows(world.db_path) == []


async def test_verify_counts_every_page(world, capsys):
    await _seed(world.db_path)
    world.pages = {None: {"market_positions": [_row("NEW1")], "cursor": "next"},
                   "next": {"market_positions": [_row("NEW2")], "cursor": ""}}
    await sp.sync_positions_to_database()
    capsys.readouterr()
    await sp.verify_sync()
    out = capsys.readouterr().out
    assert "Kalshi active positions: 2" in out
    assert "counts match" in out


async def test_main_reports_failure(world):
    await _seed(world.db_path)
    world.pages = {None: {}}
    assert await sp.main() is False
    world.pages = {None: {"market_positions": [], "cursor": ""}}
    assert await sp.main() is True


@pytest.mark.parametrize("reply,code", [({}, 1), ({"market_positions": [], "cursor": ""}, 0)])
def test_the_script_exit_code_follows_the_sync(world, monkeypatch, reply, code):
    asyncio.run(_seed(world.db_path))
    world.pages = {None: reply}
    monkeypatch.setattr("kalshi_toolbox.clients.kalshi_client.KalshiClient", world.fake_client)
    monkeypatch.setattr("kalshi_toolbox.utils.database.DatabaseManager", world.fake_db)
    script = Path(sp.__file__)
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(script), run_name="__main__")
    assert e.value.code == code


@pytest.mark.parametrize("row", [
    {"ticker": "B"}, _row("B", None), _row("B", ""), _row("B", False), _row("B", True),
    _row("B", []), _row("B", 0), _row("B", " "), _row("B", "1e-9999"),
    _row("B", "1.001"), _row(" ", "1.00"), _row(" B", "1.00"), _row([], "0.00"),
    _row("NEW1", "0.00"), _row("NEW1", "-1.00"), _row("NEW1", "5.00"),
])
async def test_bad_later_row_never_replaces_an_existing_stop(world, row):
    await _seed(world.db_path)
    world.pages = {None: {"market_positions": [_row("NEW1")], "cursor": "p"},
                   "p": {"market_positions": [row], "cursor": ""}}
    assert await sp.sync_positions_to_database() is False
    assert _rows(world.db_path) == OLD_ONLY
    with sqlite3.connect(world.db_path) as db:
        assert db.execute("SELECT stop_loss_price FROM positions").fetchall() == [(0.2,)]


@pytest.mark.parametrize("change", [
    {}, {"cursor": None}, {"cursor": False}, {"cursor": 0}, {"cursor": "  "},
    {"cursor": "", "error": "omit-this"}, {"cursor": "", "errors": ["omit-this"]},
    {"cursor": "", "status_code": 503}, {"cursor": "", "success": False},
])
async def test_only_a_complete_successful_response_can_clear_positions(world, change, capsys):
    await _seed(world.db_path)
    world.pages = {None: {"market_positions": [], **change}}
    assert await sp.sync_positions_to_database() is False
    assert _rows(world.db_path) == OLD_ONLY
    output = capsys.readouterr()
    assert "omit-this" not in output.out + output.err


@pytest.mark.parametrize("row", [_row("NEW", "7.00"), _row("OLD", "-7.00"),
                                  _row("OLD", "7.01"), {"ticker": "OLD"}])
async def test_same_row_count_does_not_prove_reconciliation(world, row, capsys):
    await _seed(world.db_path)
    world.pages = {None: {"market_positions": [row], "cursor": ""}}
    assert await sp.verify_sync() is False
    assert "Sync successful" not in capsys.readouterr().out
    assert _rows(world.db_path) == OLD_ONLY


async def test_verification_accepts_matching_fractional_signed_contracts(world):
    await _seed(world.db_path)
    world.pages = {None: {"market_positions": [_row("NEW", "-0.05")], "cursor": ""}}
    assert await sp.sync_positions_to_database() is True
    assert await sp.verify_sync() is True


async def test_failed_verification_reports_already_written_rows(world, monkeypatch, capsys):
    await _seed(world.db_path)
    world.pages = {None: {"market_positions": [_row("NEW")], "cursor": ""}}

    async def failed():
        return False

    monkeypatch.setattr(sp, "verify_sync", failed)
    assert await sp.main() is False
    assert _rows(world.db_path) == [("NEW", "YES", 5)]
    output = capsys.readouterr().out
    assert "already replaced" in output and "no database rows changed" not in output


@pytest.mark.parametrize("market", [
    {"market": {**MARKET["market"], "ticker": "OTHER"}},
    _quotes(yes_bid="0.7", yes_ask="0.4"), _quotes(yes_ask="1.2"),
])
async def test_mismatched_or_crossed_quote_cannot_replace_history(world, market):
    await _seed(world.db_path)
    world.pages = {None: {"market_positions": [_row("NEW1")], "cursor": ""}}
    world.markets = {"NEW1": market}
    assert await sp.sync_positions_to_database() is False
    assert _rows(world.db_path) == OLD_ONLY


@pytest.mark.parametrize("state", ["pending", "review", "partial", "filled", "saved_exit"])
async def test_sync_cannot_erase_an_unresolved_request_or_verified_inventory(world, state):
    await _seed(world.db_path)
    with sqlite3.connect(world.db_path) as con:
        if state == "saved_exit":
            con.execute("UPDATE positions SET exit_order_id='fixture-exit'")
        else:
            con.execute("""
                INSERT INTO entry_receipts (
                    position_id, client_order_id, market_id, side, requested_count, limit_cents, state
                ) SELECT id, 'fixture', market_id, side, quantity, 33, ? FROM positions
            """, (state,))
    assert await sp.sync_positions_to_database() is False
    assert _rows(world.db_path) == OLD_ONLY


async def test_sync_output_omits_position_details(world, capsys):
    await _seed(world.db_path)
    world.pages = {None: {"market_positions": [_row("FICTIONAL-HOLDING")], "cursor": ""}}
    assert await sp.sync_positions_to_database()
    captured = capsys.readouterr()
    assert "FICTIONAL-HOLDING" not in captured.out + captured.err
    assert "$" not in captured.out

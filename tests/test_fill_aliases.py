"""Current and archived portfolio fills use two names for one execution ID."""

import sqlite3
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import pytest

from kalshi_toolbox.agent.attribution import review_sources
from kalshi_toolbox.agent.fill_review import review_orders
from kalshi_toolbox.agent.receipt_check import receipt_findings
from tests.test_attribution import DECISION, FILL
from tests.test_exit_recovery import assert_held, fill, pending, read, review
from tests.test_fill_audit import check, evidence
from tests.test_fill_terms import case
from tests.test_request_terms import acknowledged


@pytest.mark.parametrize("side", [None, [], {}, 0, "ask"])
def test_an_invalid_book_side_cannot_hide_behind_a_valid_outcome(side):
    with pytest.raises(ValueError):
        review_sources([dict(FILL, book_side=side)], [DECISION], [])


@pytest.mark.parametrize("manual", [True, False])
def test_even_one_contradictory_fill_is_not_an_owned_order(manual):
    legs = [dict(FILL, trade_id="other-private-id")]
    journal, device = ([], [dict(order_id=FILL["order_id"])]) if manual else ([DECISION], [])
    before = deepcopy(legs)
    with pytest.raises(ValueError) as exc:
        review_sources(legs, journal, device, totals=True)
    assert "private" not in str(exc.value).lower() and legs == before
    legs[0]["trade_id"] = legs[0]["fill_id"]
    assert not review_sources(legs, journal, device, totals=True)["review_required"]


@pytest.mark.parametrize("index", [1, 2, 3])
def test_the_statement_cannot_accept_a_conflicting_legacy_id(index):
    pages = evidence()
    row = pages[index]["response"]["fills"][1 if index == 1 else 0]
    row["trade_id"] = "different"
    check(pages, "execution")
    row["trade_id"] = row["fill_id"]
    check(pages)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("outside", [False, True])
def test_a_conflicting_alias_on_another_order_can_dispute_a_known_fill(outside, reverse):
    rec, receipt, parts = case()
    ack = acknowledged(rec)
    if outside:
        parts.append(dict(parts[0], order_id="other", client_order_id="other", fill_id="extra"))
    else:
        parts[0]["trade_id"] = "extra"
    if reverse:
        parts.reverse()
    before = deepcopy(parts)
    rows, changes, skipped = review_orders([ack], parts, set(), [receipt])
    assert rows == [ack] and not changes and len(skipped) == 1
    assert before == parts


def test_an_unrelated_conflict_does_not_prevent_an_independent_match():
    rec, receipt, parts = case()
    parts.append(
        dict(parts[0], order_id="other", client_order_id="other", fill_id="x", trade_id="y")
    )
    _, changes, skipped = review_orders([acknowledged(rec)], parts, set(), [receipt])
    assert len(changes) == 1 and not skipped


@pytest.mark.parametrize("issue", ["current", "archive", "other-order", "precision", "separator"])
async def test_recovery_preserves_the_claim_until_the_source_agrees(tmp_path, issue):
    db, held, src = await pending(tmp_path)
    row = src.pages["portfolio/fills"][0][0]
    original = deepcopy(src.pages)
    if issue == "archive":
        src.pages["portfolio/fills"] = [[]]
        src.pages["historical/fills"] = [[row]]
    if issue in ("current", "archive"):
        row["trade_id"] = "another-id"
    elif issue == "other-order":
        src.pages["historical/fills"] = [
            [fill("other", 1, order_id="unrelated", trade_id=row["fill_id"])]
        ]
    else:
        stamp = datetime.fromisoformat(row["created_time"]).isoformat(timespec="microseconds")
        if issue == "precision":
            row["created_time"] = stamp.replace("+00:00", "1Z")
        else:
            row["created_time"] = stamp.replace("T", "!")
    await assert_held(db, held, src)
    assert read(db, "SELECT * FROM exit_fills") == []
    [held] = await db.get_open_live_positions()
    src.pages = original
    assert await review(db, held, src) == "closed"
    assert len(await db.get_all_trade_logs()) == 1
    assert receipt_findings(Path(db.db_path)) == {}


async def test_legacy_receipts_with_different_ids_are_reviewed_without_repair(tmp_path):
    db, held, src = await pending(tmp_path)
    assert await review(db, held, src) == "closed"
    with sqlite3.connect(db.db_path) as conn:
        conn.execute("UPDATE exit_receipts SET fill_evidence='legacy'")
        conn.execute("UPDATE exit_fills SET trade_id='old-alias'")
    path = Path(db.db_path)
    before = path.read_bytes()
    assert receipt_findings(path) == {"exits": "exit_fills"}
    assert path.read_bytes() == before

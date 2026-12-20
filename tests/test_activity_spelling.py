"""A sequence of individually balanced months must still have consistent market labels."""

import json

import pytest

from kalshi_toolbox.agent import activity
from kalshi_toolbox.agent.equity import ReviewError
from tests.test_activity_months import quarter, same_balance
from tests.test_activity_replay import checkpoint, encode, holding, tape
from tests.test_month_receipts import _args, _copies, _snapshot
from tests.test_months_command import run


def test_case_variant_of_a_second_trade_is_reported_on_the_first_bad_line():
    source = encode(tape()).replace('"BLUE"', '"red"')
    with pytest.raises(ReviewError) as exc:
        activity.review_jsonl(source)
    assert (exc.value.code, exc.value.row) == ("market_spelling", 4)


def test_two_names_in_the_opening_inventory_cannot_inflate_first_mark():
    positions = {"A": holding("1", "0.4"), "a": holding("1", "0.4")}
    source = encode([checkpoint(h, "10", positions) for h in (0, 12, 24)])
    with pytest.raises(ReviewError) as exc:
        activity.review_jsonl(source)
    assert (exc.value.code, exc.value.row) == ("market_spelling", 1)


def test_opening_positions_and_activities_share_the_same_spelling_check():
    from tests.test_activity_replay import fill

    first = {"A": holding("1", "0.40")}
    second = {**first, "a": holding("1", "0.50")}
    rows = [
        checkpoint(0, "10", first),
        fill(1, "f", "o", "a", "bid", "1", "0.5"),
        checkpoint(12, "9.5", second, 1),
        checkpoint(24, "9.5", second),
    ]
    with pytest.raises(ReviewError) as exc:
        activity.review_jsonl(encode(rows))
    assert (exc.value.code, exc.value.row) == ("market_spelling", 2)


def test_quiet_month_cannot_reset_the_name_of_a_settled_market(tmp_path):
    same_balance(tmp_path, "clean")
    last = tmp_path / "2028-03.jsonl"
    last.write_text(last.read_text().replace('"B"', '"a"'))
    assert activity.review_file(last, month="2028-03", previous=tmp_path / "2028-02.jsonl")
    with pytest.raises(ReviewError) as exc:
        quarter(tmp_path)
    assert exc.value.code == "market_spelling"


@pytest.mark.parametrize("totals", [True, False])
def test_matching_fill_pages_do_not_clear_a_market_alias_between_months(tmp_path, totals):
    ledger, pages = _copies(tmp_path)
    for location in (ledger, pages):
        march = location / "2032-03.jsonl"
        march.write_text(march.read_text().replace('"BETA"', '"alpha"'))
    before = _snapshot(tmp_path)
    options = ["--json", *(["--local-totals"] if totals else [])]
    result = run(tmp_path, *_args(ledger, pages), *options)
    assert _snapshot(tmp_path) == before
    assert result.returncode == 2 and not result.stderr
    withheld = json.loads(result.stdout)
    assert set(withheld) == {"reason", "note", "status"}
    assert withheld["status"] == "withheld" and withheld["reason"] == "market_spelling"
    assert not any(s in result.stdout.lower() for s in ("alpha", "2032", "private-marker"))


def test_market_spelling_check_leaves_order_and_fill_ids_opaque():
    rows = tape()
    rows[2]["order_id"] = rows[1]["order_id"].upper()
    rows[2]["id"] = rows[1]["id"].upper()
    assert activity.review_jsonl(encode(rows)) == activity.review_jsonl(encode(tape()))

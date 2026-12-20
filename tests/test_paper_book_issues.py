"""Distinguish a missing quote from malformed input and a trade decision."""

from dataclasses import replace
from datetime import timedelta
import json

import pytest

from kalshi_toolbox.paper import records
from kalshi_toolbox.paper.holdout import check_holdout
from kalshi_toolbox.paper.study import evaluate
from kalshi_toolbox.workbench import Rule
from tests.test_paper_cli import BOOK, file, invoke

BIDS = [["0.41", "2"]]
UNUSABLE = [
    ([], [], "empty_book", "both bid ladders empty"),
    ([], BIDS, "missing_yes_bids", "missing YES bids"),
    (BIDS, [], "missing_no_bids", "missing NO bids"),
    (BIDS, [["0.0099", "4"]], "ask_above_99c", "ask above 99¢"),
]
YES = Rule("yes")


def raw(yes, no):
    return {**BOOK, "orderbook_fp": {"yes_dollars": yes, "no_dollars": no}}


@pytest.mark.parametrize("yes,no,code,label", UNUSABLE)
def test_cli_explains_the_skip_without_echoing_tickers(tmp_path, yes, no, code, label):
    path = file(tmp_path, raw(yes, no))
    out = invoke("--books", path, "--json")
    assert out["summary"]["reasons"] == {"unavailable": 1}
    assert out["summary"]["book_issues"] == {code: 1}
    assert BOOK["ticker"] not in json.dumps(out)
    plain = invoke("--books", path)
    assert label in plain and BOOK["ticker"] not in plain
    detail = invoke("--books", path, "--decisions", "--json")["rows"][0]
    assert detail["book_issue"] == code and detail["reason"] == "unavailable"
    assert detail["filled"] == detail["fee_cents"] == 0


def test_issue_is_independent_of_an_already_held_decision():
    earlier = records.snapshot(BOOK)
    later = replace(records.snapshot(raw([], BIDS)), at=earlier.at + timedelta(seconds=1))
    result = evaluate([earlier, later], rule=YES)
    assert result.summary["reasons"] == {"filled": 1, "already_held": 1}
    assert result.summary["book_issues"] == {"missing_yes_bids": 1}
    assert result.rows[1]["book_issue"] == "missing_yes_bids"
    assert result.summary["net_cents"] is None


def test_each_window_and_each_strategy_counts_only_its_input_books():
    first = records.snapshot(raw([], []))
    books = [
        replace(records.snapshot(raw(yes, no)), at=first.at+timedelta(seconds=i),
                ticker=f"T-{i}", event=f"E-{i}")
        for i, (yes, no, _, _) in enumerate(UNUSABLE)
    ]
    result = check_holdout(books, rule=YES, other=Rule("no"), percent=50)
    for key in ("summary", "comparison"):
        assert result["earlier"][key]["book_issues"] == {"empty_book": 1, "missing_yes_bids": 1}
        for window in [result["holdout"], *result["stress"]]:
            assert window[key]["book_issues"] == {"missing_no_bids": 1, "ask_above_99c": 1}
            assert window[key]["reasons"] == {"unavailable": 2}


def test_programmatic_missing_book_has_a_safe_fallback():
    item = replace(records.snapshot(BOOK), book=None)
    result = evaluate([item], rule=YES)
    assert result.summary["book_issues"] == {"unspecified": 1}
    assert result.rows[0]["book_issue"] == "unspecified"


def test_a_quote_with_fractional_depth_can_be_a_valid_but_unfilled_book():
    item = records.snapshot(raw(BIDS, [["0.55", "0.50"]]))
    result = evaluate([item], rule=YES)
    assert not result.summary.get("book_issues")
    assert result.summary["reasons"] == {"empty": 1}


def test_only_known_labels_on_missing_books_and_no_user_text_in_aggregates():
    missing = records.snapshot(raw([], []))
    with pytest.raises(ValueError):
        replace(missing, book_issue="private note")
    with pytest.raises(ValueError):
        replace(records.snapshot(BOOK), book_issue="empty_book")


@pytest.mark.parametrize("no", [None, [["bad", "1"]], [["0.53", "0"]]])
def test_missing_bids_do_not_hide_corrupt_opposite_data(no):
    with pytest.raises(ValueError):
        records.snapshot(raw([], no))

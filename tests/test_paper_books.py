"""Fixed-point public order books -> whole-contract simulation, no account."""

import pytest

from kalshi_toolbox.paper.books import Unavailable, read_book
from kalshi_toolbox.workbench import Quote, Rule, decide


def book(yes=None, no=None):
    return {
        "orderbook_fp": {
            "yes_dollars": [["0.20", "100.00"], ["0.4200", "8.80"]] if yes is None else yes,
            "no_dollars": [["0.4000", "90.00"], ["0.5595", "3.95"]] if no is None else no,
        }
    }


def test_convert_only_best_opposing_bid_and_show_rounding():
    top = read_book(book())
    assert (top.yes_ticks, top.no_ticks) == (4405, 5800)
    assert (top.yes_hundredths, top.no_hundredths) == (395, 880)
    assert top.quote == Quote(45, 58, 3, 8)
    assert top.adjusted
    assert decide(top.quote, Rule("yes", limit=44)).reason == "limit"
    assert decide(top.quote, Rule("yes", limit=45, size=10)).filled == 3
    assert decide(top.quote, Rule("no", size=20)).filled == 8


def test_dust_does_not_turn_into_a_whole_contract_or_use_a_deeper_level():
    top = read_book(book(no=[["0.5000", "10.00"], ["0.5500", "0.99"]]))
    assert top.quote.yes_depth == 0
    assert decide(top.quote, Rule("yes")).reason == "empty"


def test_whole_unit_books_preserve_prices_and_sizes():
    top = read_book(book(yes=[["0.33", "19"]], no=[["0.5900", "5.00"]]))
    assert not top.adjusted
    assert top.quote == Quote(41, 67, 5, 19)


@pytest.mark.parametrize("raw", [book(no=[]), book(yes=[]), book(no=[["0.0001", "5.00"]])])
def test_missing_or_unrepresentable_book_is_unavailable(raw):
    with pytest.raises(Unavailable):
        read_book(raw)


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"orderbook": {"yes": [[45, 8]]}},
        {"orderbook_fp": None},
        book(no=False),
        book(yes=[["0.33", "1"], ["0.31", "1"]]),
        book(yes=[["0.33", "1"], ["0.3300", "2"]]),
        book(yes=[["0.50", "5"]]),
        book(no=[["0.5800", "4"]]),
        book(no=[["0.55"]]),
        book(yes=[[0.4, "1"]]),
        book(no=[["0.40", 2]]),
        book(yes=[["0.20001", "1"]]),
        book(yes=[[".11", "1"]]),
        book(no=[["0.3", "1.001"]]),
        book(no=[["0.3", "1e2"]]),
        book(yes=[["0", "2"]]),
        book(yes=[["1.00", "1"]]),
        book(no=[["0.51", "0.00"]]),
        book(no=[["0.57", "-1"]]),
        book(no=[["0.45", "1\n"]]),
    ],
)
def test_invalid_book_cannot_become_an_order(raw):
    with pytest.raises(ValueError):
        read_book(raw)

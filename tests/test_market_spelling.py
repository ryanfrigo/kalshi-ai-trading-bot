"""An adapter changing a symbol's case must not hide exposure. All requests are fakes."""

import pytest

import kalshi_toolbox.mcp_server as server
from kalshi_toolbox.agent.toolbelt import _normalize_ticker
from kalshi_toolbox.utils.exposure import matches_market, position_for, review_resting
from tests import test_guarded_portfolio as sample
from tests import test_position_book as book

ex = sample.ex


@pytest.mark.parametrize(
    "where", ["holding", "order", "other_holding", "other_order", "cross", "event"]
)
async def test_ambiguous_label_blocks_entry_before_writing_an_intent(ex, where):
    sample.populate(ex)
    if where == "holding":
        ex.positions["t-a"] = "1.00"
    elif where == "order":
        ex.resting[0]["ticker"] = "t-A"
    elif where == "other_holding":
        ex.positions["Sibling"] = "0.25"
    elif where == "cross":
        ex.resting[0]["ticker"] = "companion"
    elif where == "other_order":
        ex.resting.append(
            sample.resting(ticker="sibling", order_id="another", client_order_id="next")
        )
    else:
        ex.event_positions.append({"event_ticker": "Other"})
    result = await sample.ask()
    assert not result["ok"] and result["reason"] == "exposure_unreadable"
    assert ex.gets_only() and not ex.posts and not sample.fixtures._journal_lines()


@pytest.mark.parametrize("where", ["holding", "order", "cross"])
async def test_close_does_not_ignore_a_resting_sale_or_duplicate_holding(ex, where):
    ex.positions["T-A"] = "1.00"
    if where == "holding":
        ex.positions["t-a"] = "-1.00"
    elif where == "cross":
        ex.positions["Sibling"] = "0.25"
        ex.resting.append(sample.resting())
    else:
        ex.resting.append(sample.resting(ticker="t-A"))
    result = await server.close(ticker="T-A", confirm=True)
    reason = "position_unreadable" if where == "holding" else "sellable_unreadable"
    assert not result["ok"] and result["reason"] == reason
    assert ex.gets_only() and not ex.posts and not sample.fixtures._journal_lines()


@pytest.mark.parametrize("name", ["Stra\u00dfe", "f\u0131le", "k\u017f-a", "T-\ufb00"])
def test_non_ascii_input_cannot_turn_into_an_ascii_order_path(name):
    assert name.upper().isascii()
    assert _normalize_ticker(name) is None
    assert _normalize_ticker(" t-a ") == "T-A"


def test_a_case_difference_neither_assigns_a_position_nor_makes_it_disappear():
    row = {"ticker": "Demo-1"}
    assert position_for([row], "Demo-1") == row
    assert position_for([row], "DEMO-10") is None
    with pytest.raises(ValueError):
        position_for([row], "DEMO-1")
    with pytest.raises(ValueError):
        matches_market(row, "demo-1")


@pytest.mark.parametrize("source", ["market", "event"])
@pytest.mark.parametrize("read", [book.checked_portfolio_cents, book.portfolio_status])
async def test_case_variant_of_earlier_page_is_never_counted_as_another_position(read, source):
    first, last = book.reply(cursor="next"), book.reply("B")
    if source == "market":
        last["market_positions"][0]["ticker"] = "a-1"
    else:
        last["event_positions"][0]["event_ticker"] = "a"
    with pytest.raises(ValueError):
        await read(book.account(first, last))


async def test_variant_in_a_later_order_page_cannot_overwrite_the_first():
    class Orders:
        async def get_orders(self, **kwargs):
            if kwargs.get("cursor") == "next":
                return {
                    "cursor": "",
                    "orders": [
                        sample.resting(ticker="sibling", order_id="last", client_order_id="b")
                    ],
                }
            return {"cursor": "next", "orders": [sample.resting()]}

    with pytest.raises(ValueError, match="Inconsistent market spelling"):
        await review_resting(Orders(), "OTHER")


async def test_order_and_request_ids_stay_exact_even_when_only_case_differs():
    class Orders:
        async def get_orders(self, **kwargs):
            return {
                "cursor": "",
                "orders": [
                    sample.resting(order_id="Order", client_order_id="Intent"),
                    sample.resting(order_id="order", client_order_id="intent"),
                ],
            }

    rows, _ = await review_resting(Orders(), "SIBLING")
    assert [r["order_id"] for r in rows] == ["Order", "order"]

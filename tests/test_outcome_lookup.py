"""Only an unambiguous set of market pages may supply payouts to a replay."""

import pytest

from kalshi_toolbox.data.outcomes import HISTORICAL_PATH, LIVE_PATH, fetch_outcomes
from kalshi_toolbox.utils.pagination import MAX_PAGES, PageLimitReached, PaginationError


class Pages:
    def __init__(self, *responses):
        self.remaining = list(responses)
        self.calls = []

    async def _make_authenticated_request(self, method, path, params):
        assert method == "GET"
        self.calls.append((path, dict(params)))
        return self.remaining.pop(0)


def page(*rows, cursor=""):
    return {"markets": list(rows), "cursor": cursor}


def paid(ticker="A", **extra):
    return {
        "ticker": ticker,
        "status": "finalized",
        "result": "yes",
        "settlement_ts": "2030-01-06T00:00:00Z",
        **extra,
    }


@pytest.mark.parametrize(
    "status", ["initialized", "active", "inactive", "closed", "determined", "disputed", "amended"]
)
async def test_archive_cannot_override_an_unsettled_result(status):
    client = Pages(page(paid(status=status)), page(paid()))
    assert await fetch_outcomes(client, ["A"]) == {}
    assert len(client.calls) == 1


async def test_archive_cannot_replace_a_void_with_a_winner():
    client = Pages(page(paid(result="void")), page(paid()))
    assert await fetch_outcomes(client, ["A"]) == {}
    assert len(client.calls) == 1


async def test_only_missing_markets_go_to_archive_and_every_page_counts():
    client = Pages(
        page(paid("C"), paid("WAIT", status="disputed")),
        page(paid("A"), cursor="next/1="),
        page(cursor="next+2"),
        page(paid("B", result="no")),
    )
    found = await fetch_outcomes(client, ["WAIT", "C", "A", "A", "B", "X"])
    assert {k: v["yes_value"] for k, v in found.items()} == {"A": 1.0, "B": 0.0, "C": 1.0}
    assert [p for p, _ in client.calls] == [LIVE_PATH, *[HISTORICAL_PATH] * 3]
    assert [args["tickers"] for _, args in client.calls] == ["A,B,C,WAIT,X", *["A,B,X"] * 3]
    assert [args.get("cursor") for _, args in client.calls] == [None, None, "next/1=", "next+2"]


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"markets": []},
        {"markets": None, "cursor": ""},
        {"markets": {}, "cursor": ""},
        {**page(paid()), "error": "hidden"},
        page(paid(), cursor=None),
        page(paid(), cursor=0),
        page(paid(), cursor="bad cursor"),
        page(paid(), cursor="\x00"),
        page(None),
        page({}),
        page({"ticker": "A"}),
        page(paid("OFF-LIST")),
        page(paid(ticker=42)),
        page(paid(market_ticker="OTHER")),
        page(paid(status="not-a-status")),
        page(paid(settlement_value_dollars="0.00")),
        page(paid(result="maybe")),
        page(paid(result="void", settlement_value=100)),
        page(paid(result="void", settlement_value_dollars="1.0")),
        page(paid(result="void", yes_value=0)),
        page(paid(), paid(status="active")),
        page(paid(), paid()),
    ],
)
@pytest.mark.parametrize("archived", [False, True])
async def test_incomplete_evidence_aborts_the_whole_lookup(bad, archived):
    client = Pages(*([page()] if archived else []), bad, page(paid()))
    with pytest.raises((ValueError, PaginationError)) as error:
        await fetch_outcomes(client, ["A"])
    assert len(client.calls) == 1 + int(archived)
    assert "hidden" not in str(error.value)


async def test_unpaged_current_markets_cannot_indicate_partial_result():
    client = Pages(page(paid(), cursor="next"))
    with pytest.raises((ValueError, PaginationError)):
        await fetch_outcomes(client, ["A"])


@pytest.mark.parametrize(
    "second",
    [page(cursor="next"), page(paid()), page(paid(result="no")), page(paid("B"), cursor=None)],
)
async def test_read_through_last_archive_page_even_when_every_payout_was_found(second):
    client = Pages(page(), page(paid(), cursor="next"), second)
    with pytest.raises((ValueError, PaginationError)):
        await fetch_outcomes(client, ["A"])
    assert len(client.calls) == 3


@pytest.mark.parametrize(
    "tickers", ["ABC", ["A,B"], [""], ["  "], ["A", True], ["A", None], ["A\nB"]]
)
async def test_invalid_ticker_rejected_before_any_lookup(tickers):
    client = Pages(page(), page())
    with pytest.raises(ValueError):
        await fetch_outcomes(client, tickers, batch=1)
    assert client.calls == []


@pytest.mark.parametrize("batch", [False, True, 0, -1, 0.5])
async def test_batch_validation_even_for_an_empty_list(batch):
    with pytest.raises(ValueError):
        await fetch_outcomes(Pages(), [], batch=batch)


async def test_archive_budget_aborts_even_after_a_previous_batch_succeeded():
    client = Pages(page(paid()), page(), *(page(cursor=str(i)) for i in range(MAX_PAGES)))
    with pytest.raises(PageLimitReached):
        await fetch_outcomes(client, ["A", "B"], batch=1)
    assert len(client.calls) == MAX_PAGES + 2
    assert client.calls[0][1]["tickers"] == "A"
    assert all(args["tickers"] == "B" for _, args in client.calls[1:])

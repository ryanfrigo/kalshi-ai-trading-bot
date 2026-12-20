"""Account-wide reads must distinguish final empty lists from failed pages."""

import pytest

from kalshi_toolbox.utils.account_pages import fetch_all_pages


@pytest.mark.parametrize("key", ["market_positions", "event_positions", "orders"])
@pytest.mark.parametrize("bad", [
    {}, {"cursor": None}, {"cursor": False}, {"cursor": 0}, {"cursor": " "},
    {"cursor": "next\n"}, {"cursor": []}, {"cursor": "", "error": "omit-this"},
    {"cursor": "", "errors": []}, {"cursor": "", "success": False},
    {"cursor": "", "status_code": 500},
])
async def test_bad_second_page_is_not_the_end_of_a_complete_read(key, bad):
    calls = []

    async def fetch(limit, cursor):
        calls.append(cursor)
        if cursor is None:
            return {key: [{"ticker": "SIM-A"}], "cursor": "next"}
        return {key: [], **bad}

    with pytest.raises(RuntimeError) as error:
        await fetch_all_pages(fetch, key)
    assert calls == [None, "next"]
    assert "omit-this" not in str(error.value)


@pytest.mark.parametrize("bad", [
    False, None, 0, "", {}, [None], ["oops"], [{"error": "omit-this"}],
    [{"success": False}], [{"status_code": 403}],
])
async def test_bad_list_or_row_never_reports_an_empty_account(bad):
    async def fetch(**_):
        return {"orders": bad, "cursor": ""}

    with pytest.raises(RuntimeError) as error:
        await fetch_all_pages(fetch, "orders")
    assert "omit-this" not in str(error.value)


async def test_empty_page_with_cursor_keeps_same_filters_and_a_terminal_page_can_be_full():
    calls = []
    rows = [{"ticker": f"SIM-{i}"} for i in range(201)]

    async def fetch(**opts):
        calls.append(opts)
        if opts["cursor"] is None:
            return {"market_positions": [], "cursor": "opaque+/="}
        return {"market_positions": rows, "cursor": ""}

    filters = {"settlement_status": "unsettled"}
    result = await fetch_all_pages(fetch, "market_positions", **filters)
    assert result == rows
    assert calls == [dict(filters, limit=200, cursor=cursor) for cursor in (None, "opaque+/=")]


@pytest.mark.parametrize("last", [49, 50])
async def test_exact_page_limit_is_allowed_only_with_an_end_marker(last):
    calls = []

    async def fetch(limit, cursor, status):
        assert status == "resting"
        calls.append(cursor)
        next_cursor = str(len(calls)) if len(calls) <= last else ""
        return {"orders": [{"ticker": "SIM"}], "cursor": next_cursor}

    if last == 50:
        with pytest.raises(RuntimeError):
            await fetch_all_pages(fetch, "orders", status="resting")
    else:
        assert len(await fetch_all_pages(fetch, "orders", status="resting")) == 50
    assert len(calls) == 50


async def test_cycle_never_includes_a_cursor_in_diagnostics():
    tokens = iter(["first-omit-this", "second-omit-this", "first-omit-this"])

    async def fetch(**_):
        return {"orders": [], "cursor": next(tokens)}

    with pytest.raises(RuntimeError, match="repeated cursor") as error:
        await fetch_all_pages(fetch, "orders")
    assert "omit-this" not in str(error.value)

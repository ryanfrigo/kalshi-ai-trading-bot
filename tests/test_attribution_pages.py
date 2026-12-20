"""Archive boundaries, overlaps and paging with synthetic GET responses only."""

import json
from copy import deepcopy

import pytest

from kalshi_toolbox.agent import attribution
from kalshi_toolbox.utils.pagination import PaginationError
from tests.test_attribution import CUTOFF, DECISION, NOW, run_cmd
from tests.test_attribution_copies import FULL

EARLY = "2026-06-03T12:00:00.499999Z"
LATE = "2026-06-03T12:00:00.500001Z"
START = "2026-06-01"


class Reader:
    def __init__(self, archive=None, recent=None, *, first=None, last=None):
        self.sources = {
            "historical": archive if archive is not None else [[FULL.copy()]],
            "portfolio": recent if recent is not None else [[FULL.copy()]],
        }
        self.cutoffs = [{"trades_created_ts": CUTOFF, **(v or {})} for v in [first, last]]
        self.calls = []

    async def _make_authenticated_request(self, method, path, params=None):
        assert method == "GET"
        self.calls.append((path, params))
        if path.endswith("/cutoff"):
            return self.cutoffs.pop(0)
        route = path.split("/")[-2]
        assert params["subaccount"] == 0
        offset = int(params.get("cursor", "0"))
        sheets = self.sources[route]
        return {
            "fills": sheets[offset],
            "cursor": str(offset + 1) if offset + 1 < len(sheets) else "",
        }


async def check(reader):
    return await attribution.primary_fills(reader, START, NOW)


@pytest.mark.parametrize("phase", ["first", "last"])
@pytest.mark.parametrize(
    "problem",
    [
        {"success": False},
        {"empty_body": True},
        {"status_code": 500},
        {"error": None},
        {"error": "PRIVATE-FAILURE"},
        {"subaccount": 1},
        {"subaccount_number": False},
        {"exchange_index": 2},
    ],
)
async def test_an_unsuccessful_boundary_cannot_verify_the_archive(phase, problem):
    reader = Reader(**{phase: problem})
    with pytest.raises((ValueError, PaginationError)) as exc:
        await check(reader)
    assert "PRIVATE-FAILURE" not in str(exc.value)
    assert len(reader.calls) == (1 if phase == "first" else 4)


@pytest.mark.parametrize(
    "created,source", [(EARLY, "historical"), (CUTOFF, "portfolio"), (LATE, "portfolio")]
)
@pytest.mark.parametrize("presence", ["required", "both", "wrong"])
async def test_require_correct_source_at_each_side_of_the_exact_cutover(created, source, presence):
    row = dict(FULL, created_time=created)
    archive, current = ([[row]], [[]]) if source == "historical" else ([[]], [[row]])
    if presence == "both":
        archive, current = [[row]], [[row.copy()]]
    elif presence == "wrong":
        archive, current = current, archive
    reader = Reader(archive, current)
    if presence == "wrong":
        with pytest.raises((ValueError, PaginationError)):
            await check(reader)
        return
    rows = await check(reader)
    assert rows == [row] * (2 if presence == "both" else 1)
    report = attribution.review_sources(rows, [DECISION], [], totals=True)
    assert not report["review_required"] and report["orders"] == {"journal_linked": 1}


@pytest.mark.parametrize(
    "change",
    [
        {"trade_id": "another"},
        {"created_time": EARLY},
        {"fee_cost": "0.001251"},
        {"yes_price_dollars": "0.42", "no_price_dollars": "0.59"},
        {"is_taker": False},
        {"order_id": "another"},
        {"ticker": "another"},
        {"count_fp": "0.26"},
        {"client_order_id": "another"},
        {"exchange_index": 2},
        {"outcome_side": "no"},
    ],
)
async def test_overlapping_reports_are_checked_before_releasing_any_rows(change):
    with pytest.raises((ValueError, PaginationError)):
        await check(Reader(recent=[[dict(FULL, **change)]]))


@pytest.mark.parametrize("route", ["historical", "portfolio"])
@pytest.mark.parametrize("same_page", [True, False])
async def test_same_source_repetition_is_not_an_archive_handoff(route, same_page):
    reader = Reader()
    reader.sources[route] = [[FULL, FULL.copy()]] if same_page else [[FULL], [], [FULL.copy()]]
    with pytest.raises((ValueError, PaginationError)):
        await check(reader)


@pytest.mark.parametrize(
    "change",
    [
        {"created_time": None},
        {"created_time": "2026-06-03T12:00:00.5000001Z"},
        {"fill_id": None},
        {"count_fp": "0.0001"},
        {"fee_cost": "private-string"},
        {"error": "private-string"},
        {"order_id": False},
        {"ts": True},
    ],
)
async def test_invalid_rows_do_not_leave_the_collector(change):
    reader = Reader(archive=[[]], recent=[[], [dict(FULL, **change)]])
    with pytest.raises((ValueError, PaginationError)) as error:
        await check(reader)
    assert "private-string" not in str(error.value)


async def test_a_single_response_cannot_exceed_the_request_limit():
    parts = [dict(FULL, fill_id=f"f-{n}", trade_id=f"f-{n}") for n in range(201)]
    reader = Reader(archive=[[]], recent=[parts])
    with pytest.raises((ValueError, PaginationError)):
        await check(reader)


@pytest.mark.parametrize("when", ["next page", "new endpoint", "last cutoff"])
async def test_client_cannot_rewrite_the_first_page_during_a_later_read(when):
    original = dict(FULL, created_time=EARLY)
    before = deepcopy(original)

    class Reused(Reader):
        async def _make_authenticated_request(self, method, path, params=None):
            if (
                when == "next page"
                and params
                and params.get("cursor") == "1"
                or when == "new endpoint"
                and "/portfolio/" in path
                or when == "last cutoff"
                and path.endswith("/cutoff")
                and self.calls
            ):
                original.update(order_id="PRIVATE-CHANGED", fee_cost="0.024")
            return await super()._make_authenticated_request(method, path, params)

    rows = await check(Reused([[original], []], [[]]))
    assert original != before and rows == [before]
    assert attribution.review_sources(rows, [DECISION], [])["observed"] == ["journal_linked"]


def test_account_cli_closes_once_and_exposes_no_private_error_or_partial_totals(
    tmp_path, monkeypatch, capsys
):
    from kalshi_toolbox.clients import kalshi_client

    instances = []

    class Denied(Reader):
        def __init__(self, max_retries):
            assert max_retries == 1
            super().__init__(last={"error": "PRIVATE-FAILURE"})
            self.closed = 0
            instances.append(self)

        async def close(self):
            self.closed += 1

    monkeypatch.setattr(kalshi_client, "KalshiClient", Denied)
    journal = tmp_path / "private-journal"
    journal.write_text(json.dumps(DECISION))
    with pytest.raises(SystemExit, match="1"):
        run_cmd("--account-since", START, "--journal", journal, "--json", "--local-totals")
    out, err = capsys.readouterr()
    assert not err and "private" not in out.lower()
    assert json.loads(out) == {
        "source": "primary",
        "issues": ["account_read"],
        "observed": [],
        "review_required": True,
    }
    assert len(instances) == 1 and instances[0].closed == 1 and not instances[0].cutoffs


@pytest.mark.parametrize("boundary", [EARLY, LATE, None, "2026-06-03T12:00:00.5000001Z"])
async def test_a_changed_or_unreadable_final_boundary_never_releases_either_page(boundary):
    reader = Reader(last={"trades_created_ts": boundary})
    with pytest.raises(ValueError):
        await check(reader)
    assert len(reader.calls) == 4 and not reader.cutoffs


async def test_equivalent_offsets_and_formats_can_describe_the_same_handoff():
    reader = Reader(
        last={"trades_created_ts": "2026-06-03T07:00:00.50-05:00"},
        recent=[[dict(FULL, fee_cost="0.00125", yes_price_dollars="0.42")]],
    )
    rows = await check(reader)
    assert len(rows) == 2
    assert attribution.review_sources(rows, [DECISION], [], totals=True)["orders"] == {
        "journal_linked": 1
    }


async def test_a_fractional_second_cannot_round_the_requested_end_forward():
    now = NOW.replace(year=2525, microsecond=999999)
    reader = Reader()
    await attribution.primary_fills(reader, START, now)
    assert reader.calls[-2][-1]["max_ts"] == int(now.replace(microsecond=0).timestamp()) - 1

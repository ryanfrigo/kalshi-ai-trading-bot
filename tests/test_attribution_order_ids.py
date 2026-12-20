"""Only exchange IDs can support matches in a shared-account source review."""

import json

import pytest

from kalshi_toolbox.agent import attribution
from tests.test_attribution import DECISION, FILL, run_cmd
from tests.test_attribution_pages import EARLY, LATE, Reader, check


@pytest.mark.parametrize("order", ["coid:waiting", "DEMO/3", "fake?key", "X" * 129])
@pytest.mark.parametrize("source", ["fill", "journal", "manual"])
def test_an_invalid_order_id_blocks_even_an_unmatched_claim(order, source):
    fills = [dict(FILL, order_id=order)] if source == "fill" else [FILL]
    journal = [dict(DECISION, order_id=order)] if source == "journal" else []
    manual = [{"order_id": order}] if source == "manual" else []
    with pytest.raises(ValueError, match="invalid exchange order ID"):
        attribution.review_sources(fills, journal, manual, totals=True)


@pytest.mark.parametrize("manual", [False, True])
def test_matching_local_placeholders_cannot_establish_a_source(
    tmp_path, capsys, manual
):
    marker = "coid:waiting"
    fills, ledger = tmp_path / "fills", tmp_path / "journal"
    fills.write_text(json.dumps(dict(FILL, order_id=marker)))
    ledger.write_text(json.dumps(dict(DECISION, order_id=marker)))
    args = ["--fills", fills, "--journal", ledger, "--json", "--local-totals"]
    if manual:
        ledger.write_text(json.dumps(dict(DECISION, order_id="unrelated")))
        owner = tmp_path / "manual"
        owner.write_text(json.dumps({"order_id": marker}))
        args.extend(["--manual-ids", owner])
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(SystemExit, match="1"):
        run_cmd(*args)
    result = capsys.readouterr()
    assert not result.err
    assert json.loads(result.out) == {
        "source": "local",
        "issues": ["input"],
        "observed": [],
        "review_required": True,
    }
    assert before == {p: p.read_bytes() for p in tmp_path.iterdir()}


@pytest.mark.parametrize("side", ["historical", "portfolio"])
async def test_a_placeholder_on_either_fill_endpoint_invalidates_the_read(side):
    reader = Reader()
    entry = reader.sources[side][0][0]
    entry.update(
        order_id="coid:waiting", created_time=EARLY if side == "historical" else LATE
    )
    reader.sources["historical" if side == "portfolio" else "portfolio"] = [[]]
    with pytest.raises(ValueError, match="invalid fill evidence"):
        await check(reader)


def test_a_real_exchange_id_and_separate_opaque_request_stay_distinct():
    ids = {"order_id": "A-1.2:3_4", "client_order_id": "request/example"}
    report = attribution.review_sources(
        [dict(FILL, **ids)], [dict(DECISION, **ids)], []
    )
    assert report["observed"] == ["journal_linked"] and not report["review_required"]
    report = attribution.review_sources(
        [dict(FILL, **ids)], [], [{"order_id": ids["order_id"]}]
    )
    assert report["observed"] == ["manual_confirmed"] and not report["review_required"]

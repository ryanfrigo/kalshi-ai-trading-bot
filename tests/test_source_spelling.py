"""Manual and journal orders can have distinct IDs on a potentially shared market."""

from copy import deepcopy
import json

import pytest

from kalshi_toolbox.agent.attribution import MESSAGES, review_sources
from kalshi_toolbox.agent.checkup import checkup
from tests import test_account_checkup as check
from tests import test_attribution as source

book = check.book


def pair(other="Demo-1"):
    first = dict(source.FILL, ticker="DEMO-1")
    second = dict(first, fill_id="another-fill", ticker=other, **source.MANUAL)
    return [first, second], [dict(source.DECISION, ticker=first["ticker"])], [source.MANUAL]


@pytest.mark.parametrize("reverse", [False, True])
def test_exactly_linked_ids_do_not_prove_that_two_market_spellings_are_independent(reverse):
    fills, journal, manual = pair()
    if reverse:
        fills.reverse()
    before = deepcopy((fills, journal, manual))
    report = review_sources(fills, journal, manual)
    assert (fills, journal, manual) == before
    assert report == {
        "observed": ["journal_linked", "manual_confirmed"],
        "issues": ["market_spelling"],
        "review_required": True,
    }


def test_exact_match_warns_about_mixed_activity_and_different_market_stays_separate():
    assert review_sources(*pair("DEMO-1"))["issues"] == ["mixed"]
    assert review_sources(*pair("DEMO-10"))["issues"] == []


def test_journal_row_outside_the_fill_window_can_raise_a_warning_but_cannot_claim_a_manual_fill():
    fills, journal, manual = pair()
    report = review_sources(fills[1:], journal, manual)
    assert report["observed"] == ["manual_confirmed"]
    assert report["review_required"] and report["issues"] == ["market_spelling"]


def test_an_order_id_case_variant_cannot_claim_the_fill():
    fills, journal, _ = pair()
    order = dict(fills[0], order_id=fills[0]["order_id"].upper())
    report = review_sources([order], journal, [])
    assert report["observed"] == report["issues"] == ["unassigned"]


@pytest.mark.parametrize("structured", [False, True])
def test_cli_warns_without_identifying_either_source(tmp_path, capsys, structured):
    args = []
    before = {}
    for option, rows in zip(("fills", "journal", "manual-ids"), pair(), strict=True):
        path = tmp_path / (option + ".jsonl")
        before[path] = "".join(json.dumps(row) + "\n" for row in rows)
        path.write_text(before[path])
        args.extend(["--" + option, path])
    if structured:
        args.append("--json")
    with pytest.raises(SystemExit) as exc:
        source.run_cmd(*args)
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert not captured.err
    assert not any(word in captured.out.lower() for word in ("demo-1", "private-", "another-fill"))
    if structured:
        assert json.loads(captured.out)["issues"] == ["market_spelling"]
    else:
        assert MESSAGES["market_spelling"] in captured.out
    assert all(p.read_text() == text for p, text in before.items())


@pytest.mark.parametrize("where", ["holding", "resting", "cross"])
async def test_checkup_cannot_treat_case_variants_as_separate_limits(book, where):
    async def positions(**params):
        page = await check.Reads().get_positions(**params)
        if not params.get("cursor") and where == "holding":
            page["market_positions"] = [{"ticker": check.CANARY.lower(), "position_fp": "0.01"}]
        return page

    async def orders(**params):
        page = await check.Reads().get_orders(**params)
        if where == "cross":
            page["orders"][0].update(ticker=check.CANARY.lower(), remaining_count_fp="7.26")
        if where == "resting":
            page["orders"] = [
                dict(page["orders"][0], ticker=label, order_id=order, remaining_count_fp="6.00")
                for label, order in (("OTHER", "X"), ("Other", "Y"))
            ]
        return page

    book.get_positions = positions
    book.get_orders = orders
    issues = await checkup(book, today=check.TODAY)
    expected = "positions" if where == "holding" else "orders"
    assert expected in issues
    assert all(check.CANARY.lower() not in issue.lower() for issue in issues)

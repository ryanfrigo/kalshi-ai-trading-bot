"""A shared order reference cannot erase conflicting execution evidence."""

import json
from copy import deepcopy
from datetime import datetime
from decimal import Context, Inexact, localcontext

import pytest

from kalshi_toolbox.agent.attribution import review_sources
from tests.test_attribution import CUTOFF, DECISION, FILL, run_cmd

SECOND = int(datetime.fromisoformat(CUTOFF).timestamp())
FULL = dict(
    FILL,
    fee_cost="0.001250",
    yes_price_dollars="0.4200",
    trade_id=FILL["fill_id"],
    is_taker=True,
    created_time=CUTOFF,
)


def linked(fills):
    report = review_sources(fills, [DECISION], [], totals=True)
    assert not report["review_required"]
    assert report["orders"] == {"journal_linked": 1}


@pytest.mark.parametrize(
    "change",
    [
        dict(fee_cost="0.001251"),
        dict(yes_price_dollars="0.4201"),
        dict(trade_id="other-trade"),
        dict(is_taker=False),
        dict(created_time="2026-06-03T12:00:00.500001Z"),
        dict(client_order_id="private-request"),
    ],
)
@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("manual", [True, False])
def test_two_copies_of_one_fill_must_agree_before_counting_either_source(change, reverse, manual):
    rows = [FULL.copy(), dict(FULL, **change)]
    if reverse:
        rows.reverse()
    before = deepcopy(rows)
    journal, owner = ([], [{"order_id": FILL["order_id"]}]) if manual else ([DECISION], [])
    with pytest.raises(ValueError) as error:
        review_sources(rows, journal, owner, totals=True)
    assert "private" not in str(error.value).lower() and rows == before


@pytest.mark.parametrize(
    "name", ["fee_cost", "yes_price_dollars", "trade_id", "is_taker", "created_time"]
)
def test_missing_on_only_one_copy_cannot_silently_downgrade_the_other(name):
    partial = FULL.copy()
    del partial[name]
    with pytest.raises(ValueError):
        linked([partial, FULL])


@pytest.mark.parametrize(
    "change",
    [
        dict(error="private-error"),
        dict(empty_body=True),
        dict(success=False),
        dict(status_code=503),
        dict(fee_cost=None),
        dict(fee_cost=-1),
        dict(fee_cost="0.0000001"),
        dict(fee_cost="NaN"),
        dict(is_taker=1),
        dict(is_taker=None),
        dict(trade_id=" "),
        dict(trade_id=False),
        dict(yes_price_dollars="1.0"),
        dict(yes_price_dollars="0.00001"),
        dict(yes_price_dollars="0.42000", yes_price=42),
        dict(no_price_dollars="0.58000"),
        dict(no_price_dollars="0.59"),
        dict(yes_price=43),
        dict(no_price=True),
        dict(ts=True),
        dict(ts=SECOND + 1),
        dict(ts=None),
        dict(ts=float(SECOND)),
        dict(created_time="2026-06-03T12:00:00"),
        dict(created_time="2026-06-03T12:00:00.5000001Z"),
        dict(created_time="2026-06-03T12:00:00+00:60"),
        dict(created_time="not-a-time"),
        dict(created_time=None),
    ],
)
def test_malformed_optional_evidence_is_not_an_omission(change):
    with pytest.raises(ValueError) as error:
        review_sources([dict(FULL, **change)], [DECISION], [])
    assert "private" not in str(error.value).lower()


def test_legacy_and_equivalent_encodings_are_still_supported_without_rounding():
    linked([FILL, FILL.copy()])
    other = dict(
        FULL,
        yes_price=42,
        no_price=58,
        no_price_dollars="0.5800",
        fee_cost="0.00125",
        created_time="2026-06-03T07:00:00.500000-05:00",
        ts=SECOND,
    )
    del other["yes_price_dollars"]
    with localcontext(Context(prec=1, traps=[Inexact])):
        linked([FULL, other])
        linked([FULL, dict(FULL, created_time="2026-06-03T12:00:00.500+00:00")])
        linked(
            [
                FULL,
                dict(
                    FULL,
                    fill_id="second",
                    fee_cost="0.001251",
                    yes_price_dollars="0.4150",
                    is_taker=False,
                    trade_id="second",
                ),
            ]
        )


def test_duplicate_disagreement_withholds_even_local_counts_and_never_modifies_inputs(
    tmp_path, capsys
):
    journal = tmp_path / "private-journal"
    fills = tmp_path / "private-fills"
    journal.write_text(json.dumps(DECISION))
    fills.write_text(json.dumps(FULL) + "\n" + json.dumps(dict(FULL, trade_id="private-change")))
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(SystemExit, match="1"):
        run_cmd("--fills", fills, "--journal", journal, "--json", "--local-totals")
    out, err = capsys.readouterr()
    assert not err and "private" not in out.lower()
    assert json.loads(out) == {
        "source": "local",
        "issues": ["input"],
        "observed": [],
        "review_required": True,
    }
    assert before == {p: p.read_bytes() for p in tmp_path.iterdir()}

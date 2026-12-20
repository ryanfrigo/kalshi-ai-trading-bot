"""An order ID alone cannot make an impossible guarded limit credible."""

import json
from copy import deepcopy
from decimal import Context, Inexact, localcontext

import pytest

from kalshi_toolbox.agent.attribution import review_sources
from kalshi_toolbox.agent.submissions import SubmissionHold, validate_claims
from tests.test_attribution import run_cmd
from tests.test_attribution_receipts import fill
from tests.test_request_terms import acknowledged, request


def opened(price, *, sale=False):
    row = acknowledged(request(price=price))
    if sale:
        row.update(order_type="market", action="sell", reduce_only_ioc=True)
        row.pop("expiration_ts")
    return row, fill(book_side="bid" if sale else "ask", yes_price_dollars="0.40")


@pytest.mark.parametrize(
    "price,sale",
    [
        (45, False),
        (1, False),
        ("0.601", False),
        (0.999999, False),
        (0, True),
        (0.599, True),
        ("0.000001", True),
    ],
)
def test_impossible_limit_cannot_explain_an_otherwise_favorable_fill(price, sale):
    row, part = opened(price, sale=sale)
    before = deepcopy((row, part))
    result = review_sources([part], [row], [], totals=True)
    assert result["orders"] == {"conflict": 1}
    assert result["journal_routes"] == {}
    assert result["review_required"] and result["issues"] == ["conflict"]
    assert (row, part) == before


@pytest.mark.parametrize("price", [None, False, 0, 1, "65", 0.601, "0.6000001", [], {}])
def test_invalid_open_claim_also_stops_local_preflight(price):
    row, _ = opened(price)
    with pytest.raises(SubmissionHold, match="^journal_conflict$"):
        validate_claims([row], allow_open=True)


@pytest.mark.parametrize("sale", [False, True])
def test_missing_limit_cannot_pass_local_preflight(sale):
    row, _ = opened(0.60, sale=sale)
    del row["price"]
    with pytest.raises(SubmissionHold, match="^journal_conflict$"):
        validate_claims([row], allow_open=True)


@pytest.mark.parametrize("sale", [False, True])
def test_exact_whole_cent_requests_still_permit_finer_fill_prices(sale):
    with localcontext(Context(prec=1, traps=[Inexact])):
        for price in (0.01 if sale else 0.99, 0.60, "0.6000"):
            row, part = opened(price, sale=sale)
            part["yes_price_dollars"] = "0.3999" if sale else "0.4001"
            validate_claims([row], allow_open=True)
            result = review_sources([part], [row], [])
            assert result == {
                "observed": ["journal_linked"],
                "issues": [],
                "review_required": False,
            }


@pytest.mark.parametrize(
    "sale,change",
    [
        (False, {"reduce_only_ioc": True}),
        (False, {"reduce_only_ioc": 0}),
        (False, {"expiration_ts": True}),
        (False, {"expiration_ts": 0}),
        (False, {"expiration_ts": "2000000000"}),
        (True, {"reduce_only_ioc": "yes"}),
        (True, {"expiration_ts": 2_000_000_000}),
    ],
)
def test_open_claim_must_also_respect_the_guarded_request_flags(sale, change):
    row, part = opened(0.60, sale=sale)
    if not sale and "reduce_only_ioc" in change:
        row.pop("expiration_ts")
    row.update(change)
    assert review_sources([part], [row], [])["observed"] == ["conflict"]
    with pytest.raises(SubmissionHold, match="^journal_conflict$"):
        validate_claims([row], allow_open=True)


def test_source_command_withholds_route_and_preserves_both_copies(tmp_path, capsys):
    row, part = opened(45)
    journal, fills = tmp_path / "journal.jsonl", tmp_path / "fills.jsonl"
    copies = {journal: json.dumps(row), fills: json.dumps(part)}
    for path, text in copies.items():
        path.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        run_cmd("--journal", journal, "--fills", fills, "--json")
    out, err = capsys.readouterr()
    assert exc.value.code == 1 and not err
    assert json.loads(out) == {
        "source": "local",
        "review_required": True,
        "observed": ["conflict"],
        "issues": ["conflict"],
    }
    assert {p: p.read_text(encoding="utf-8") for p in tmp_path.iterdir()} == copies

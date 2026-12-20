"""Market aliases cannot explain ownership or create additional independent events."""

from copy import deepcopy

import pytest

from kalshi_toolbox.agent.learnings import reconcile_outcomes, unassigned_settlements
from kalshi_toolbox.agent.outcome_review import disputed_outcomes
from kalshi_toolbox.agent.policy import build_settled_records
from kalshi_toolbox.utils.records import RecordError
from tests.test_edge_cash import example, report
from tests.test_shared_settlements import BUY, RAW, SETTLED


@pytest.mark.parametrize("name", ["fictitious", "Fictitious"])
@pytest.mark.parametrize("where", ["journal", "payment"])
def test_case_only_match_has_no_label_and_still_needs_review(name, where):
    journal = [dict(BUY, ticker=name) if where == "journal" else BUY]
    paid = [dict(SETTLED, ticker=name) if where == "payment" else SETTLED]
    assert reconcile_outcomes(journal, paid) == (journal, 0)
    assert unassigned_settlements(journal, paid) == 1
    assert unassigned_settlements([], paid) == 0


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("partial", [False, True])
def test_exact_match_cannot_gain_all_cash_when_another_spelling_is_present(reverse, partial):
    other = dict(BUY, ticker="Fictitious", order_id="other")
    if partial:
        other.update(status="pending")
    journal = [BUY, other]
    if reverse:
        journal.reverse()
    before = deepcopy(journal)
    assert reconcile_outcomes(journal, [SETTLED]) == (before, 0)
    assert journal == before
    assert unassigned_settlements(journal, [SETTLED]) == 1
    cash = [r for r in build_settled_records(journal, [SETTLED]) if r.get("outcome")]
    assert len(cash) == 1 and cash[0]["source"] == "settlement"
    assert cash[0]["outcome"]["pnl"] == SETTLED["pnl"]


@pytest.mark.parametrize("raw", [False, True])
def test_two_payment_spellings_are_never_independent_settlements(raw):
    row = RAW if raw else SETTLED
    pair = [row, dict(row, ticker="Fictitious")]
    with pytest.raises(RecordError, match="Conflicting settlements"):
        reconcile_outcomes([BUY], pair)
    with pytest.raises(RecordError, match="Conflicting settlements"):
        unassigned_settlements([], pair)


@pytest.mark.parametrize("invalid", [None, "", False, [], " ", "one two"])
def test_paid_row_without_a_valid_label_cannot_disappear_from_the_review(invalid):
    with pytest.raises(RecordError):
        reconcile_outcomes([BUY], [SETTLED, dict(SETTLED, ticker=invalid)])


def test_false_numeric_agreement_cannot_hide_a_correction():
    assert SETTLED["won"] is True
    with pytest.raises(RecordError, match="Conflicting settlements"):
        reconcile_outcomes([BUY], [SETTLED, dict(SETTLED, won=1)])


def test_saved_label_cannot_verify_itself_or_contaminate_an_independent_market():
    rows, paid = example(n=2)
    other = dict(rows[0], ticker=rows[0]["ticker"].lower(), order_id="another", outcome=None)
    records = rows + [other]
    assert disputed_outcomes(records, paid) == {0}
    result = report(records, paid)
    assert result["n_scored"] == 1
    assert result["unassigned_settlements"] == 1
    assert result["unverified_outcomes"] == 1
    assert "ATTRIBUTION REVIEW REQUIRED" in result["verdict"]


def test_spelling_change_cannot_create_an_extra_event_in_the_concentration_check():
    rows, paid = example(yes=10)
    baseline = report(rows, paid)
    paid[-1]["event"] = paid[0]["event"].lower()
    data = report(rows, paid)
    assert data["n_scored"] == 10
    assert data["settled_cash"]["net_dollars"] == baseline["settled_cash"]["net_dollars"]
    assert data["settled_cash"]["events"] is None
    assert data["settled_cash"]["net_without_best_event"] is None
    assert "INSUFFICIENT DATA" in data["verdict"]

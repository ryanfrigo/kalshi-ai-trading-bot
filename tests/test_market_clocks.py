"""Lifecycle, observation and expiration clocks must be usable without rounding."""

from datetime import datetime, timedelta, timezone

import pytest

from kalshi_toolbox.agent.pending import apply_receipt
from kalshi_toolbox.paper.public import book
from kalshi_toolbox.utils import market_quote
from kalshi_toolbox.utils.market_quote import active_quote
from tests.market_fixtures import active_market
from tests.test_guarded_market import TICKER, fake, request as guarded_request
from tests.test_request_terms import both_must_hold, order, request


def stamp(seconds=0):
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat(
        timespec="microseconds"
    )


CONTRADICTIONS = [
    {"settlement_value_dollars": "0.0000"},
    {"settlement_value": 0},
    {"yes_settlement_value_dollars": "1.00"},
    {"yes_value": 0.0},
    {"settled_ts": "2000-01-01T00:00:00Z"},
    {"latest_expiration_time": "2099-03-01T00:00Z"},
    {"open_time": "2000-02-01T00:00:00.1234567Z"},
    {"close_time": "2099-01-01T00:00:00+03:66"},
    {"expected_expiration_time": "2099-02-01T00:00:00Z"},
    {"expected_expiration_time": "invalid"},
    {"expiration_time": "2000-01-01T00:00:00Z"},
]


@pytest.mark.parametrize("change", CONTRADICTIONS)
def test_paper_and_market_reader_reject_contradictions(change):
    with pytest.raises(ValueError):
        active_quote(active_market(**change), TICKER)
    with pytest.raises(ValueError):
        book(active_market(**change), TICKER)


@pytest.mark.parametrize("action", ["buy", "sell"])
@pytest.mark.parametrize("change", CONTRADICTIONS)
async def test_a_supplied_limit_cannot_override_an_ambiguous_market(tmp_path, change, action):
    client = fake({"market": active_market(**change)})
    outcome = await guarded_request(client, tmp_path, action)
    assert outcome["ok"] is False and "market_not_tradeable" in outcome["reason"]
    client.place_order.assert_not_called()
    assert not (tmp_path / "decisions.jsonl").exists()


@pytest.mark.parametrize("field", ["quote_timestamp", "quote_time"])
@pytest.mark.parametrize("issue", ["future", "before_open", "truncated", "offset"])
def test_unsupported_or_unobservable_quote_time(field, issue):
    row = active_market(open_time=stamp(-20))
    row[field] = {
        "future": stamp(30),
        "before_open": stamp(-40),
        "truncated": stamp(-1).replace("+00:00", "9Z"),
        "offset": stamp(-1).replace("+00:00", "+00:00:00"),
    }[issue]
    with pytest.raises(ValueError):
        active_quote(row, TICKER)


def test_expectation_is_not_a_deadline_and_recent_offsets_compare_as_instants():
    now = datetime.now(timezone.utc) - timedelta(seconds=2)
    row = active_market(
        expected_expiration_time=stamp(-3600),
        settlement_value_dollars=None,
        settlement_ts=None,
        quote_time=now.isoformat(),
        quote_timestamp=now.astimezone(timezone(timedelta(hours=5, minutes=30))).isoformat(),
    )
    assert active_quote(row, TICKER).current()
    row["expiration_time"] = row.pop("latest_expiration_time")
    row["expected_expiration_time"] = None
    assert book(row, TICKER).current()


@pytest.mark.parametrize(
    "expiry",
    [
        "2033-05-18X03:33:20Z",
        "2033-05-18T03:33:20.0000001Z",
        "2033-05-18T03:33:20+00:00:00",
        "2033-05-18T04:33:20+00:60",
    ],
)
def test_a_malformed_clock_cannot_become_the_requested_expiry(expiry):
    both_must_hold(request(), order(expiration_time=expiry))


@pytest.mark.parametrize(
    "expiry", [2_000_000_000, "2033-05-18T03:33:20.000000Z", "2033-05-17T23:33:20-04:00"]
)
def test_equivalent_deadlines_allow_the_same_reconciliation(expiry):
    row, change = apply_receipt(request(), order(expiration_time=expiry))
    assert change and row["count"] == 1.25


@pytest.mark.parametrize("which", ["early", "latest", "opened", "quote"])
def test_changes_while_waiting_can_invalidate_an_initially_usable_quote(which, monkeypatch):
    class Clock(datetime):
        now_utc = datetime(2024, 6, 7, tzinfo=timezone.utc)

        @classmethod
        def now(cls, tz):
            return cls.now_utc.astimezone(tz)

    monkeypatch.setattr(market_quote, "datetime", Clock)
    now = Clock.now_utc
    next_second = (now + timedelta(seconds=1)).isoformat()
    row = active_market()
    if which == "early":
        row["expiration_time"] = next_second
    elif which == "latest":
        row["expiration_time"] = row["latest_expiration_time"]
        row["latest_expiration_time"] = next_second
    elif which == "opened":
        row["open_time"] = now.isoformat()
    else:
        row["quote_time"] = now.isoformat()
    quote = active_quote(row, TICKER)
    assert quote.current()
    if which in ("early", "latest"):
        Clock.now_utc += timedelta(seconds=1)
    else:
        Clock.now_utc -= timedelta(microseconds=1)
    assert not quote.current()

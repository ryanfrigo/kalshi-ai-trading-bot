"""close-all on the replies a stop has to survive. Fakes only: no network, no orders."""

from argparse import Namespace

import pytest

from tests.exit_fixtures import sell_response
from tests.market_fixtures import active_market

from kalshi_toolbox import cli
from kalshi_toolbox.clients import kalshi_client as kc

FULL = object()
V2_BOOK = {"orderbook_fp": {"yes_dollars": [["0.40", "9"], ["0.48", "5"]],
                            "no_dollars": [["0.50", "5"]]}}


class Fake:
    pages: list = []      # replies to get_positions, in order, or an exception to raise
    books: dict = {}      # ticker -> reply, or an exception to raise
    default_book = V2_BOOK
    place_reply = FULL
    resting: dict = {}    # ticker -> rows, or a whole reply when it isn't a list
    all_resting: dict = {"cursor": "", "orders": []}   # reply to the account-wide resting read
    held_override = None  # a value for _held_on_side to return, or an exception to raise
    position_calls: list = []
    placed: list = []
    closed = 0

    def __init__(self, *a, **k):
        pass

    async def get_positions(self, **kw):
        Fake.position_calls.append(kw)
        reply = Fake.pages[min(len(Fake.position_calls), len(Fake.pages)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def _held_on_side(self, ticker, side):
        if isinstance(Fake.held_override, Exception):
            raise Fake.held_override
        if Fake.held_override is not None:
            return Fake.held_override
        for page in Fake.pages:
            for row in (page.get("market_positions") or []) if isinstance(page, dict) else []:
                if isinstance(row, dict) and row.get("ticker") == ticker:
                    signed = float(row["position_fp"])
                    return abs(signed) if (signed > 0) == (side == "yes") else 0.0
        return 0.0

    async def get_orders(self, ticker=None, status=None, **kw):
        assert status == "resting"
        if ticker is None:   # the account-wide read for the add-back warning
            if isinstance(Fake.all_resting, Exception):
                raise Fake.all_resting
            return Fake.all_resting
        reply = Fake.resting.get(ticker, [])
        if isinstance(reply, Exception):
            raise reply
        return {"orders": reply, "cursor": ""} if isinstance(reply, list) else reply

    async def get_market(self, ticker):
        return {"market": active_market(ticker, yes_bid_size_fp="5", yes_ask_size_fp="5")}

    async def get_orderbook(self, ticker, depth=1):
        reply = Fake.books.get(ticker, Fake.default_book)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def place_order(self, **kw):
        Fake.placed.append(kw)
        if isinstance(Fake.place_reply, Exception):
            raise Fake.place_reply
        if Fake.place_reply is FULL:
            return sell_response(kw, oid=f"order-{len(Fake.placed)}")
        if callable(Fake.place_reply):
            return Fake.place_reply(kw)
        return Fake.place_reply

    async def close(self):
        Fake.closed += 1


@pytest.fixture
def run(monkeypatch, capsys):
    Fake.pages, Fake.books, Fake.position_calls, Fake.placed = [], {}, [], []
    Fake.resting, Fake.held_override, Fake.all_resting = {}, None, {"cursor": "", "orders": []}
    Fake.default_book, Fake.place_reply, Fake.closed = V2_BOOK, FULL, 0
    monkeypatch.setattr(kc, "KalshiClient", Fake)

    def _run(*pages, live=True):
        """Returns (exit code, stdout)."""
        Fake.pages = list(pages)
        capsys.readouterr()
        code = 0
        try:
            cli.cmd_close_all(Namespace(yes=True, live=live))
        except SystemExit as e:
            code = e.code
        return code, capsys.readouterr().out
    return _run


def _rows(*pairs):
    return {"market_positions": [{"ticker": t, "position_fp": p} for t, p in pairs], "cursor": ""}


# ---- the v2 book: every position used to read as "no bids" and nothing sold ----

def test_v2_book_sells_yes_at_the_best_yes_bid(run):
    code, _ = run(_rows(("A", "5.00")))
    assert code == 0
    assert [(o["ticker"], o["side"], o["action"], o["count"], o["yes_price"])
            for o in Fake.placed] == [("A", "yes", "sell", 5.0, 48)]
    assert "no_price" not in Fake.placed[0]
    assert Fake.placed[0]["reduce_only"] is True


def test_v2_book_sells_no_at_the_best_no_bid(run):
    code, _ = run(_rows(("A", "-3.00")))
    assert code == 0
    assert [(o["side"], o["count"], o["no_price"]) for o in Fake.placed] == [("no", 3.0, 50)]
    assert "yes_price" not in Fake.placed[0]
    assert Fake.placed[0]["reduce_only"] is True


@pytest.mark.parametrize("book", [
    {"orderbook": {"yes": [[30, 1], [47, 1]], "no": []}},
    {**V2_BOOK, "orderbook": {"yes": [[11, 1]]}},
    {"orderbook_fp": {"yes_dollars": []}, "orderbook": {"yes": [[12, 1]]}},
    {"orderbook_fp": {"yes_dollars": [["0.487", "5"]], "no_dollars": []}},
    {**V2_BOOK, "ticker": "OTHER"},
])
def test_no_fallback_to_legacy_mixed_or_unmatched_bids(run, book):
    Fake.default_book = book
    code, _ = run(_rows(("A", "1.00")))
    assert code == 1 and Fake.placed == []


@pytest.mark.parametrize("live", [True, False])
def test_visible_size_caps_sales_and_previews(run, live):
    code, out = run(_rows(("A", "6.00")), live=live)
    assert code == 1 and "available" in out
    if live:
        order, = Fake.placed
        assert order["count"] == 5 and order["guarded_quote"].ticker == "A"
    else:
        assert not Fake.placed and "would sell 5.0 YES" in out


@pytest.mark.parametrize("book", [
    {}, {"orderbook_fp": None}, {"orderbook_fp": {}}, {"orderbook": None},
    {"orderbook_fp": {"yes_dollars": []}}, {"orderbook_fp": {"yes_dollars": None}},
    {"orderbook_fp": {"no_dollars": [["0.50", "5"]]}},
])
def test_no_bid_on_our_side_sends_nothing_and_exits_1(run, book):
    Fake.default_book = book
    code, out = run(_rows(("A", "1.00")))
    assert code == 1 and Fake.placed == []
    assert "unverified bid" in out and "1 failure(s)" in out


@pytest.mark.parametrize("book", [
    {"orderbook_fp": {"yes_dollars": [["abc", "1"]]}},
    {"orderbook_fp": {"yes_dollars": [["NaN", "1"]]}},
    {"orderbook_fp": {"yes_dollars": [["Infinity", "1"]]}},
    {"orderbook_fp": {"yes_dollars": [[]]}},
    {"orderbook_fp": {"yes_dollars": 5}},
    {"orderbook_fp": {"yes_dollars": [["1.00", "1"]]}},
    {"orderbook_fp": {"yes_dollars": [["0.004", "1"]]}},
    {"orderbook_fp": {"yes_dollars": [["-0.10", "1"]]}},
    {"orderbook": {"yes": [[100, 1]]}},
    {"orderbook": {"yes": [[0, 1]]}},
    "not a dict",
    RuntimeError("503"),
])
def test_a_bid_it_cant_read_or_send_fails_that_position_and_sells_the_rest(run, book):
    Fake.books = {"BAD": book}
    code, out = run(_rows(("BAD", "1.00"), ("GOOD", "1.00")))
    assert code == 1
    assert [o["ticker"] for o in Fake.placed] == ["GOOD"]
    assert "BAD: unverified bid" in out


# ---- every page, or a loud failure ----

def test_positions_past_the_first_page_are_sold(run):
    p1 = {**_rows(*((f"P{i}", "1.00") for i in range(100))), "cursor": "c1"}
    p2 = _rows(*((f"Q{i}", "1.00") for i in range(50)))
    code, out = run(p1, p2)
    assert code == 0
    assert len(Fake.placed) == 150 and Fake.placed[-1]["ticker"] == "Q49"
    assert [c.get("cursor") for c in Fake.position_calls] == [None, "c1"]
    assert "Found 150 open position(s)" in out


@pytest.mark.parametrize("reply", [
    {}, {"market_positions": None}, {"market_positions": "x"}, {"event_positions": []},
    [], None, "oops", RuntimeError("503"),
])
def test_a_bad_positions_reply_is_never_reported_as_no_positions(run, reply):
    code, out = run(reply)
    assert code == 1 and Fake.placed == []
    assert "No open positions" not in out and "Error:" in out


def test_a_null_positions_list_says_the_reply_was_bad(run):
    _, out = run({"market_positions": None})
    assert "incomplete positions" in out


@pytest.mark.parametrize("page2", [{}, {"market_positions": None}, RuntimeError("503")])
def test_a_bad_later_page_blocks_every_submission(run, page2):
    code, out = run({**_rows(("A", "1.00")), "cursor": "c1"}, page2)
    assert code == 1 and not Fake.placed
    assert "incomplete positions" in out and "Failed: 1" in out
    assert "No open positions" not in out


def test_a_repeated_cursor_blocks_the_listing(run):
    page = {**_rows(("A", "1.00")), "cursor": "same"}
    code, out = run(page, page, page)
    assert code == 1 and not Fake.placed
    assert "incomplete positions" in out


def test_an_empty_first_page_then_a_bad_page_is_not_no_positions(run):
    code, out = run({"market_positions": [], "cursor": "c1"}, {})
    assert code == 1 and Fake.placed == []
    assert "No open positions" not in out and "Error:" in out


@pytest.mark.parametrize("again", ["1.00", "-2.00", "0"])
def test_repeated_ticker_blocks_the_listing(run, again):
    code, _ = run(_rows(("A", "1.00"), ("A", again)))
    assert code == 1 and not Fake.placed


def test_a_real_empty_account_says_so_and_exits_0(run):
    code, out = run({"market_positions": [], "cursor": ""})
    assert code == 0 and "No open positions" in out and Fake.placed == []


def test_all_zero_rows_read_as_no_positions(run):
    code, out = run(_rows(("A", "0.00")))
    assert code == 0 and "No open positions" in out and Fake.placed == []


# ---- no action on a partial or ambiguous inventory ----

@pytest.mark.parametrize("row", [
    {"ticker": "BAD"}, {"ticker": "BAD", "position_fp": None}, {"ticker": "BAD", "position_fp": ""},
    {"ticker": "BAD", "position_fp": "abc"}, {"ticker": "BAD", "position_fp": "nan"},
    {"ticker": "BAD", "position_fp": "inf"}, {"ticker": "BAD", "position_fp": "-inf"},
    {"ticker": "BAD", "position_fp": []}, {"position_fp": "5.00"}, {"ticker": "", "position_fp": "5.00"},
    "not a row", None,
])
def test_an_unreadable_row_blocks_the_listing(run, row):
    code, out = run({"market_positions": [row, {"ticker": "GOOD", "position_fp": "1.00"}], "cursor": ""})
    assert code == 1 and not Fake.placed
    assert "unreadable position row" in out and "Failed: 1" in out


def test_only_unreadable_rows_is_not_no_positions(run):
    code, out = run({"market_positions": [{"ticker": "BAD"}]})
    assert code == 1 and "No open positions" not in out and "Failed: 1" in out


@pytest.mark.parametrize("row", [{"ticker": "X", "position_fp": "nan"}, {"ticker": "X"}, {"position": 1}])
def test_helper_raises_on_a_row_that_may_be_a_position(row):
    with pytest.raises(ValueError):
        cli.open_positions_from_v2([row])


# ---- the exit code tells the truth ----

def test_a_rejected_order_exits_1_and_the_rest_are_tried(run):
    Fake.place_reply = kc.KalshiAPIError("refused", status_code=400)
    code, out = run(_rows(("A", "1.00"), ("B", "1.00")))
    assert code == 1 and len(Fake.placed) == 2
    assert "Full receipts: 0 | Failed: 2" in out and "2 failure(s)" in out


@pytest.mark.parametrize("reply", [None, {}, {"error": "no"}])
def test_an_unexpected_order_reply_exits_1(run, reply):
    Fake.place_reply = reply
    code, out = run(_rows(("A", "1.00")))
    assert code == 1 and "unverified" in out


def test_all_sold_exits_0_and_names_no_failure(run):
    code, out = run(_rows(("A", "1.00"), ("B", "-1.00")))
    assert code == 0 and "Full receipts: 2 | Failed: 0" in out and "failure(s)" not in out


def test_the_client_closes_on_every_path(run):
    run(_rows(("A", "1.00")))
    run(RuntimeError("503"))
    Fake.default_book = {}
    run(_rows(("A", "1.00")))
    assert Fake.closed == 3


# ---- never past the holding: a second run can't open the other side ----

def _sell_yes(n, ticker="A"):
    return {"ticker": ticker, "order_id": "s1", "outcome_side": "no", "remaining_count_fp": n}


def test_resting_sells_shrink_the_sell_to_what_is_left(run):
    Fake.resting = {"A": [_sell_yes("3.00")]}
    code, _ = run(_rows(("A", "5.00")))
    assert code == 1 and Fake.placed[0]["count"] == 2.0


def test_unsupported_precision_in_a_resting_order_blocks_the_exit(run):
    Fake.resting = {"A": [_sell_yes("0.504")]}
    code, _ = run(_rows(("A", "1.00")))
    assert code == 1 and Fake.placed == []


def test_unsupported_reservation_precision_blocks_dispatch(run, monkeypatch):
    from unittest.mock import AsyncMock
    monkeypatch.setattr("kalshi_toolbox.jobs.execute._sellable_contracts", AsyncMock(return_value=0.496))
    code, _ = run(_rows(("A", "1.00")))
    assert code == 1 and not Fake.placed


def test_a_second_run_sends_nothing_and_says_the_position_is_open(run):
    Fake.resting = {"A": [_sell_yes("5.00")]}
    code, out = run(_rows(("A", "5.00"), ("B", "1.00")))
    assert code == 1
    assert [o["ticker"] for o in Fake.placed] == ["B"]
    assert "A: resting orders cover the holding" in out and "Failed: 1" in out


def test_resting_orders_past_the_holding_send_nothing(run):
    Fake.resting = {"A": [_sell_yes("9.00")]}
    code, _ = run(_rows(("A", "5.00")))
    assert code == 1 and Fake.placed == []


def test_a_resting_order_on_our_own_side_takes_nothing_off(run):
    Fake.resting = {"A": [{"ticker": "A", "order_id": "r1", "outcome_side": "yes", "remaining_count_fp": "3.00"}]}
    run(_rows(("A", "5.00")))
    assert Fake.placed[0]["count"] == 5.0


def test_a_short_side_holding_nets_the_opposite_orders(run):
    Fake.resting = {"A": [{"ticker": "A", "order_id": "r1", "outcome_side": "yes", "remaining_count_fp": "1.00"}]}
    run(_rows(("A", "-3.00")))
    assert (Fake.placed[0]["side"], Fake.placed[0]["count"]) == ("no", 2.0)


def test_held_smaller_than_the_list_said_caps_the_sell(run):
    Fake.held_override = 2.0
    run(_rows(("A", "5.00")))
    assert Fake.placed[0]["count"] == 2.0


@pytest.mark.parametrize("reply", [
    {}, {"cursor": "", "orders": None}, RuntimeError("503"),
    [{"ticker": "BAD", "order_id": "bad", "remaining_count_fp": "1.00"}],
    [{"ticker": "BAD", "order_id": "bad", "outcome_side": "no", "remaining_count_fp": "abc"}],
    {"orders": [_sell_yes("0.00", "BAD")] * 100, "cursor": "more"},
])
def test_resting_orders_it_cant_read_send_nothing_for_that_position(run, reply):
    Fake.resting = {"BAD": reply}
    code, out = run(_rows(("BAD", "1.00"), ("GOOD", "1.00")))
    assert code == 1
    assert [o["ticker"] for o in Fake.placed] == ["GOOD"]
    assert "BAD: can't read what's held or resting" in out


@pytest.mark.parametrize("held", [RuntimeError("503"), float("nan")])
def test_a_held_read_that_fails_sends_nothing(run, held):
    Fake.held_override = held
    code, out = run(_rows(("A", "1.00")))
    assert code == 1 and Fake.placed == [] and "A:" in out


# ---- resting orders that can rebuild a position are named, never cancelled ----

def _order(ticker, outcome):
    return {"ticker": ticker, "outcome_side": outcome, "remaining_count_fp": "1.00"}


def test_a_resting_order_on_the_held_side_is_named_and_nothing_is_cancelled(run):
    Fake.all_resting = {"cursor": "", "orders": [_order("B", "yes"), _order("A", "yes")]}
    code, out = run(_rows(("A", "1.00"), ("B", "1.00")))
    assert code == 0 and len(Fake.placed) == 2
    assert "Resting orders can add back to: A, B." in out
    assert not hasattr(Fake, "cancel_order")


def test_the_add_back_warning_shows_in_a_dry_run(run):
    Fake.all_resting = {"cursor": "", "orders": [_order("A", "yes")]}
    code, out = run(_rows(("A", "1.00")), live=False)
    assert code == 0 and Fake.placed == [] and "add back to: A." in out


@pytest.mark.parametrize("order", [
    _order("A", "no"),          # the sell side: it closes the position, doesn't rebuild it
    _order("OTHER", "yes"),     # a ticker we hold nothing on
])
def test_other_resting_orders_are_not_named(run, order):
    Fake.all_resting = {"cursor": "", "orders": [order]}
    _, out = run(_rows(("A", "1.00")))
    assert "add back" not in out


def test_a_no_holding_names_a_resting_no_order(run):
    Fake.all_resting = {"cursor": "", "orders": [_order("A", "no"), _order("B", "yes")]}
    _, out = run(_rows(("A", "-1.00"), ("B", "-1.00")))
    assert "add back to: A." in out


@pytest.mark.parametrize("reply", [RuntimeError("503"), {}, {"cursor": "", "orders": "x"}, {"cursor": "", "orders": None},
                                   {"cursor": "", "orders": False}, {"cursor": "", "orders": [{}]}, {"cursor": "", "orders": [None]},
                                   {"cursor": "", "orders": ["not a row"]}, {"cursor": "", "orders": [{"outcome_side": "yes"}]}])
def test_a_failed_add_back_read_exits_1_and_the_sells_still_stand(run, reply):
    Fake.all_resting = reply
    code, out = run(_rows(("A", "1.00")))
    assert code == 1 and len(Fake.placed) == 1
    assert "Couldn't check for resting orders" in out
    assert "Full receipts: 1 | Failed: 1" in out


@pytest.mark.parametrize("filled", ["5.00", 0, None, True, "nan", "bad", "101.00"])
def test_ioc_without_an_exact_fill_is_not_success(run, filled):
    Fake.place_reply = {"reduce_only_ioc": True, "order": {"order_id": "abc", "fill_count_fp": filled}}
    code, out = run(_rows(("A", "100.00")))
    assert code == 1 and len(Fake.placed) == 1
    assert "unverified" in out and "order_id=abc" not in out
    assert "Full receipts: 0 | Failed: 1" in out


def test_fractional_ioc_full_fill_is_success(run):
    code, out = run(_rows(("A", "-2.50")))
    assert code == 0 and "Full receipts: 1 | Failed: 0" in out
    assert "may rest" not in out


def test_a_resting_order_it_cant_read_on_a_held_ticker_exits_1(run):
    Fake.all_resting = {"cursor": "", "orders": [{"ticker": "B"}, {"ticker": "A"}, {"ticker": "OTHER"}]}
    code, out = run(_rows(("A", "1.00"), ("B", "1.00")))
    assert code == 1 and len(Fake.placed) == 2
    assert "Resting orders it can't read on: A, B." in out and "OTHER" not in out
    assert "Failed: 1" in out


def test_a_found_add_back_order_alone_exits_0(run):
    Fake.all_resting = {"cursor": "", "orders": [_order("A", "yes")]}
    code, _ = run(_rows(("A", "1.00")))
    assert code == 0


# ---- dry run sends nothing, and reports what a live run would do ----

def test_dry_run_on_a_v2_book_previews_and_sends_nothing(run):
    code, out = run(_rows(("A", "2.00")), live=False)
    assert code == 0 and Fake.placed == []
    assert "would sell 2.0 YES of A at 48¢ (~$0.96)" in out
    assert "Would place: 1 | Failed: 0" in out and "Placed:" not in out


def test_dry_run_exits_1_when_a_live_run_would_leave_something_open(run):
    Fake.default_book = {}
    code, out = run(_rows(("A", "2.00")), live=False)
    assert code == 1 and Fake.placed == [] and "Would place: 0 | Failed: 1" in out


@pytest.mark.parametrize("quantity", [0, 0.50, 2])
def test_accurate_incomplete_receipt_never_implies_fully_closed(run, quantity):
    Fake.place_reply = lambda req: sell_response(req, filled=quantity)
    code, out = run(_rows(("A", "3.00")))
    assert code == 1 and "Full receipts: 0 | Failed: 1" in out
    assert ("no fill" if not quantity else "partial fill") in out
    assert "unverified" not in out


@pytest.mark.parametrize("field,value", [
    ("ticker", "private-marker"), ("client_order_id", "private-marker"),
    ("remaining_count", "0.01"), ("time_in_force", "good_till_canceled"),
    ("fill_count_fp", "0"), ("average_fill_price", "0.01"),
    ("status", "resting"), ("reduce_only", False),
])
def test_inconsistent_reply_stops_further_attempts(run, field, value):
    def answer(request):
        result = sell_response(request)
        result["order"][field] = value
        return result

    Fake.place_reply = answer
    code, out = run(_rows(("A", "1.00"), ("B", "1.00")))
    assert code == 1 and len(Fake.placed) == 1
    assert "unverified" in out and "private-marker" not in out
    assert "Full receipts: 0" in out and Fake.closed == 1


@pytest.mark.parametrize("reply", [
    RuntimeError("private-marker"), kc.KalshiOrderOutcomeUnknown("private-marker"),
    kc.KalshiAPIError("private-marker", status_code=409),
    kc.KalshiOrderBlocked("private-marker"),
    {"order": {"order_id": "private-marker"}},
    lambda request: sell_response(request, ioc=False),
])
def test_local_halt_and_unknown_outcome_stop_the_entire_run(run, reply):
    Fake.place_reply = reply
    code, out = run(_rows(("A", "1.00"), ("B", "1.00")))
    assert code == 1 and len(Fake.placed) == 1
    assert "stopped" in out and "private-marker" not in out and "Full receipts: 0" in out


def test_reused_order_identity_stops_the_run(run):
    Fake.place_reply = lambda request: sell_response(request, oid="reused")
    code, out = run(_rows(("A", "1.00"), ("B", "1.00"), ("C", "1.00")))
    assert code == 1 and "unverified" in out and len(Fake.placed) == 2


@pytest.mark.parametrize("changed", [
    {"error": "private-marker"}, {"exchange_index": True}, {"subaccount_number": 1},
    {"cursor": None}, {"cursor": False}, {"cursor": "  "},
])
def test_ambiguous_page_refuses_all_activity(run, changed):
    code, out = run({**_rows(("A", "1.00")), **changed})
    assert code == 1 and Fake.placed == [] and "private-marker" not in out


def test_missing_cursor_is_not_terminal_evidence(run):
    code, _ = run({"market_positions": [{"ticker": "A", "position_fp": "1.00"}]})
    assert code == 1 and not Fake.placed


@pytest.mark.parametrize("changed", [
    {"position": -1}, {"position": True}, {"position_fp": "0.999"},
    {"position_fp": "1e3"}, {"position_fp": "9007199254740993"},
    {"market_ticker": "B"}, {"ticker": "private-marker/child"},
    {"ticker": "private-marker\n"}, {"subaccount": False}, {"exchange_index": 2},
])
def test_conflicting_and_unrepresentable_positions_do_not_reach_the_client(run, changed):
    listing = _rows(("A", "1.00"), ("GOOD", "1.00"))
    listing["market_positions"][0].update(changed)
    code, out = run(listing)
    assert code == 1 and not Fake.placed and "private-marker" not in out


@pytest.mark.parametrize("source", ["positions", "book", "resting"])
def test_failures_do_not_print_private_response_bodies(run, source):
    bad = RuntimeError("private-marker")
    if source == "book":
        Fake.books = {"A": bad}
    if source == "resting":
        Fake.all_resting = bad
    code, out = run(bad if source == "positions" else _rows(("A", "1.00")))
    assert code == 1 and "private-marker" not in out

"""account_brief over a fake client: paging, and a failed read is reported, never shown as nothing."""
import pytest

from kalshi_toolbox.agent.toolbelt import account_brief
from kalshi_toolbox.clients.kalshi_client import KalshiClient


class FakeDecision:
    def to_dict(self):
        return {"allowed": True}


class FakeGovernor:
    def __init__(self):
        self.equity = None

    async def check(self, current_equity_cents=None):
        self.equity = current_equity_cents
        return FakeDecision()


class FakeClient:
    def __init__(self, pages=(), orders=(), orders_fail=False, orders_cursor=""):
        self.pages, self.orders, self.orders_fail, self.cursors = list(pages), list(orders), orders_fail, []
        self.orders_cursor = orders_cursor

    async def get_balance(self):
        return {"balance": 1000, "portfolio_value": 250}

    get_positions = KalshiClient.get_positions

    async def _make_authenticated_request(self, method, path, params=None):
        assert method == "GET" and params["limit"] == 200
        self.cursors.append(params.get("cursor"))
        return self.pages.pop(0)

    async def get_orders(self, status=None, **kwargs):
        if self.orders_fail:
            raise RuntimeError("503")
        return {"orders": self.orders, "cursor": self.orders_cursor}


def _pos(ticker, fp="3.00"):
    return {"ticker": ticker, "position_fp": fp, "market_exposure_dollars": "2.70", "total_traded_dollars": "2.70"}


async def _brief(client):
    return await account_brief(client, governor=FakeGovernor())


async def test_a_clean_read_reports_no_errors_and_converts_cents():
    b = await _brief(FakeClient(pages=[{"cursor": "", "market_positions": [_pos("A"), _pos("B", "-2.00")]}]))
    assert b["read_errors"] == []
    assert (b["cash"], b["portfolio"], b["equity"]) == (10.0, 2.5, 12.5)
    assert [(p["ticker"], p["side"], p["count"]) for p in b["positions"]] == [("A", "YES", 3), ("B", "NO", 2)]


async def test_positions_follow_the_cursor_across_pages():
    c = FakeClient(pages=[{"cursor": "next", "market_positions": [_pos("A")]}, {"cursor": "", "market_positions": [_pos("B")]}])
    b = await _brief(c)
    assert c.cursors == [None, "next"]
    assert [p["ticker"] for p in b["positions"]] == ["A", "B"]


async def test_a_failed_resting_read_is_reported_not_shown_as_none():
    b = await _brief(FakeClient(pages=[{"cursor": "", "market_positions": []}], orders_fail=True))
    assert b["resting_orders"] == []
    assert b["read_errors"] == ["resting_orders"]


async def test_an_unreadable_position_is_reported_not_silently_dropped():
    b = await _brief(FakeClient(pages=[{"cursor": "", "market_positions": [_pos("BAD", "n/a"), _pos("A")]}]))
    assert [p["ticker"] for p in b["positions"]] == ["A"]
    assert b["read_errors"] == ["position BAD"]


@pytest.mark.parametrize("fp", ["nan", "inf", "-inf", "1e400", 10 ** 400, None, ["3"], {"a": 1}, ""])
async def test_a_position_fp_that_is_no_finite_number_is_reported(fp):
    b = await _brief(FakeClient(pages=[{"cursor": "", "market_positions": [_pos("BAD", fp), _pos("A")]}]))
    assert [p["ticker"] for p in b["positions"]] == ["A"]
    assert b["read_errors"] == ["position BAD"]


async def test_a_position_with_no_position_fp_is_reported():
    b = await _brief(FakeClient(pages=[{"cursor": "", "market_positions": [{"ticker": "BAD"}]}]))
    assert b["positions"] == [] and b["read_errors"] == ["position BAD"]


async def test_hitting_the_position_page_cap_is_reported():
    c = FakeClient(pages=[{"market_positions": [], "cursor": str(i)} for i in range(50)])
    assert (await _brief(c))["read_errors"] == ["positions: incomplete"]
    assert c.pages == []


async def test_a_last_position_page_inside_the_cap_is_not_an_error():
    pages = [{"market_positions": [], "cursor": str(i)} for i in range(49)]
    c = FakeClient(pages=pages + [{"market_positions": [], "cursor": ""}])
    assert (await _brief(c))["read_errors"] == []


def _order(ticker="A", oid="DEMO-1"):
    return {"ticker": ticker, "order_id": oid, "status": "resting",
            "book_side": "ask", "no_price_dollars": "0.4800", "remaining_count_fp": "0.01"}


async def test_resting_orders_follow_the_cursor_with_the_same_filter():
    class Client(FakeClient):
        calls = []

        async def get_orders(self, **options):
            self.calls.append(options)
            if options["cursor"] is None:
                return {"orders": [_order()], "cursor": "more"}
            return {"orders": [_order("A", "DEMO-2")], "cursor": ""}

    c = Client(pages=[{"market_positions": [], "cursor": ""}])
    b = await _brief(c)
    assert not b["read_errors"]
    assert c.calls == [{"limit": 200, "cursor": page, "status": "resting"} for page in (None, "more")]
    assert [r["order_id"] for r in b["resting_orders"]] == ["DEMO-1", "DEMO-2"]
    assert b["resting_orders"][0]["outcome_side"] == "no"
    assert b["resting_orders"][0]["remaining"] == "0.01"


async def test_a_flat_position_is_not_an_error():
    b = await _brief(FakeClient(pages=[{"cursor": "", "market_positions": [_pos("FLAT", "0.00")]}]))
    assert b["positions"] == [] and b["read_errors"] == []


class NoBalanceClient(FakeClient):
    def __init__(self, bal, **kw):
        super().__init__(**kw)
        self.bal = bal

    async def get_balance(self):
        return self.bal


@pytest.mark.parametrize("bal", [
    {"status_code": 200, "empty_body": True},
    {"balance": 1000},
    {"portfolio_value": 250},
    {"balance": None, "portfolio_value": 250},
    {"balance": 1000, "portfolio_value": None},
])
async def test_a_balance_reply_missing_a_figure_is_reported(bal):
    b = await _brief(NoBalanceClient(bal, pages=[{"cursor": "", "market_positions": []}]))
    assert b["read_errors"] == ["balance"]


async def test_a_real_zero_balance_is_not_an_error():
    b = await _brief(NoBalanceClient({"balance": 0, "portfolio_value": 0}, pages=[{"cursor": "", "market_positions": []}]))
    assert b["read_errors"] == []


@pytest.mark.parametrize("page", [
    {"cursor": ""},
    {"status_code": 200, "empty_body": True, "cursor": ""},
    {"cursor": "", "market_positions": None},
    {"cursor": "", "market_positions": "A"},
    {"cursor": "", "market_positions": {"ticker": "A"}},
])
async def test_a_positions_reply_with_no_list_is_reported(page):
    b = await _brief(FakeClient(pages=[page]))
    assert b["positions"] == [] and b["read_errors"] == ["positions: no list"]


async def test_a_page_with_no_list_still_follows_the_cursor():
    c = FakeClient(pages=[{"cursor": "next"}, {"cursor": "", "market_positions": [_pos("A")]}])
    b = await _brief(c)
    assert [p["ticker"] for p in b["positions"]] == ["A"]
    assert b["read_errors"] == ["positions: no list"]


@pytest.mark.parametrize("row", [None, "A", 7, ["A"]])
async def test_a_position_row_that_is_no_dict_is_reported(row):
    b = await _brief(FakeClient(pages=[{"cursor": "", "market_positions": [row, _pos("A")]}]))
    assert [p["ticker"] for p in b["positions"]] == ["A"]
    assert b["read_errors"] == ["positions: bad row"]


@pytest.mark.parametrize("fp", [True, False])
async def test_a_boolean_position_fp_is_reported(fp):
    b = await _brief(FakeClient(pages=[{"cursor": "", "market_positions": [_pos("BAD", fp)]}]))
    assert b["positions"] == [] and b["read_errors"] == ["position BAD"]


class OrdersReplyClient(FakeClient):
    def __init__(self, reply, **kw):
        super().__init__(**kw)
        self.reply = reply

    async def get_orders(self, status=None, **kwargs):
        return self.reply


@pytest.mark.parametrize("reply", [
    {},
    {"status_code": 200, "empty_body": True},
    {"orders": None},
    {"orders": "A", "cursor": "more"},
    None,
])
async def test_a_resting_reply_with_no_list_is_reported(reply):
    b = await _brief(OrdersReplyClient(reply, pages=[{"cursor": "", "market_positions": []}]))
    assert b["resting_orders"] == [] and b["read_errors"] == ["resting_orders"]


async def test_a_resting_row_that_is_no_dict_is_reported():
    b = await _brief(OrdersReplyClient({"orders": [None, _order()], "cursor": ""}, pages=[{"cursor": "", "market_positions": []}]))
    assert [o["ticker"] for o in b["resting_orders"]] == ["A"]
    assert b["read_errors"] == ["resting_orders: bad row"]


class CountingClient(FakeClient):
    def __init__(self, bals, **kw):
        super().__init__(**kw)
        self.bals = list(bals)

    async def get_balance(self):
        return self.bals.pop(0)


async def test_the_governor_gets_the_same_balance_reply_as_the_brief():
    gov = FakeGovernor()
    c = CountingClient([{"balance": 1000, "portfolio_value": 250}], pages=[{"cursor": "", "market_positions": []}])
    b = await account_brief(c, governor=gov)
    assert gov.equity == 1250 and b["equity"] == 12.5 and c.bals == []


async def test_an_empty_balance_reply_cannot_slip_past_with_a_real_governor(tmp_path):
    from kalshi_toolbox.risk.risk_governor import RiskGovernor

    state = tmp_path / "state.json"
    gov = RiskGovernor(state_path=str(state), halt_flag_path=str(tmp_path / "halt"))
    await gov.check(current_equity_cents=50000)
    before = state.read_text()
    # A second reply is here only to show it never gets read.
    c = CountingClient(
        [{"status_code": 200, "empty_body": True}, {"balance": 50000, "portfolio_value": 0}],
        pages=[{"cursor": "", "market_positions": []}],
    )
    b = await account_brief(c, governor=gov)
    assert b["read_errors"] == ["balance"] and len(c.bals) == 1
    assert b["governor"]["halted"] is True
    assert b["governor"]["reasons"][0].startswith("EQUITY_UNREADABLE")
    assert state.read_text() == before


async def test_a_partial_balance_reaches_the_governor_as_unreadable():
    gov = FakeGovernor()
    c = CountingClient([{"balance": 1000}], pages=[{"cursor": "", "market_positions": []}])
    b = await account_brief(c, governor=gov)
    assert gov.equity == 0 and b["read_errors"] == ["balance"]


async def test_fractional_positions_and_optional_values_are_not_rounded_to_zero():
    rows = [_pos("A", "-0.01"), {"ticker": "B", "position_fp": "1.55"}]
    brief = await _brief(FakeClient(pages=[{"cursor": "", "market_positions": rows}]))
    assert not brief["read_errors"]
    assert [(p["side"], p["count"]) for p in brief["positions"]] == [("NO", 0.01), ("YES", 1.55)]
    assert brief["positions"][1]["exposure"] is None


@pytest.mark.parametrize("balance", [
    [], None, {"balance": True, "portfolio_value": 200}, {"balance": 10.5, "portfolio_value": 25},
    {"balance": 42, "portfolio_value": 0, "success": False},
    {"balance": 50, "portfolio_value": 20, "balance_dollars": "0.5100"},
])
async def test_invalid_amounts_are_withheld(balance):
    c = NoBalanceClient(balance, pages=[{"cursor": "", "market_positions": []}])
    b = await _brief(c)
    assert b["read_errors"] == ["balance"]
    assert b["cash"] is b["portfolio"] is b["equity"] is None


@pytest.mark.parametrize("last", [
    {"market_positions": []}, {"market_positions": [], "cursor": True},
    {"market_positions": [], "cursor": "next"}, {"market_positions": [], "cursor": None},
    {"market_positions": [], "cursor": "", "error": "private"},
    {"market_positions": [_pos("A", "-1.00")], "cursor": ""},
])
async def test_incomplete_or_conflicting_history_is_flagged(last):
    c = FakeClient(pages=[{"cursor": "next", "market_positions": [_pos("A")]}, last])
    b = await _brief(c)
    assert len(b["positions"]) <= 1 and b["read_errors"][0].startswith("position")
    assert c.cursors == [None, "next"] and "private" not in str(b)


@pytest.mark.parametrize("edit", [
    {"order_id": None}, {"ticker": ""}, {"outcome_side": "yes"}, {"status": "executed"},
    {"remaining_count": 1}, {"remaining_count_fp": "0.00"}, {"yes_price_dollars": "0.5000"},
    {"no_price_dollars": "nan"}, {"status_code": 403},
])
async def test_unverifiable_order_is_not_reported_as_resting(edit):
    b = await _brief(FakeClient(pages=[{"market_positions": [], "cursor": ""}], orders=[{**_order(), **edit}]))
    assert not b["resting_orders"] and b["read_errors"] == ["resting_orders: bad row"]


async def test_a_repeated_order_id_leaves_neither_copy_verified():
    c = FakeClient(pages=[{"market_positions": [], "cursor": ""}], orders=[_order(), _order()])
    b = await _brief(c)
    assert not b["resting_orders"] and b["read_errors"]


async def test_balance_failure_is_withheld_without_losing_other_rows():
    class Broken(FakeClient):
        async def get_balance(self):
            raise ConnectionError("private message")

    c = Broken(pages=[{"cursor": "", "market_positions": [_pos("A")]}])
    b = await _brief(c)
    assert b["positions"][0]["ticker"] == "A"
    assert b["read_errors"] == ["balance"]
    assert b["equity"] is None and "private" not in str(b)


async def test_midnight_during_a_shared_balance_read_cannot_reset_the_baseline(tmp_path):
    from datetime import datetime, timezone
    from kalshi_toolbox.risk.risk_governor import RiskGovernor

    today = [datetime(2026, 6, 1, 23, 59, 59, tzinfo=timezone.utc)]

    class Midnight(FakeClient):
        async def get_balance(self):
            today[0] = datetime(2026, 6, 2, tzinfo=timezone.utc)
            return await super().get_balance()

    gov = RiskGovernor(state_path=tmp_path / "state", halt_flag_path=tmp_path / "halt",
                       clock=lambda: today[0])
    await gov.check(current_equity_cents=2000)
    original = gov.state_path.read_bytes()
    b = await account_brief(Midnight(pages=[{"cursor": "", "market_positions": []}]), governor=gov)
    assert b["governor"]["halted"] and b["governor"]["reasons"][0].startswith("STATE_CHANGED:")
    assert b["read_errors"] == ["balance"] and b["equity"] is None
    assert gov.state_path.read_bytes() == original


def test_demo_reveals_second_page_without_an_account_or_settings(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    code = """
import runpy, sys
sys.path.insert(0, sys.argv.pop())
runpy.run_module("examples.02_account_brief", run_name="__main__")
assert "kalshi_toolbox.config.settings" not in sys.modules
assert "kalshi_toolbox.clients.kalshi_client" not in sys.modules
"""
    out = subprocess.check_output([sys.executable, "-ISB", "-c", code, "--demo", str(root)],
                                  cwd=tmp_path, text=True)
    assert "Fictional account" in out and "0.01 NO" in out
    assert "resting orders  incomplete" in out and "resting orders  2" in out
    assert "cannot establish ownership" in out and not list(tmp_path.iterdir())

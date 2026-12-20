"""The fictional MCP lab is usable without an account or an exchange client."""

import pytest

from kalshi_toolbox.utils.depth import demo_book, review_depth


async def test_book_teaches_the_same_limit_as_the_portable_tour():
    from kalshi_toolbox.lab_server import run_exercise

    answer = await run_exercise("book_demo", {})
    assert answer["fictional"] is True
    assert answer["result"] == review_depth(demo_book(), side="yes", contracts="10", limit="0.43")
    assert answer["result"]["filled"] == "6.50"
    larger = await run_exercise("book_demo", {"limit_cents": 45})
    assert larger["result"]["filled"] == "10.00"
    assert larger["result"]["precision"]["direct"]["cash_dollars"] == "4.477600"


async def test_recovered_receipt_changes_the_sample_but_never_claims_mixed_activity():
    from kalshi_toolbox.agent.investigation import fictional_case
    from kalshi_toolbox.lab_server import run_exercise

    rows = fictional_case()
    for stage, key in (("missing", "before"), ("matched", "after")):
        answer = await run_exercise("ownership_demo", {"receipt": stage, "extra_cents": 2})
        result = answer["result"]
        assert answer["fictional"] is True
        assert result["account_cents"] == 1028
        assert result["journal_cents"] == rows[key]["linked_cents"]
        assert result["excluded_cents"] + result["journal_cents"] == result["account_cents"]
        assert result["review_required"] is True and "mixed" in result["issues"]
        assert "FERRY" not in result["linked"]
        assert (
            result["stressed_journal_cents"]
            == result["journal_cents"] - 2 * rows[key]["linked_units"]
        )
        if stage == "missing":
            assert result["journal_cents"] == 142 and "unassigned" in result["issues"]
        else:
            assert result["journal_cents"] == -240 and result["issues"] == ["mixed"]


async def test_bad_statements_return_a_location_and_withhold_all_amounts():
    from kalshi_toolbox.agent import activity, activity_example
    from kalshi_toolbox.lab_server import run_exercise

    valid = await run_exercise("statement_demo", {})
    assert valid["fictional"] is True
    report = valid["result"]
    assert report["metrics"] == activity.review_jsonl(activity_example.DEMO)
    assert report["metrics"]["net_pnl_usd"] == "-0.085000"
    assert report["opening_usd"] == "20.00" and report["closing_usd"] == "24.915"
    assert report["net_transfers_usd"] == "5"
    assert report["status"] == "balanced"
    for change in ("cash", "inventory"):
        answer = await run_exercise("statement_demo", {"mismatch": change})
        assert answer == {
            "fictional": True,
            "result": {"status": "withheld", "issue": change, "row": 5},
        }


async def test_hypothetical_payoff_is_the_same_as_the_cli_and_review_server():
    from kalshi_toolbox.lab_server import run_exercise
    from kalshi_toolbox.utils.fees import review_quote

    answer = await run_exercise("payoff_demo", {"price_cents": 40, "contracts": 10})
    assert answer == {"fictional": True, "result": review_quote(40, 10, 1)}
    result = await run_exercise("payoff_demo", {"price_cents": 99, "contracts": 1})
    assert result["result"]["stressed"]["break_even_pct"] == 101


async def test_four_read_only_tools_have_only_numeric_or_enum_inputs():
    from kalshi_toolbox.lab_server import list_exercises

    tools = await list_exercises()
    assert {tool.name for tool in tools} == {
        "book_demo",
        "payoff_demo",
        "ownership_demo",
        "statement_demo",
    }
    for tool in tools:
        flags = tool.annotations
        assert flags.readOnlyHint and flags.idempotentHint
        assert flags.openWorldHint is False and flags.destructiveHint is False
        schema = tool.inputSchema
        assert schema["additionalProperties"] is False
        for value in schema["properties"].values():
            if value["type"] == "integer":
                assert "minimum" in value and "maximum" in value
            else:
                assert value["type"] == "string" and value["enum"]


@pytest.mark.parametrize(
    "name, args",
    [
        ("payoff_demo", {}),
        ("book_demo", {"contracts": 101}),
        ("book_demo", {"contracts": True}),
        ("book_demo", {"limit_cents": 45.0}),
        ("book_demo", {"side": "private"}),
        ("payoff_demo", {"price_cents": "40"}),
        ("ownership_demo", {"receipt": "private"}),
        ("ownership_demo", {"extra_cents": -1}),
        ("statement_demo", {"mismatch": None}),
        ("book_demo", {"ticker": "private"}),
        ("statement_demo", {"path": "private"}),
        ("statement_demo", {"confirm": True}),
        ("ownership_demo", {"live": False}),
        ("checkup", {}),
        ("trade", {"confirm": True}),
        ("close", {}),
        ("cancel", {}),
        ("private", {}),
    ],
)
async def test_no_extra_fields_coercion_or_unsafe_fallback(name, args):
    from kalshi_toolbox.lab_server import run_exercise

    with pytest.raises(ValueError, match="^Use a listed exercise") as exc:
        await run_exercise(name, args)
    assert "private" not in str(exc.value)


def test_check_without_a_model_is_small_and_never_starts_stdio(monkeypatch, capsys):
    import json
    import sys
    from kalshi_toolbox import lab_server

    monkeypatch.setattr(sys, "argv", ["kalshi-lab-mcp", "--check"])
    monkeypatch.setattr(lab_server, "_serve", lambda: pytest.fail("stdio server"))
    lab_server.main()
    checked = json.loads(capsys.readouterr().out)
    assert checked == {
        "ok": True,
        "fictional": True,
        "checks": {
            "book_demo": True,
            "ownership_demo": True,
            "statement_demo": True,
            "payoff_demo": True,
        },
    }

    def fail(*args, **kwargs):
        raise RuntimeError("fixture-private")

    monkeypatch.setattr(lab_server.Book, "solve", fail)
    with pytest.raises(SystemExit) as exc:
        lab_server.main()
    assert exc.value.code == 1
    response = capsys.readouterr()
    assert not response.err and "fixture-private" not in response.out
    failed = json.loads(response.out)
    assert failed["ok"] is False
    assert failed["checks"] == {**checked["checks"], "book_demo": False}


def test_only_explicit_check_flag_is_supported(monkeypatch):
    import sys
    from kalshi_toolbox import lab_server

    monkeypatch.setattr(sys, "argv", ["kalshi-lab-mcp", "--live", "fixture-private"])
    with pytest.raises(SystemExit) as error:
        lab_server.main()
    assert "fixture-private" not in str(error.value)


@pytest.mark.parametrize("mismatch,reason", [("swapped_fees", "fee"), ("missing_page", "cursor")])
async def test_receipt_audit_can_withhold_a_balanced_statement(mismatch, reason, monkeypatch):
    from kalshi_toolbox.agent import activity, activity_example, fill_audit
    from kalshi_toolbox.lab_server import run_exercise

    original = fill_audit.compare
    checked = []

    def trace(ledger, pages):
        assert activity.review_jsonl(ledger) == activity.review_jsonl(activity_example.DEMO)
        checked.append(original(ledger, pages))
        return checked[-1]

    monkeypatch.setattr(fill_audit, "compare", trace)
    result = await run_exercise("statement_demo", {"mismatch": mismatch})
    assert checked[-1] == {"status": "withheld", "reason": reason, "coverage_verified": False}
    assert result == {
        "fictional": True,
        "result": {
            "status": "withheld",
            "issue": reason,
            "checkpoints": "balanced",
            "evidence": "fills",
        },
    }
    valid = await run_exercise("statement_demo", {})
    assert valid["result"]["status"] == "balanced" and checked[-1]["status"] == "matched"
    assert result == await run_exercise("statement_demo", {"mismatch": mismatch})


async def test_a_failed_receipt_check_never_falls_back_to_totals(monkeypatch):
    from kalshi_toolbox.agent import fill_audit
    from kalshi_toolbox.lab_server import run_exercise, _check

    def failed(*args):
        raise RuntimeError("private details")

    monkeypatch.setattr(fill_audit, "compare", failed)
    with pytest.raises(ValueError, match="^The fictional exercise could not be verified") as caught:
        await run_exercise("statement_demo", {})
    assert "private" not in str(caught.value)
    assert not (await _check())["statement_demo"]


async def test_later_balanced_case_does_not_erase_an_earlier_failed_check(monkeypatch):
    from kalshi_toolbox import lab_server

    solve = lab_server.Statement.solve

    def ignore_fee_swap(self):
        return {"status": "balanced"} if self.mismatch == "swapped_fees" else solve(self)

    monkeypatch.setattr(lab_server.Statement, "solve", ignore_fee_swap)
    assert await lab_server._check() == {
        "statement_demo": False,
        "book_demo": True,
        "payoff_demo": True,
        "ownership_demo": True,
    }

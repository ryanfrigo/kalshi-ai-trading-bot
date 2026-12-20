"""Stdio MCP lab with fixed examples. Never import settings or account clients."""

from __future__ import annotations

from typing import Literal

from mcp import types
from mcp.server.lowlevel import Server
from pydantic import BaseModel, ConfigDict, Field

from kalshi_toolbox.agent import fill_audit
from kalshi_toolbox.agent.activity_example import DEMO
from kalshi_toolbox.agent.activity_page import fictional_replay
from kalshi_toolbox.agent.investigation import fictional_case
from kalshi_toolbox.agent.receipt_example import fictional_pages, swapped_fees
from kalshi_toolbox.utils.balances import exact_amounts
from kalshi_toolbox.utils.depth import demo_book, review_depth
from kalshi_toolbox.utils.fees import review_quote


class _Exercise(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    def solve(self) -> dict:
        raise NotImplementedError


class Book(_Exercise):
    """Walk fictional asks assuming one taker fill per level. Compare limits of 43 and 45 cents for ten YES contracts. Displayed size can change."""

    side: Literal["yes", "no"] = "yes"
    contracts: int = Field(default=10, ge=1, le=100)
    limit_cents: int = Field(default=43, ge=1, le=99)

    def solve(self) -> dict:
        return review_depth(
            demo_book(),
            side=self.side,
            contracts=str(self.contracts),
            limit=f"0.{self.limit_cents:02d}",
        )


class Ownership(_Exercise):
    """Match a fictional receipt. Compare the journal sample to the account in cents. Shared activity always needs review. Extra cost applies per linked contract."""

    receipt: Literal["missing", "matched"] = "missing"
    extra_cents: int = Field(default=0, ge=0, le=100)

    def solve(self) -> dict:
        case = fictional_case()
        part = case["before" if self.receipt == "missing" else "after"]
        return {
            "receipt": self.receipt,
            "account_cents": case["account_cents"],
            "linked": part["linked"],
            "journal_cents": part["linked_cents"],
            "excluded_cents": part["excluded_cents"],
            "linked_contracts": part["linked_units"],
            "extra_cents_per_contract": self.extra_cents,
            "stressed_journal_cents": part["linked_cents"]
            - self.extra_cents * part["linked_units"],
            "issues": part["sources"]["issues"],
            "review_required": part["sources"]["review_required"],
        }


class Statement(_Exercise):
    """Reconcile a fictional statement and its fill receipts. Try swapped_fees or missing_page to learn why balanced checkpoints alone cannot support a result."""

    mismatch: Literal["none", "cash", "inventory", "swapped_fees", "missing_page"] = "none"

    def solve(self) -> dict:
        case = fictional_replay()
        if self.mismatch in ("cash", "inventory"):
            return {
                "status": "withheld",
                "issue": self.mismatch,
                "row": case["errors"][self.mismatch],
            }
        ledger = swapped_fees() if self.mismatch == "swapped_fees" else DEMO
        pages = fictional_pages(missing_page=self.mismatch == "missing_page")
        check = fill_audit.compare(ledger, pages)
        if check["status"] != "matched":
            if check.get("reason") not in ("fee", "cursor"):
                raise ValueError("Unexpected fictional receipt failure")
            return {
                "status": "withheld",
                "issue": check["reason"],
                "checkpoints": "balanced",
                "evidence": "fills",
            }
        if self.mismatch != "none":
            raise ValueError("Undetected fictional mismatch")
        start, end = case["points"][0], case["points"][-1]
        return {
            "status": "balanced",
            "opening_usd": start["equity"],
            "closing_usd": end["equity"],
            "net_transfers_usd": end["transfers"],
            "metrics": case["metrics"],
        }


class Payoff(_Exercise):
    """Compare binary payoffs and break-even thresholds at a hypothetical price. Assumes one fill, estimated general taker fees and settlement at zero or one dollar."""

    price_cents: int = Field(ge=1, le=99)
    contracts: int = Field(default=1, ge=1, le=1_000_000)
    extra_cents: int = Field(default=1, ge=0, le=100)

    def solve(self) -> dict:
        return review_quote(self.price_cents, self.contracts, self.extra_cents)


_EXERCISES: dict[str, type[_Exercise]] = {
    "book_demo": Book,
    "ownership_demo": Ownership,
    "statement_demo": Statement,
    "payoff_demo": Payoff,
}
server = Server("kalshi-lab")


@server.list_tools()
async def list_exercises() -> list[types.Tool]:
    return [
        types.Tool(
            name=name,
            description=model.__doc__,
            inputSchema=model.model_json_schema(),
            annotations=types.ToolAnnotations(
                readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
            ),
        )
        for name, model in _EXERCISES.items()
    ]


@server.call_tool(validate_input=False)
async def run_exercise(name: str, arguments: dict) -> dict:
    # The SDK's default validation failures can echo arbitrary client input.
    # Validate the same advertised schema strictly and give a fixed error.
    try:
        exercise = _EXERCISES[name].model_validate(arguments)
    except (KeyError, TypeError, ValueError):
        raise ValueError("Use a listed exercise and only its documented fields.") from None
    try:
        with exact_amounts():
            return {"fictional": True, "result": exercise.solve()}
    except Exception:
        raise ValueError("The fictional exercise could not be verified.") from None


async def _check() -> dict[str, bool]:
    """Exercise the shipped examples without starting a server or connecting a model."""
    checks = {}
    for name, args, field, expected in (
        ("book_demo", {}, "filled", "6.50"),
        ("ownership_demo", {"receipt": "matched"}, "journal_cents", -240),
        ("statement_demo", {"mismatch": "cash"}, "status", "withheld"),
        ("statement_demo", {"mismatch": "swapped_fees"}, "issue", "fee"),
        ("statement_demo", {"mismatch": "missing_page"}, "issue", "cursor"),
        ("statement_demo", {}, "status", "balanced"),
        ("payoff_demo", {"price_cents": 40, "contracts": 10}, "estimated_fee_cents", 17),
    ):
        try:
            answer = await run_exercise(name, args)
            passed = answer["fictional"] is True and answer["result"][field] == expected
            checks[name] = checks.get(name, True) and passed
        except Exception:
            checks[name] = False
    return checks


async def _serve() -> None:
    from mcp.server.stdio import stdio_server

    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


def _run() -> None:
    import asyncio
    import logging
    import sys

    if sys.argv[1:] == ["--check"]:
        import json

        checks = asyncio.run(_check())
        ok = all(checks.values()) and checks.keys() == _EXERCISES.keys()
        print(json.dumps({"ok": ok, "fictional": True, "checks": checks}))
        if not ok:
            raise SystemExit(1)
        return

    # The SDK can log client-supplied tool names before validation.
    prior = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        asyncio.run(_serve())
    finally:
        logging.disable(prior)


def main() -> None:
    from kalshi_toolbox.mcp_cli import dispatch

    dispatch("kalshi-lab-mcp", _run)


if __name__ == "__main__":
    main()

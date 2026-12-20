"""Small MCP surface for a human operator. No order or position-detail tools."""

from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import StrictInt

from kalshi_toolbox.utils.fees import review_quote

mcp = FastMCP("kalshi-review")


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def quote(
    price_cents: StrictInt, contracts: StrictInt = 1, extra_cents: StrictInt = 1
) -> dict[str, Any]:
    """Offline binary buy held to settlement. Enter the price of the chosen side
    in whole cents. Estimated general taker fee for one fill. Stress adds
    extra_cents per contract. No book, prediction, account or order is involved.
    """
    return review_quote(price_cents, contracts, extra_cents)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True))
async def checkup() -> dict[str, Any]:
    """Read the configured account and local evidence. Return only review codes.
    No trading approval, no account amounts, no holdings and no local state changes.
    """
    from kalshi_toolbox.agent.checkup import REVIEW, run_checkup

    try:
        codes = await run_checkup()
        if not all(code in REVIEW for code in codes):
            raise ValueError
    except Exception:
        codes = ["account_read"]
    return {"review_required": bool(codes), "issues": codes}


def _run() -> None:
    # Stdio carries the MCP protocol. The general client can log request
    # failures and key paths, so discard its structured events in this server.
    import logging
    import structlog

    def discard(*_args):
        raise structlog.DropEvent

    structlog.configure(processors=[discard])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    mcp.run()


def main() -> None:
    from kalshi_toolbox.mcp_cli import dispatch

    dispatch("kalshi-review-mcp", _run)


if __name__ == "__main__":
    main()

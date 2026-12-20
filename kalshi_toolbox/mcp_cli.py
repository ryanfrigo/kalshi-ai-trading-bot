"""Parse MCP command lines before importing optional transports or starting stdio."""

from collections.abc import Callable
from importlib import import_module
import sys

_TRADING = "kalshi-mcp"
_REVIEW = "kalshi-review-mcp"
_LAB = "kalshi-lab-mcp"
_COMMANDS = {
    _TRADING: (
        "mcp_server",
        "Private account access and order tools. Use kalshi-review-mcp for review only.",
    ),
    _REVIEW: ("review_server", "Private account checkup and a fee calculator, no order tools."),
    _LAB: ("lab_server", "Fictional exercises only. No exchange client or order tools."),
}


def dispatch(command: str, start: Callable[[], None] | None = None) -> None:
    """Handle both console scripts and direct module entry points."""
    module, description = _COMMANDS[command]
    args = sys.argv[1:]
    if args in (["-h"], ["--help"]):
        print(f"{command} starts a local stdio server with no arguments.")
        print(description)
        print("Run kalshi-lab-mcp --check for four offline examples without starting a server.")
        return
    if args and not (command == _LAB and args == ["--check"]):
        raise SystemExit(f"Unsupported options. No server started. See {command} --help.")
    if start is None:
        try:
            start = import_module(f"kalshi_toolbox.{module}")._run
        except ModuleNotFoundError as error:
            if error.name != "mcp":
                raise
            raise SystemExit(
                "Missing optional MCP support. Reinstall the same revision with the [mcp] extra. "
                "From a trusted checkout in an active virtual environment, run "
                'python -m pip install -e ".[mcp]". Then run kalshi-lab-mcp --check.'
            ) from None
    start()


def configure_private_stdio() -> None:
    """Keep client events off the protocol stream and request URLs out of stderr."""
    import logging

    import structlog

    def discard(*_args):
        raise structlog.DropEvent

    structlog.configure(processors=[discard])
    logging.getLogger("httpx").setLevel(logging.WARNING)


def trading() -> None:
    dispatch(_TRADING)


def review() -> None:
    dispatch(_REVIEW)


def lab() -> None:
    dispatch(_LAB)

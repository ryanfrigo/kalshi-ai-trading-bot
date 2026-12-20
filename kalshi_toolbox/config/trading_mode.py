"""Pin the legacy bot's mode across awaits and child tasks.

This is an additional veto, never a grant to submit orders. Independent
clients outside a bot run retain their own authorization and risk gates.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator, Optional

from kalshi_toolbox.config.settings import settings


@dataclass
class _Run:
    live: bool
    stopped: bool = False


_run: ContextVar[Optional[_Run]] = ContextVar("kalshi_bot_run", default=None)


def entry_mode() -> Optional[bool]:
    """Return None for inconsistent settings, a changed mode or an ended run."""
    live = getattr(settings.trading, "live_trading_enabled", None)
    paper = getattr(settings.trading, "paper_trading_mode", None)
    mode = live if type(live) is bool and paper is (not live) else None
    active = _run.get()
    if active and (active.stopped or active.live is not mode):
        active.stopped = True
        return None
    return mode


def run_blocks_write() -> bool:
    """A scoped writer must still be in the original, unexpired live run."""
    return _run.get() is not None and entry_mode() is not True


def stop_current_run() -> None:
    """Revoke writes in this run and its sibling tasks. Reads stay available."""
    active = _run.get()
    if active is not None:
        active.stopped = True


@contextmanager
def trading_scope(live: bool) -> Iterator[None]:
    """Share revocation with child tasks, even if they outlive the caller."""
    if type(live) is not bool or entry_mode() is not live:
        raise ValueError("Trade mode changed or is inconsistent")
    if _run.get() is not None:
        yield
        return
    active = _Run(live)
    token = _run.set(active)
    try:
        yield
    finally:
        active.stopped = True
        _run.reset(token)

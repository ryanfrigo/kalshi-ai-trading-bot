"""Read local loss limits for a private brief without granting dispatch authority."""

from __future__ import annotations

from dataclasses import dataclass, field

from kalshi_toolbox.risk.risk_governor import (
    DispatchState,
    RiskGovernor,
    RiskStateCorrupt,
    evaluate_risk,
    halt_reason_codes,
)


@dataclass(frozen=True, repr=False)
class Preview:
    """Pin the local inputs across account reads without creating a lock or a baseline."""

    state: DispatchState
    day: str
    daily: float
    drawdown: float
    stopped: bool = field(compare=False)

    @classmethod
    def capture(cls, governor: RiskGovernor) -> Preview | None:
        try:
            paths = governor.state_path.absolute(), governor.halt_flag_path.absolute()
            state = DispatchState.capture(paths)
            return cls(
                state,
                governor._today(),
                governor.max_daily_loss_pct,
                governor.max_drawdown_pct,
                state.stopped(),
            )
        except (OSError, ValueError, RiskStateCorrupt):
            return None


def governor_preview(governor: RiskGovernor, before: Preview | None, equity: int | None) -> dict:
    """Evaluate a saved same-day baseline. Never initialize, roll forward or save it.

    The trading check remains responsible for maintaining risk state. A preview
    neither records a new high nor substitutes for a check at submission.
    """
    try:
        state = governor.load_state()
    except RiskStateCorrupt:
        state = None
    after = Preview.capture(governor)
    stops = ["MANUAL_HALT"] if any(v and v.stopped for v in (before, after)) else []

    def unavailable(reason: str) -> dict:
        return {
            "preview": True,
            "halted": True,
            "reasons": stops + [reason],
            "current_equity_cents": equity,
            "sod_equity_cents": None,
            "peak_equity_cents": None,
            "daily_pnl_cents": None,
            "daily_loss_pct": None,
            "drawdown_pct": None,
        }

    if after is None or before is None or state is None:
        return unavailable("STATE_CORRUPT")
    if before != after:
        return unavailable("SNAPSHOT_CHANGED")
    if equity is None:
        return unavailable("EQUITY_UNREADABLE")
    if not state or not state["sod_equity_cents"]:
        return unavailable("BASELINE_MISSING")
    if state["date"] != after.day:
        return unavailable("BASELINE_STALE")
    decision = evaluate_risk(
        equity,
        state["sod_equity_cents"],
        max(state["peak_equity_cents"], equity),
        after.daily,
        after.drawdown,
    )
    # Never copy paths, operator notes or formatted veto messages to a model.
    codes = stops + halt_reason_codes(decision.reasons)
    if equity == 0:
        codes.append("EQUITY_UNREADABLE")
    return {
        **decision.to_dict(),
        "preview": True,
        "halted": bool(codes) or decision.halted,
        "reasons": codes,
    }

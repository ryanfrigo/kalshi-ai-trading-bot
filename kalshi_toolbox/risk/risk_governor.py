"""Apply loss limits to observed account equity before order submission.

Equity model: total equity = available cash + portfolio (position) value, both
read from Kalshi's ``/portfolio/balance`` response (``balance`` and
``portfolio_value``, in cents). The governor persists a start-of-day baseline
and a rolling peak to a local JSON file, then evaluates two limits plus an
owner-operated manual halt:

  * DAILY_LOSS  — equity down >= ``max_daily_loss_pct`` from start-of-day.
  * DRAWDOWN    — equity down >= ``max_drawdown_pct`` from the rolling peak.
  * MANUAL_HALT — a local flag that blocks submissions in the same runtime.

When halted, ``KalshiClient.place_order`` blocks every buy and every sell, since
a sell can open a short. The one exception is a reduce-only sell (no larger than
the position held on that side) under a halt caused only by DAILY_LOSS/DRAWDOWN.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import date, datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Awaitable, Callable, Dict, List, Optional

from kalshi_toolbox.utils.strict_json import loads as strict_loads
from kalshi_toolbox.utils.usage_files import (
    RecordError, open_record, record_version, replace_bytes_locked, write_stop_marker, writer_lock,
)

# Anchored to the repo root (kalshi_toolbox/risk/ -> repo), not the cwd: a process started
# from anywhere must read the same baseline and the same kill switch.
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STATE_PATH = str(_REPO_ROOT / "data" / "runtime" / "risk_governor_state.json")
DEFAULT_HALT_FLAG_PATH = str(_REPO_ROOT / "data" / "runtime" / "TRADING_HALTED")
DEFAULT_AUDIT_PATH = str(_REPO_ROOT / "data" / "runtime" / "governor_audit.jsonl")
RUNTIME_DIR_ENV = "KALSHI_RUNTIME_DIR"


def _env_runtime_dir() -> Optional[Path]:
    """The KALSHI_RUNTIME_DIR override, read at call time (never import time)."""
    raw = os.environ.get(RUNTIME_DIR_ENV, "").strip()
    if not raw:
        return None
    p = Path(raw).expanduser()
    if not p.is_absolute():
        # A relative dir would resolve against the cwd: the halt flag would go
        # unseen and the state would reset. Fail closed instead.
        raise ValueError(f"{RUNTIME_DIR_ENV} must be an absolute path, got {raw!r}")
    return p


def resolve_state_path() -> Path:
    d = _env_runtime_dir()
    return d / "risk_governor_state.json" if d else Path(DEFAULT_STATE_PATH)


def resolve_halt_flag_path() -> Path:
    d = _env_runtime_dir()
    return d / "TRADING_HALTED" if d else Path(DEFAULT_HALT_FLAG_PATH)


def manual_halt_present(path: Path | None = None) -> bool:
    """A link, unreadable runtime or invalid path cannot authorize an order."""
    try:
        marker = path if path is not None else resolve_halt_flag_path()
        marker.lstat()
    except FileNotFoundError:
        return False
    except (OSError, RuntimeError, ValueError):
        return True
    return True


def _directory_identity(directory: Path) -> tuple[int, int] | None:
    try:
        info = directory.stat()
    except FileNotFoundError:
        if directory.is_symlink():
            raise
        return None
    return info.st_dev, info.st_ino


class OrderStop:
    """Remember an observed stop and the original runtime across awaits."""

    def __init__(self) -> None:
        self._path: Path | None = None
        self._directory: tuple[int, int] | None = None
        self._stopped = False
        self.blocked()

    def blocked(self) -> bool:
        if self._stopped:
            return True
        try:
            path = resolve_halt_flag_path()
            if self._path is None:
                self._path = path
            self._stopped = path != self._path or manual_halt_present(path)
            if not self._stopped:
                self._stopped = self._directory_changed(path.parent)
        except (OSError, RuntimeError, ValueError):
            self._stopped = True
        return self._stopped

    def _directory_changed(self, directory: Path) -> bool:
        current = _directory_identity(directory)
        if self._directory is None:
            self._directory = current
        return self._directory != current


def _halt_reason(path: Path) -> str:
    """Read a bounded, single-line note from a regular marker only."""
    fallback = "manual halt flag present"
    try:
        with open_record(path) as stream:
            raw = stream.read(1025)
        if len(raw) > 1024:
            return fallback
        text = raw.decode("utf-8").strip()
        return text if text and text.isprintable() else fallback
    except (OSError, ValueError):
        return fallback


def resolve_audit_path() -> Path:
    d = _env_runtime_dir()
    return d / "governor_audit.jsonl" if d else Path(DEFAULT_AUDIT_PATH)


class RiskStateCorrupt(Exception):
    """The persisted governor state exists but cannot be trusted."""


@dataclass
class GovernorDecision:
    """Outcome of a governor check.

    ``halted`` blocks every buy, and every sell except a reduce-only exit under a
    limit-only halt (``place_order`` enforces this). A STATE_CORRUPT halt is reported here too, with zeroed baselines.
    """

    halted: bool
    reasons: List[str]
    current_equity_cents: int
    sod_equity_cents: int
    peak_equity_cents: int

    @property
    def daily_pnl_cents(self) -> int:
        return self.current_equity_cents - self.sod_equity_cents

    @property
    def daily_loss_pct(self) -> float:
        """Positive == down from start-of-day; negative == up."""
        if self.sod_equity_cents <= 0:
            return 0.0
        return (self.sod_equity_cents - self.current_equity_cents) / self.sod_equity_cents * 100.0

    @property
    def drawdown_pct(self) -> float:
        if self.peak_equity_cents <= 0:
            return 0.0
        return (self.peak_equity_cents - self.current_equity_cents) / self.peak_equity_cents * 100.0

    def to_dict(self) -> Dict:
        # A failed balance read can leave both prior baselines intact.
        available = min(self.current_equity_cents, self.sod_equity_cents, self.peak_equity_cents) > 0
        return {
            "halted": self.halted,
            "reasons": self.reasons,
            "current_equity_cents": self.current_equity_cents,
            "sod_equity_cents": self.sod_equity_cents,
            "peak_equity_cents": self.peak_equity_cents,
            "daily_pnl_cents": self.daily_pnl_cents if available else None,
            "daily_loss_pct": round(self.daily_loss_pct, 2) if available else None,
            "drawdown_pct": round(self.drawdown_pct, 2) if available else None,
        }


def _valid_cents(value: object) -> bool:
    return type(value) is int and 0 <= value < 2**53


def _valid_limit(value: object, maximum: int = 100) -> bool:
    return type(value) in (int, float) and 0 < value <= maximum


def _at_limit(current: int, baseline: int, percent: float) -> bool:
    # Compare the integer loss with the configured decimal percent exactly.
    # For example, 300 * (1 - 0.33) rounds below the 201-cent boundary.
    return baseline > 0 and (baseline - current) * 100 >= baseline * Fraction(str(percent))


def evaluate_risk(
    current: int,
    sod: int,
    peak: int,
    max_daily_loss_pct: float,
    max_drawdown_pct: float,
) -> GovernorDecision:
    """Pure limit check. Boundaries are inclusive (exactly at the limit halts)."""
    reasons: List[str] = []
    if not all(_valid_cents(v) for v in (current, sod, peak)) or current == 0:
        return GovernorDecision(True, ["EQUITY_UNREADABLE: invalid equity or baseline"], 0, 0, 0)
    if not _valid_limit(max_daily_loss_pct) or not _valid_limit(max_drawdown_pct):
        return GovernorDecision(True, ["LIMIT_INVALID: check loss and drawdown percentages"],
                                current, sod, peak)
    if _at_limit(current, sod, max_daily_loss_pct):
        down = (sod - current) / sod * 100.0
        reasons.append(
            f"DAILY_LOSS: down {down:.1f}% from start-of-day (limit {max_daily_loss_pct:g}%)"
        )
    if _at_limit(current, peak, max_drawdown_pct):
        down = (peak - current) / peak * 100.0
        reasons.append(
            f"DRAWDOWN: down {down:.1f}% from peak (limit {max_drawdown_pct:g}%)"
        )
    return GovernorDecision(
        halted=bool(reasons),
        reasons=reasons,
        current_equity_cents=current,
        sod_equity_cents=sod,
        peak_equity_cents=peak,
    )


def roll_state(prev: Optional[Dict], current: int, today: str) -> Dict:
    """Advance the persisted baseline.

    New day (or no prior state): start-of-day resets to today's opening equity;
    the rolling peak carries forward (max of prior peak and current). Same day:
    start-of-day is frozen (a zero baseline adopts the first real equity); the
    peak only ratchets up.
    """
    if not prev or prev.get("date") != today:
        prev_peak = int(prev.get("peak_equity_cents", 0)) if prev else 0
        return {
            "date": today,
            "sod_equity_cents": int(current),
            "peak_equity_cents": max(prev_peak, int(current)),
        }
    return {
        "date": today,
        "sod_equity_cents": int(prev["sod_equity_cents"]) or int(current),
        "peak_equity_cents": max(int(prev.get("peak_equity_cents", current)), int(current)),
    }


def equity_cents_from_balance(bal: Dict) -> int:
    """Cash + portfolio value, or 0 when either is missing: part of a balance is not
    an equity, and a baseline saved from it would loosen the daily limit all day."""
    from kalshi_toolbox.utils.funding import funding_from_balance

    try:
        return funding_from_balance(bal).equity
    except ValueError:
        return 0


def _valid_state(state: object) -> bool:
    """Accept the original zero baseline, but never round or coerce stored values."""
    if not isinstance(state, dict) or set(state) != {"date", "sod_equity_cents", "peak_equity_cents"}:
        return False
    try:
        if date.fromisoformat(state["date"]).isoformat() != state["date"]:
            return False
    except (TypeError, ValueError):
        return False
    sod, peak = state["sod_equity_cents"], state["peak_equity_cents"]
    return _valid_cents(sod) and _valid_cents(peak) and sod <= peak


def _encoded_state(state: dict) -> bytes:
    payload = json.dumps(state, allow_nan=False, indent=2).encode("utf-8")
    if not _valid_state(state):
        raise RiskStateCorrupt("Invalid equity state")
    return payload


DEFAULT_MAX_DAILY_LOSS_PCT = 5.0
DEFAULT_MAX_DRAWDOWN_PCT = 15.0


def configured_limits() -> tuple:
    """Keep defaults for absent settings. Present but invalid values block the check."""
    daily, drawdown = DEFAULT_MAX_DAILY_LOSS_PCT, DEFAULT_MAX_DRAWDOWN_PCT
    try:
        from kalshi_toolbox.config import settings as _cfg
        daily = _cfg.settings.trading.max_daily_loss_pct
    except Exception:
        pass
    try:
        from kalshi_toolbox.config import settings as _cfg
        raw = _cfg.max_drawdown
        drawdown = float(Fraction(str(raw)) * 100) if _valid_limit(raw, 1) else None
    except Exception:
        pass
    return daily, drawdown


class RiskGovernor:
    """Stateful wrapper: persists baseline/peak, fetches equity, evaluates limits."""

    def __init__(
        self,
        kalshi_client=None,
        state_path: Optional[str] = None,
        halt_flag_path: Optional[str] = None,
        max_daily_loss_pct: Optional[float] = None,
        max_drawdown_pct: Optional[float] = None,
        clock: Optional[Callable[[], datetime]] = None,
    ):
        # Resolved at call time (not bound at def time) so the defaults can be redirected.
        self.kalshi_client = kalshi_client
        self.state_path = Path(state_path) if state_path is not None else resolve_state_path()
        self.halt_flag_path = Path(halt_flag_path) if halt_flag_path is not None else resolve_halt_flag_path()
        # One source for every caller: settings, unless a limit is passed explicitly.
        cfg_daily, cfg_drawdown = configured_limits()
        self.max_daily_loss_pct = cfg_daily if max_daily_loss_pct is None else max_daily_loss_pct
        self.max_drawdown_pct = cfg_drawdown if max_drawdown_pct is None else max_drawdown_pct
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def _today(self) -> str:
        return self._clock().strftime("%Y-%m-%d")

    def load_state(self) -> Dict:
        try:
            with open_record(self.state_path) as data:
                raw = data.read(65537)
            if len(raw) > 65536:
                raise RiskStateCorrupt("Oversized equity state")
            state = strict_loads(raw.decode("utf-8"))
        except FileNotFoundError:
            return {}
        except (ValueError, RecursionError) as exc:
            raise RiskStateCorrupt("Invalid equity state") from exc
        if not _valid_state(state):
            raise RiskStateCorrupt("Invalid equity state")
        return state

    def save_state(self, state: Dict) -> None:
        """Explicit state write. Normal checks use a locked read-modify-write."""
        payload = _encoded_state(state)
        with writer_lock(self.state_path, wait=False):
            replace_bytes_locked(self.state_path, payload)

    def _baseline(self, current: int, today: str) -> Dict:
        # No exchange calls or awaits under this lock. Another writer means
        # we cannot establish a current baseline before submitting this order.
        with writer_lock(self.state_path, wait=False) as first:
            before = record_version(self.state_path)
            prev = self.load_state()
            if not prev and (not first or before is not None):
                raise RiskStateCorrupt("Missing previous equity state")
            if prev and prev["date"] > today:
                raise RiskStateCorrupt("Clock precedes saved state")
            state = roll_state(prev, current, today)
            if prev != state:
                replace_bytes_locked(self.state_path, _encoded_state(state), expected=before)
            elif record_version(self.state_path) != before:
                raise RecordError("Equity state changed")
            return state

    # --- manual kill switch -------------------------------------------------
    def is_manually_halted(self) -> bool:
        return manual_halt_present(self.halt_flag_path)

    def trip_manual_halt(self, reason: str = "manual halt") -> None:
        self.halt_flag_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            write_stop_marker(self.halt_flag_path, reason.encode("utf-8"))
        except RecordError:
            raise OSError("Unsafe manual halt marker. Verify the runtime directory.") from None

    def clear_manual_halt(self) -> None:
        try:
            self.halt_flag_path.unlink()
        except FileNotFoundError:
            pass

    # --- equity -------------------------------------------------------------
    async def current_equity_cents(self) -> int:
        if self.kalshi_client is None:
            raise RuntimeError("RiskGovernor needs a kalshi_client to read live equity")
        return equity_cents_from_balance(await self.kalshi_client.get_balance())

    # --- the check ----------------------------------------------------------
    async def check(self, current_equity_cents: Optional[int] = None) -> GovernorDecision:
        if current_equity_cents is None:
            return await self.check_equity_read(self.current_equity_cents)
        return self._assess(current_equity_cents, self._today())

    async def check_equity_read(self, read: Callable[[], Awaitable[int]]) -> GovernorDecision:
        """Scope a shared balance read to one UTC day and one runtime directory."""
        today = self._today()
        try:
            directory = _directory_identity(self.state_path.parent)
        except OSError:
            return GovernorDecision(True, ["STATE_UNAVAILABLE: verify equity directory"], 0, 0, 0)
        current = await read()
        try:
            if self._today() != today or _directory_identity(self.state_path.parent) != directory:
                return GovernorDecision(True, ["STATE_CHANGED: recheck equity in its original scope"], 0, 0, 0)
        except OSError:
            return GovernorDecision(True, ["STATE_UNAVAILABLE: verify equity directory"], 0, 0, 0)
        return self._assess(current, today)

    def _assess(self, current_equity_cents: int, today: str) -> GovernorDecision:
        if not _valid_cents(current_equity_cents):
            current_equity_cents = 0

        try:
            if not current_equity_cents:
                # A failed balance read must not leave a first-run marker.
                prev = self.load_state()
                return GovernorDecision(
                    halted=True,
                    reasons=["EQUITY_UNREADABLE: no usable equity reading"],
                    current_equity_cents=0,
                    sod_equity_cents=prev.get("sod_equity_cents", 0),
                    peak_equity_cents=prev.get("peak_equity_cents", 0),
                )
            state = self._baseline(current_equity_cents, today)
        except RiskStateCorrupt:
            return GovernorDecision(True, [f"STATE_CORRUPT: {self.state_path}"], current_equity_cents, 0, 0)
        except (RecordError, OSError):
            return GovernorDecision(True, ["STATE_UNAVAILABLE: verify equity records and writers"],
                                    current_equity_cents, 0, 0)

        decision = evaluate_risk(
            current_equity_cents,
            state["sod_equity_cents"],
            state["peak_equity_cents"],
            self.max_daily_loss_pct,
            self.max_drawdown_pct,
        )

        if self.is_manually_halted():
            reason = _halt_reason(self.halt_flag_path)
            decision.halted = True
            decision.reasons = [f"MANUAL_HALT: {reason}"] + decision.reasons

        return decision

"""Risk governor for account equity, including marked positions.

Equity is available cash plus portfolio value, both
read from Kalshi's ``/portfolio/balance`` response and converted to whole
cents. The governor persists a start-of-day baseline
and a rolling peak to a local JSON file, then evaluates two limits plus an
owner-operated manual halt:

  * DAILY_LOSS  — equity down >= ``max_daily_loss_pct`` from start-of-day.
  * DRAWDOWN    — equity down >= ``max_drawdown_pct`` from the rolling peak.
  * MANUAL_HALT — a flag file the owner can drop to stop all new buys at once.

When halted, ``KalshiClient.place_order`` blocks every buy and every sell, since
a sell can open a short. The one exception is a reduce-only sell (no larger than
the position held on that side) under a halt caused only by DAILY_LOSS/DRAWDOWN.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from datetime import date, datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Callable, Dict, List, Optional

from kalshi_toolbox.utils.balances import balance_cents
from kalshi_toolbox.utils.records import (
    RecordError, open_record, replace_bytes_locked, stable_copy, sync_directory, writer_lock,
)
from kalshi_toolbox.utils.strict_json import loads

# A normal state contains a date and two integer cent values.
_MAX_STATE_BYTES = 64 * 1024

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
    try:
        p = Path(raw).expanduser()
    except RuntimeError:
        raise ValueError(f"{RUNTIME_DIR_ENV} must resolve to an absolute path") from None
    if not p.is_absolute():
        # A relative dir would resolve against the cwd: the halt flag would go
        # unseen and the state would reset. Fail closed instead.
        raise ValueError(f"{RUNTIME_DIR_ENV} must be an absolute path")
    return p


def resolve_state_path() -> Path:
    d = _env_runtime_dir()
    return d / "risk_governor_state.json" if d else Path(DEFAULT_STATE_PATH)


def runtime_file(default: str, override: str | None = None) -> Path:
    """Keep agent state beside the governor across working directories.

    The old data/runtime/... constants still select the default. Explicit
    custom paths (including replay's isolated files) remain caller-controlled.
    """
    if override and override != default:
        return Path(override)
    directory = resolve_state_path().parent
    if directory.is_symlink() and not directory.is_dir():
        raise RiskStateCorrupt("The runtime directory link is broken")
    return directory / Path(default).name


def resolve_halt_flag_path() -> Path:
    d = _env_runtime_dir()
    return d / "TRADING_HALTED" if d else Path(DEFAULT_HALT_FLAG_PATH)


def resolve_audit_path() -> Path:
    d = _env_runtime_dir()
    return d / "governor_audit.jsonl" if d else Path(DEFAULT_AUDIT_PATH)


@dataclass(frozen=True, repr=False)
class DispatchState:
    """Read-only evidence for detecting a local stop or a competing baseline writer."""

    paths: tuple[Path, Path]
    runtime: str | None
    version: tuple[int, ...] | None

    @staticmethod
    def locations() -> tuple[Path, Path]:
        return resolve_state_path().absolute(), resolve_halt_flag_path().absolute()

    @classmethod
    def capture(cls, paths: tuple[Path, Path] | None = None) -> "DispatchState":
        runtime = os.environ.get(RUNTIME_DIR_ENV)
        paths = paths or cls.locations()
        try:
            info = paths[0].lstat()
        except FileNotFoundError:
            return cls(paths, runtime, None)
        version = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        return cls(paths, runtime, version)

    def unchanged(self) -> bool:
        return self == self.capture(self.paths)

    def stopped(self) -> bool:
        """Inspect the original flag without opening it or exposing the operator's note."""
        try:
            self.paths[1].lstat()
        except FileNotFoundError:
            return False
        return True


class RiskStateCorrupt(Exception):
    """The persisted governor state exists but cannot be trusted."""


def halt_reason_codes(reasons: list[str]) -> list[str]:
    """Allow only fixed codes in order errors and model-facing vetoes."""
    known = ("MANUAL_HALT", "STATE_CORRUPT", "EQUITY_UNREADABLE",
             "INVALID_LIMITS", "DAILY_LOSS", "DRAWDOWN")
    seen = {reason.partition(":")[0] for reason in reasons if isinstance(reason, str)}
    return [code for code in known if code in seen]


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
        return {
            "halted": self.halted,
            "reasons": self.reasons,
            "current_equity_cents": self.current_equity_cents,
            "sod_equity_cents": self.sod_equity_cents,
            "peak_equity_cents": self.peak_equity_cents,
            "daily_pnl_cents": self.daily_pnl_cents,
            "daily_loss_pct": round(self.daily_loss_pct, 2),
            "drawdown_pct": round(self.drawdown_pct, 2),
        }


def evaluate_risk(
    current: int,
    sod: int,
    peak: int,
    max_daily_loss_pct: float,
    max_drawdown_pct: float,
) -> GovernorDecision:
    """Pure limit check. Boundaries are inclusive (exactly at the limit halts)."""
    reasons: List[str] = []
    if not _valid_limits(max_daily_loss_pct, max_drawdown_pct):
        return GovernorDecision(True, ["INVALID_LIMITS: verify risk percentages"], current, sod, peak)
    if sod > 0 and (sod - current) * 100 >= sod * Fraction(str(max_daily_loss_pct)):
        down = (sod - current) / sod * 100.0
        reasons.append(
            f"DAILY_LOSS: down {down:.1f}% from start-of-day (limit {max_daily_loss_pct:.0f}%)"
        )
    if peak > 0 and (peak - current) * 100 >= peak * Fraction(str(max_drawdown_pct)):
        down = (peak - current) / peak * 100.0
        reasons.append(
            f"DRAWDOWN: down {down:.1f}% from peak (limit {max_drawdown_pct:.0f}%)"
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
    try:
        return sum(balance_cents(bal))
    except ValueError:
        return 0


def _valid_state(state: object) -> bool:
    """Do not silently discard fields from an unrecognized baseline format."""
    if not isinstance(state, dict) or set(state) != {"date", "sod_equity_cents", "peak_equity_cents"}:
        return False
    if not isinstance(state["date"], str):
        return False
    try:
        if date.fromisoformat(state["date"]).isoformat() != state["date"]:
            return False
    except ValueError:
        return False
    sod = state.get("sod_equity_cents")
    peak = state.get("peak_equity_cents")
    return type(sod) is int and type(peak) is int and 0 <= sod <= peak


def _valid_limits(*limits: float) -> bool:
    return all(type(v) in (int, float) and 0 < v <= 100 and math.isfinite(v) for v in limits)


DEFAULT_MAX_DAILY_LOSS_PCT = 5.0
DEFAULT_MAX_DRAWDOWN_PCT = 15.0


def configured_limits() -> tuple:
    """Use zero as an invalid-limit sentinel when settings cannot be read.

    A hard-coded fallback could loosen a stricter configured loss limit.
    """
    daily, drawdown = 0.0, 0.0
    try:
        from kalshi_toolbox.config import settings as _cfg
        value = _cfg.settings.trading.max_daily_loss_pct
        if _valid_limits(value):
            daily = value
    except Exception:
        pass
    try:
        from kalshi_toolbox.config import settings as _cfg
        value = _cfg.max_drawdown
        if _valid_limits(value) and value <= 1:
            drawdown = float(Fraction(str(value)) * 100)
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
        self.dispatch_state: DispatchState | None = None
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
        """Only a missing initial baseline may use first-run behavior."""
        try:
            with stable_copy(self.state_path, _MAX_STATE_BYTES, missing_ok=True) as data:
                if data is None:
                    return {}
                state = loads(data.decode("utf-8"), exact_numbers=True)
                if not _valid_state(state):
                    raise ValueError
            return state
        except (ValueError, OSError, RecursionError):
            raise RiskStateCorrupt("Unverified risk baseline") from None

    def save_state(self, state: Dict) -> None:
        """Serialize a direct save with other local writers."""
        with writer_lock(self.state_path):
            self._save_locked(state)

    def _save_locked(self, state: Dict, before: DispatchState | None = None) -> None:
        payload = json.dumps(state, indent=2, allow_nan=False).encode("utf-8")
        if len(payload) > _MAX_STATE_BYTES or not _valid_state(state):
            raise RiskStateCorrupt("Invalid risk baseline")
        replace_bytes_locked(
            self.state_path, payload, unchanged=before.unchanged if before else None
        )

    # --- manual kill switch -------------------------------------------------
    def is_manually_halted(self) -> bool:
        # Broken links and unreadable flags are stops, too.
        try:
            self.halt_flag_path.lstat()
        except FileNotFoundError:
            return False
        return True

    def trip_manual_halt(self, reason: str = "manual halt") -> None:
        """Create the stop immediately. An interrupted note must leave it in place."""
        flag = self.halt_flag_path
        flag.parent.mkdir(parents=True, exist_ok=True)
        try:
            flag.touch(mode=0o600, exist_ok=False)
        except FileExistsError:
            pass
        else:
            sync_directory(flag.parent)
        try:
            with writer_lock(flag):
                replace_bytes_locked(flag, reason.encode("utf-8"))
        except RecordError:
            raise RiskStateCorrupt("Unverified halt flag") from None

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
        self.dispatch_state = None
        if current_equity_cents is None:
            current_equity_cents = await self.current_equity_cents()

        # Never hold a filesystem lock over a network call or an await.
        # An atomic rename alone cannot prevent two writers losing a peak.
        if type(current_equity_cents) is not int:
            current_equity_cents = 0
        try:
            with writer_lock(self.state_path):
                return self._check_locked(current_equity_cents)
        except (RecordError, OSError, RiskStateCorrupt):
            self.dispatch_state = None
            return GovernorDecision(
                True, ["STATE_CORRUPT: verify risk state location"], current_equity_cents, 0, 0
            )

    def _check_locked(self, current_equity_cents: int) -> GovernorDecision:
        today = self._today()
        paths = (self.state_path.absolute(), self.halt_flag_path.absolute())
        before = DispatchState.capture(paths)
        try:
            prev = self.load_state()
            if bool(prev) != (before.version is not None):
                raise RiskStateCorrupt("Risk baseline changed during review")
            if prev and prev["date"] > today:
                raise RiskStateCorrupt("Saved baseline is in the future")
        except RiskStateCorrupt:
            # Baselines are unknowable, so treat as halted and leave the file
            # as-is for the operator. Writing a fresh baseline here would
            # silently reset peak/day-start and fail open.
            return GovernorDecision(
                halted=True,
                reasons=[f"STATE_CORRUPT: {self.state_path}"],
                current_equity_cents=current_equity_cents,
                sod_equity_cents=0,
                peak_equity_cents=0,
            )

        if current_equity_cents <= 0:
            # A zero/negative reading is a failed read, not an equity: never persist
            # a baseline from it, and refuse to trade on it.
            return GovernorDecision(
                halted=True,
                reasons=[f"EQUITY_UNREADABLE: equity {current_equity_cents}c is not a usable reading"],
                current_equity_cents=current_equity_cents,
                sod_equity_cents=int(prev.get("sod_equity_cents", 0)) if prev else 0,
                peak_equity_cents=int(prev.get("peak_equity_cents", 0)) if prev else 0,
            )

        if not _valid_limits(self.max_daily_loss_pct, self.max_drawdown_pct):
            return GovernorDecision(
                True, ["INVALID_LIMITS: verify risk percentages"], current_equity_cents,
                prev.get("sod_equity_cents", 0), prev.get("peak_equity_cents", 0),
            )
        state = roll_state(prev, current_equity_cents, today)
        self._save_locked(state, before)
        # Pin the exact file while the writer lock is still held. Never grant
        # the next writer's baseline the authority of the prior decision.
        saved = DispatchState.capture(paths)
        if saved.version is None or self.load_state() != state or not saved.unchanged():
            raise RecordError("Unconfirmed risk baseline")
        self.dispatch_state = saved

        decision = evaluate_risk(
            current_equity_cents,
            state["sod_equity_cents"],
            state["peak_equity_cents"],
            self.max_daily_loss_pct,
            self.max_drawdown_pct,
        )

        if self.is_manually_halted():
            try:
                with open_record(self.halt_flag_path) as flag:
                    note = flag.read(4097)
                if len(note) > 4096:
                    raise RecordError("Unexpected halt flag size")
                reason = note.decode("utf-8").strip() or "manual halt flag present"
            except (RecordError, OSError, UnicodeError):
                reason = "manual halt flag present"
            decision.halted = True
            decision.reasons = [f"MANUAL_HALT: {reason}"] + decision.reasons

        return decision

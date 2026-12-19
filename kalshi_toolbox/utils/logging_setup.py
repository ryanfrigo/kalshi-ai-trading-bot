"""
Logging setup for the Kalshi trading system.
Provides structured logging with file rotation and multiple output targets.
"""

import logging
import os
import stat
import sys
from pathlib import Path
from typing import Optional

import structlog
from structlog import get_logger


def _private_log(path: str, flags: int) -> int:
    """Create local diagnostics privately and check links before truncation."""
    if Path(path).is_symlink():
        raise OSError("Unexpected link at the log destination")
    safe_flags = (flags & ~os.O_TRUNC) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, safe_flags, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise OSError("The log destination must be a regular file with a single link")
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        if flags & os.O_TRUNC:
            os.ftruncate(fd, 0)
        return fd
    except BaseException:
        os.close(fd)
        raise


class _PrivateFileHandler(logging.FileHandler):
    def _open(self):
        return open(self.baseFilename, self.mode, encoding="utf-8", opener=_private_log)


EXIT_READ_ALERT = "Repeated exit read failure. Late fills remain unbooked. New exits stay blocked."
RESTING_UNVERIFIED = "Exit blocked. Check outcome_side, book_side and remaining order counts."

# Free-form messages in the legacy strategies can contain account values,
# market data, prompts or provider errors. Only reviewed static text passes.
_SAFE_EVENTS = frozenset(
    {
        "Logging system initialized",
        EXIT_READ_ALERT,
        RESTING_UNVERIFIED,
        "Exit receipt could not be verified. Position unchanged.",
        "Incomplete or conflicting exit history. The request remains on hold.",
        "Could not read stale entries. Review the ledger.",
        "Stale entry could not be verified. Review the ledger.",
        "Stale entry held for review. Check holdings and resting orders.",
        "Could not verify the portfolio snapshot. Stale row left open.",
        "Cannot verify opposite exposure. Skipping entry.",
        "Trading bot started",
        "Trading bot shut down gracefully",
        "Initializing database manager",
        "Kalshi client initialized",
        "Kalshi client closed",
        "Starting unified trading system",
        "Inconsistent trading mode. Skipping the strategy cycle.",
        "Inconsistent trade mode. Skipping entry.",
        "Inconsistent trade mode. Skipping allocations.",
        "Invalid tracking mode. No exit work performed.",
        "Starting enhanced position tracking job with sell limit orders.",
        "Recorded a portfolio entry using its actual size.",
        "Recorded immediate entry using its actual size.",
        "Risk checks unavailable. Order refused.",
        "Failed to load private key",
        "Failed to sign request",
        "API request failed without retry",
        "Request failed. Retrying.",
        "Order acknowledgement uncertain. Checking order history.",
        "Invalid trade mode. Entry skipped.",
        "Entry ask no longer fits the evaluated limit",
        "Entry exceeds available cash including estimated fee",
        "Entry has changed or is already claimed. Check receipts.",
        "Could not verify the entry or record its intent. No order sent.",
        "Entry receipt could not be committed. Reconcile before retrying.",
        "Entry outcome unknown. Check the recorded client ID before retrying.",
        "Paper preview saved. No order or fill recorded.",
        "Paper exit preview. Position unchanged.",
        "Could not save the paper preview. No order sent.",
        "Exit refused. No verified quantity available.",
        "Exit refused. Position changed or already claimed.",
        "Could not establish the exit claim. No new sell sent.",
        "Exit refusal could not be recorded. Review the pending request.",
        "Exit acknowledgement uncertain. The original request stays pending.",
        "Position changed before exit confirmation. Review the ledger.",
        "Exit could not be verified or committed. Check the original request.",
        "Partial sale recorded. The unsold quantity remains open.",
        "Exit replacement stopped. Verify the existing order.",
        "Exit blocked because the holding could not be verified.",
        "Immediate entry evaluation failed. Review receipts before retrying.",
        "No confirmed entry. Review receipts before retrying.",
        "The delegated model request failed.",
        "Failed to initialize the model client.",
        "Strategy cycle completed. Check receipts for actual fills.",
        "Strategy cycle failed. Check receipts before retrying.",
    }
)
_ERRORS = frozenset(
    {
        "ValueError",
        "TypeError",
        "RuntimeError",
        "OSError",
        "PermissionError",
        "FileNotFoundError",
        "TimeoutError",
        "KalshiAPIError",
        "KalshiOrderBlocked",
        "KalshiOrderOutcomeUnknown",
        "RecordError",
        "ReadTimeout",
        "ConnectError",
        "OperationalError",
        "IntegrityError",
        "CancelledError",
        "Exception",
    }
)
_PACKAGE = Path(__file__).resolve().parents[1]


def _event(message):
    return message if type(message) is str and message in _SAFE_EVENTS else "Details withheld"


def _error_kind(exc):
    if exc is True:
        exc = sys.exc_info()
    if isinstance(exc, tuple) and exc:
        exc = exc[0]
    if isinstance(exc, BaseException):
        exc = type(exc)
    if not isinstance(exc, type):
        return None
    name = exc.__name__
    return name if name in _ERRORS else "Exception"


def _private_event(logger, method, event):
    """Drop structured context before passing an event to any logging handler."""
    error = _error_kind(event.get("exc_info"))
    return (_event(event.get("event")),), {"extra": {"diagnostic_error": error}}


class _DiagnosticFormatter(logging.Formatter):
    """Never render arbitrary messages, positional arguments, paths or exceptions."""

    def format(self, record):
        from datetime import datetime, timezone

        at = datetime.fromtimestamp(record.created, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
        level = {10: "DEBUG", 20: "INFO", 30: "WARNING", 40: "ERROR", 50: "CRITICAL"}.get(
            record.levelno, "LOG"
        )
        source = "external"
        try:
            path = Path(record.pathname).relative_to(_PACKAGE)
        except (TypeError, ValueError):
            pass
        else:
            if path.suffix == ".py" and all(p.isidentifier() for p in path.with_suffix("").parts):
                source = f"{path.as_posix()}:{record.lineno}"
        error = getattr(record, "diagnostic_error", None)
        if type(error) is not str or error not in _ERRORS:
            error = _error_kind(record.exc_info)
        cause = f" ({error})" if error else ""
        return f"{at}  {level}  {source}  {_event(record.msg)}{cause}"


def setup_logging(log_level: str = "INFO", *, write_files: bool = True) -> None:
    """Configure private diagnostics. Short CLI commands use stderr only."""
    from datetime import datetime

    logging.getLogger("httpx").setLevel(logging.WARNING)
    structlog.configure(
        processors=[structlog.stdlib.filter_by_level, _private_event],
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    handlers = []
    if write_files:
        directory = Path("logs")
        directory.mkdir(mode=0o700, exist_ok=True)
        if directory.is_symlink() or not directory.is_dir():
            raise OSError("Trading logs require a real directory")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        handlers.append(_PrivateFileHandler(directory / f"trading_system_{stamp}.log"))
        try:
            handlers.append(_PrivateFileHandler(directory / "latest.log", mode="w"))
        except BaseException:
            handlers[0].close()
            raise
    handlers.append(logging.StreamHandler(sys.stdout if write_files else sys.stderr))
    for handler in handlers:
        handler.setFormatter(_DiagnosticFormatter())
    logging.basicConfig(level=getattr(logging, log_level.upper()), handlers=handlers)
    get_trading_logger("logging").info("Logging system initialized")


def get_trading_logger(name: str) -> structlog.stdlib.BoundLogger:
    """
    Get a logger instance for the trading system.

    Args:
        name: Logger name (typically module name)
    
    Returns:
        Configured logger instance
    """
    return get_logger(f"trading_system.{name}")


class TradingLoggerMixin:
    """
    Mixin class to add logging capability to trading system classes.
    """
    
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.logger = get_trading_logger(cls.__name__.lower())
    
    @property
    def logger(self) -> structlog.stdlib.BoundLogger:
        """Get logger for this class."""
        if not hasattr(self, '_logger'):
            self._logger = get_trading_logger(self.__class__.__name__.lower())
        return self._logger


def log_trade_execution(
    action: str,
    market_id: str,
    amount: float,
    price: Optional[float] = None,
    confidence: Optional[float] = None,
    reason: Optional[str] = None,
    **kwargs
) -> None:
    """
    Log trade execution with structured data.
    
    Args:
        action: Trade action (BUY, SELL, CANCEL)
        market_id: Kalshi market identifier
        amount: Trade amount
        price: Trade price (if applicable)
        confidence: AI confidence level
        reason: Reason for trade
        **kwargs: Additional context
    """
    logger = get_trading_logger("trade_execution")
    logger.info(
        "Trade executed",
        action=action,
        market_id=market_id,
        amount=amount,
        price=price,
        confidence=confidence,
        reason=reason,
        **kwargs
    )


def log_market_analysis(
    market_id: str,
    analysis_result: dict,
    processing_time: float,
    cost: float,
    **kwargs
) -> None:
    """
    Log market analysis results.
    
    Args:
        market_id: Kalshi market identifier
        analysis_result: AI analysis result
        processing_time: Time taken for analysis
        cost: Cost of analysis
        **kwargs: Additional context
    """
    logger = get_trading_logger("market_analysis")
    logger.info(
        "Market analysis completed",
        market_id=market_id,
        analysis_result=analysis_result,
        processing_time_seconds=processing_time,
        cost_usd=cost,
        **kwargs
    )


def log_error_with_context(
    error: Exception,
    context: dict,
    logger_name: str = "error"
) -> None:
    """
    Log error with additional context.
    
    Args:
        error: Exception that occurred
        context: Additional context information
        logger_name: Logger name to use
    """
    logger = get_trading_logger(logger_name)
    logger.error(
        "Error occurred",
        error_type=type(error).__name__,
        error_message=str(error),
        **context,
        exc_info=True
    )

"""Shared pytest configuration.

Safety contract: a plain ``pytest`` run must ALWAYS be safe to execute —
on contributor machines and in CI — with no credentials configured.

Tests marked ``live`` talk to the real Kalshi API (some place and cancel
real orders) and/or spend real LLM credits. They are skipped unless you
explicitly opt in with BOTH the env var and the marker filter:

    RUN_LIVE_TESTS=1 pytest -m live

Never run live tests against an account whose losses you are not
prepared to accept.
"""

import os

import dotenv
import pytest

_requested_live = os.environ.get("RUN_LIVE_TESTS") == "1"
_live_allowed = pytest.StashKey[bool]()
_load_dotenv = dotenv.load_dotenv


def _no_dotenv(*args, **kwargs):
    return False


# settings.py reads dotenv at import. Start closed even before pytest has
# parsed arguments, including when the shell has an old live-test flag.
dotenv.load_dotenv = _no_dotenv


def pytest_configure(config):
    # InvocationParams excludes options inherited from PYTEST_ADDOPTS and
    # pytest.ini. Also require the final selection to be exactly the live set.
    args = config.invocation_params.args
    if "--" in args:
        args = args[: args.index("--")]
    explicit = any(a == "-m" and b == "live" for a, b in zip(args, args[1:]))
    allowed = (
        _requested_live
        and explicit
        and config.getoption("markexpr") == "live"
        and not config.getoption("collectonly")
        and not config.getoption("setupplan", default=False)
        and not config.getoption("setuponly", default=False)
    )
    config.stash[_live_allowed] = allowed
    dotenv.load_dotenv = _load_dotenv if allowed else _no_dotenv


@pytest.fixture(autouse=True)
def _governor_defaults_in_tmp(tmp_path, monkeypatch):
    """The governor's default state file and halt flag live in the real repo's
    data/runtime/. Point them at this test's tmp dir so no test can read or
    clear the operator's live baseline or kill switch."""
    from kalshi_toolbox.risk import risk_governor

    runtime = tmp_path / "data" / "runtime"
    monkeypatch.setattr(
        risk_governor, "DEFAULT_STATE_PATH", str(runtime / "risk_governor_state.json")
    )
    monkeypatch.setattr(risk_governor, "DEFAULT_HALT_FLAG_PATH", str(runtime / "TRADING_HALTED"))
    monkeypatch.setattr(risk_governor, "DEFAULT_AUDIT_PATH", str(runtime / "governor_audit.jsonl"))
    monkeypatch.delenv("KALSHI_RUNTIME_DIR", raising=False)


# Sample starting rows for the category scorer. The shipped KNOWN_DATA is empty;
# the scorer and enforcer tests need rows on both sides of each score tier.
SAMPLE_CATEGORY_SEED = {
    "NCAAB": {"wins": 37, "total": 50, "total_pnl": 5.0, "recent_trend": 0.15},
    "ECON": {"wins": 22, "total": 100, "total_pnl": -70.0, "recent_trend": -0.80},
    "CPI": {"wins": 12, "total": 50, "total_pnl": -35.0, "recent_trend": -0.75},
    "FED": {"wins": 16, "total": 50, "total_pnl": -20.0, "recent_trend": -0.50},
    "ECON_MACRO": {"wins": 18, "total": 60, "total_pnl": -33.0, "recent_trend": -0.65},
}


@pytest.fixture(autouse=True)
def _sample_category_seed(monkeypatch):
    """Fill the scorer's (empty by default) KNOWN_DATA with the sample rows."""
    from kalshi_toolbox.strategies import category_scorer

    for category, row in SAMPLE_CATEGORY_SEED.items():
        monkeypatch.setitem(category_scorer.KNOWN_DATA, category, row)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    # Stop before fixtures, even with the optional skip-marker plugin disabled.
    if item.get_closest_marker("live") and not item.config.stash.get(_live_allowed, False):
        pytest.skip("Real orders or paid API calls require both explicit live test options.")

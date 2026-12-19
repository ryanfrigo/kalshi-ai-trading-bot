"""Small offline installation checks with allowlisted, path-free output.

Do not import settings, sim, clients or third-party modules here. Loading
them can discover local configuration before the first check even runs.
"""

import json
import re
import sys
from decimal import Decimal
from importlib.metadata import version
from importlib.resources import files
from importlib.util import find_spec

# Public distribution -> top-level import. Discovery only. No plugins or extras.
DEPENDENCIES = {
    "httpx": "httpx",
    "aiosqlite": "aiosqlite",
    "cryptography": "cryptography",
    "openai": "openai",
    "numpy": "numpy",
    "scipy": "scipy",
    "python-dotenv": "dotenv",
    "structlog": "structlog",
    "feedparser": "feedparser",
    "json-repair": "json_repair",
    "websockets": "websockets",
}


def _reports() -> bool:
    # Resolving sim by package name would import the simulated exchange.
    assets = files("kalshi_toolbox")
    for package, name, token in (
        ("sim", "review", "__REVIEW_DATA__"),
        ("sim", "investigation", "__CASE__"),
        ("data", "depth", "__LADDER__"),
        ("agent", "activity", "__LESSON__"),
        ("data", "tour", "__TOUR__"),
    ):
        template = assets.joinpath(package).joinpath(name + ".html").read_text(encoding="utf-8")
        if template.count(token) != 1 or not template.rstrip().endswith("</html>"):
            return False
    return True


def _quote() -> bool:
    from kalshi_toolbox.utils.fees import review_quote

    sample = review_quote(40, 10, 1)
    return (
        sample["estimated_fee_cents"] == 17
        and sample["base"]["win_pnl_cents"] == 583
        and sample["stressed"]["loss_pnl_cents"] == -427
    )


def _receipt() -> bool:
    from kalshi_toolbox.utils.direct_receipts import verify_acknowledgement

    terms = {
        "client_order_id": "fictional-request",
        "ticker": "FICTION",
        "side": "bid",
        "price": "0.4000",
        "count": "2.00",
        "time_in_force": "immediate_or_cancel",
    }
    row = {
        "client_order_id": "fictional-request",
        "order_id": "fictional-order",
        "fill_count": "1.25",
        "remaining_count": "0.00",
    }
    if verify_acknowledgement(row, terms).filled != Decimal("1.25"):
        return False
    try:
        verify_acknowledgement({**row, "fill_count_fp": "2.00"}, terms)
    except ValueError:
        return True
    return False


def _sqlite() -> bool:
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE sample (id TEXT PRIMARY KEY)")
        db.execute("INSERT INTO sample VALUES ('fictional')")
        db.rollback()
        return db.execute("SELECT COUNT(*) FROM sample").fetchone() == (0,)


def _available(module: str) -> bool:
    try:
        return find_spec(module) is not None
    except Exception:
        return False


def _package() -> str:
    try:
        value = version("kalshi-ai-trading-bot")
        if re.fullmatch(r"[0-9]{1,2}\.[0-9]{1,2}\.[0-9]{1,3}", value):
            return value
    except Exception:
        pass
    return "unknown"


def diagnose() -> dict:
    missing = sorted(name for name, module in DEPENDENCIES.items() if not _available(module))
    checks = {"python": sys.version_info >= (3, 12), "dependencies": not missing}
    for name, check in (
        ("reports", _reports),
        ("quote", _quote),
        ("receipt", _receipt),
        ("sqlite", _sqlite),
    ):
        try:
            checks[name] = check() is True
        except Exception:
            # An exception may contain a local path or even an environment value.
            checks[name] = False
    return {
        "schema": 1,
        "ok": all(checks.values()),
        "package": _package(),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "system": {"linux": "linux", "darwin": "macos", "win32": "windows"}.get(
            sys.platform, "other"
        ),
        "missing": missing,
        "checks": checks,
    }


def run(*, as_json: bool) -> None:
    report = diagnose()
    if as_json:
        print(json.dumps(report, sort_keys=True))
    else:
        print(
            f"Offline self-test | package {report['package']} | Python {report['python']} | {report['system']}"
        )
        labels = {
            "python": "Python 3.12 or later",
            "dependencies": "Required modules discoverable",
            "reports": "Three offline report templates",
            "quote": "Fictional fee and payoff",
            "receipt": "Partial fill and conflicting receipt",
            "sqlite": "SQLite rollback in memory",
        }
        for name, passed in report["checks"].items():
            print(f"  [{'PASS' if passed else 'FAIL'}] {labels[name]}")
        print("No keys or account checks. This cannot verify live trading readiness.")
        if report["ok"]:
            print("Next, use the same launcher with demo --quiet --html")
        else:
            if report["missing"]:
                print("Missing modules from " + ", ".join(report["missing"]))
            print(
                "Run python -m pip check in the same environment and reinstall from a clean checkout."
            )
            print("For help, inspect the output of self-test --json before sharing.")
    if not report["ok"]:
        raise SystemExit(1)

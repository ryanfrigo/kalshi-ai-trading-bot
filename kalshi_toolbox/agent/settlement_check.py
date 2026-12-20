"""Offline settlement diagnostics. Print only fixed advice and physical line numbers."""

from __future__ import annotations

import io
import json
from pathlib import Path

from kalshi_toolbox.agent.settle import (
    SettlementEvidenceError,
    verify_settlement_cash,
    verify_settlement_scope,
)
from kalshi_toolbox.utils.order_evidence import identifier
from kalshi_toolbox.utils.records import same_records, stable_copy
from kalshi_toolbox.utils.strict_json import loads

_LIMIT = 8 * 1024 * 1024
_MAX_ISSUES = 12
_HELP = {
    "file": "Use a stable, regular, unlinked copy up to 8 MiB.",
    "empty": "No settlement records found. Check the source and date range.",
    "format": "Check UTF-8, JSON syntax, duplicate fields and number precision.",
    "reply": "Verify the source returned a complete, successful settlement reply.",
    "scope": "Verify the primary account and exchange partition.",
    "market": "Verify the original market identifier.",
    "cash": "Compare the side, quantity, result, payout, costs, fees and net dollars.",
    "conflict": "Keep both versions. Check the original statement for a correction.",
}


def _report(source: str, issues: list[dict]) -> dict:
    return {
        "source": source,
        "coverage_verified": False,
        "review_required": bool(issues),
        "issues": issues[:_MAX_ISSUES],
        "truncated": len(issues) > _MAX_ISSUES,
    }


def _inspect(payload: bytes, source: str) -> dict:
    seen = {}
    issues = []
    for number, data in enumerate(io.BytesIO(payload), 1):
        if not data.strip():
            continue
        code = "format"
        try:
            row = loads(data.decode("utf-8"), exact_numbers=True)
            if not isinstance(row, dict):
                raise ValueError
            verify_settlement_scope(row)
            code = "market"
            # The comparison below still checks the original, case-sensitive row.
            ticker = identifier(row.get("ticker")).upper()
            code = "cash"
            verify_settlement_cash(row)
            code = "format"
            if ticker in seen:
                earlier, original = seen[ticker]
                if not same_records([original], [row]):
                    issues.append({"line": number, "code": "conflict", "earlier_line": earlier})
            else:
                seen[ticker] = number, row
        except SettlementEvidenceError as exc:
            issues.append({"line": number, "code": exc.code})
        except (ValueError, RecursionError):
            issues.append({"line": number, "code": code})
        if len(issues) > _MAX_ISSUES:
            break
    if not issues and not seen:
        issues.append({"code": "empty"})
    return _report(source, issues)


def check_file(filename: str) -> dict:
    """Use one local snapshot. Never open the configured runtime or create a lock."""
    source = "local_unverified"
    try:
        path = Path(filename).expanduser()
        with stable_copy(path, _LIMIT) as payload:
            report = _inspect(payload, source)
    except (OSError, ValueError, RuntimeError):
        return _report(source, [{"code": "file"}])
    return report


def _demo() -> dict:
    row = dict(
        ticker="DEMO",
        count=2.5,
        held_side="yes",
        result="yes",
        won=True,
        cost=1.0,
        fee=0.04,
        revenue=2.50,
        pnl=1.46,
    )

    def review(second: dict) -> dict:
        lines = [json.dumps(row), json.dumps(dict(second, ticker="SAMPLE"))]
        return _inspect("\n".join(lines).encode(), "fictional")

    return {"source": "fictional", "before": review(dict(row, revenue=250)), "after": review(row)}


def _display(report: dict) -> None:
    if report["review_required"]:
        print("Review required")
        for item in report["issues"]:
            label = f"Line {item['line']}" if "line" in item else "File"
            if "earlier_line" in item:
                label += f" differs from line {item['earlier_line']}"
            print(f"  {label}  ·  {_HELP[item['code']]}")
        if report["truncated"]:
            print("  More issues exist. Showing the first 12.")
    else:
        print("Amounts and record identities agree within this file.")


def run(args) -> None:
    report = _demo() if args.demo else check_file(args.check_file)
    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        if args.demo:
            print("Fictional review  ·  A cent payout was copied into a dollar field.")
            _display(report["before"])
            print("After checking the statement, 250 cents becomes $2.50 in the copy.")
            print("  $2.50 payout − $1.00 cost − $0.04 fee = $1.46 net")
            _display(report["after"])
        else:
            _display(report)
        print("Local consistency only. Account coverage and order ownership remain unverified.")
    if report.get("review_required"):
        raise SystemExit(1)

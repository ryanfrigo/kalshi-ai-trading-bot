"""Offline settlement diagnostics. Print only fixed advice and physical line numbers."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

from kalshi_toolbox.agent.settle import verify_settlement_cash, verify_settlement_scope
from kalshi_toolbox.utils.order_evidence import identifier
from kalshi_toolbox.utils.records import open_record, same_records
from kalshi_toolbox.utils.strict_json import loads

_LIMIT = 8 * 1024 * 1024
_MAX_ISSUES = 12
_HELP = {
    "file": "Use a stable, regular, unlinked copy up to 8 MiB.",
    "empty": "No settlement records found. Check the source and date range.",
    "format": "Check UTF-8, JSON syntax, duplicate fields and number precision.",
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
            code = "scope"
            verify_settlement_scope(row)
            code = "market"
            ticker = identifier(row.get("ticker"))
            code = "cash"
            verify_settlement_cash(row)
            code = "format"
            if ticker in seen:
                earlier, original = seen[ticker]
                if not same_records([original], [row]):
                    issues.append({"line": number, "code": "conflict", "earlier_line": earlier})
            else:
                seen[ticker] = number, row
        except (ValueError, RecursionError):
            issues.append({"line": number, "code": code})
        if len(issues) > _MAX_ISSUES:
            break
    if not issues and not seen:
        issues.append({"code": "empty"})
    return _report(source, issues)


def _version(info: os.stat_result) -> tuple:
    return (
        info.st_dev,
        info.st_ino,
        info.st_nlink,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def check_file(filename: str) -> dict:
    """Use one local snapshot. Never open the configured runtime or create a lock."""
    source = "local_unverified"
    try:
        path = Path(filename).expanduser()
        with open_record(path) as stream:
            info = os.fstat(stream.fileno())
            before = _version(info)
            payload = stream.read(_LIMIT + 1)
            if len(payload) > _LIMIT or len(payload) != info.st_size:
                raise ValueError("Incomplete copy")
            report = _inspect(payload, source)
            if before != _version(os.fstat(stream.fileno())) or before != _version(path.lstat()):
                raise ValueError("Check a stable copy")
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

"""Private account observations for later reconciliation, never strategy returns.

Daily records live beside the governor by default. Keep this directory private.
The former working-directory file is left in place and never merged automatically.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from kalshi_toolbox.risk.risk_governor import resolve_state_path
from kalshi_toolbox.utils.account_pages import clean_response, fetch_all_pages
from kalshi_toolbox.utils.account_report import balance_summary, market_holdings
from kalshi_toolbox.utils.usage_files import append_record_line, directory_identity, record_version


# Compatibility for callers that explicitly request the former relative path.
DEFAULT_SNAPSHOT_PATH = "data/backtest/snapshots.jsonl"


def _location(path: str | Path | None) -> Path:
    if path is None:
        return resolve_state_path().with_name("snapshots.jsonl")
    return Path(path).absolute()


def _assemble(balance, rows: list, tag: str, ts: str, meta: dict | None) -> dict:
    funds, amounts = balance
    errors = []
    holdings = market_holdings(rows, errors)
    if errors:
        raise ValueError("Cannot save an incomplete position list")
    positions = [
        {
            "ticker": item["ticker"], "side": item["side"], "count": item["count"],
            "exposure_dollars": item["exposure"], "traded_dollars": item["traded"],
            "realized_pnl_dollars": item["realized_pnl"],
        }
        for item in holdings
    ]
    return {
        "ts": ts,
        "tag": tag,
        "cash_cents": funds.cash,
        "portfolio_cents": funds.equity - funds.cash,
        "equity_cents": funds.equity,
        "cash_dollars": amounts["cash"],
        "position_value_dollars": amounts["portfolio"],
        "equity_dollars": amounts["equity"],
        "n_positions": len(positions),
        "positions": positions,
        "meta": meta or {},
    }


def build_snapshot(
    balance_resp: dict, positions_resp: dict, tag: str, ts: str, meta: dict | None = None,
) -> dict:
    """Build one record from a balance and a single complete positions reply."""
    if (not clean_response(positions_resp) or positions_resp.get("cursor") != ""
            or not isinstance(positions_resp.get("market_positions"), list)):
        raise ValueError("Expected a complete market positions response")
    return _assemble(balance_summary(balance_resp), positions_resp["market_positions"], tag, ts, meta)


def _encode(snapshot: dict) -> bytes:
    if not isinstance(snapshot, dict):
        raise ValueError("Expected a snapshot object")
    return json.dumps(snapshot, allow_nan=False).encode("utf-8")


def append_snapshot(snapshot: dict, path: str | Path | None = None) -> None:
    """Append only after serialization succeeds. Do not overwrite a damaged tail."""
    append_record_line(_location(path), _encode(snapshot))


async def snapshot_account(
    kalshi_client, tag: str, meta: dict | None = None, path: str | Path | None = None,
) -> dict:
    """Read every page before appending. The exchange can change between requests."""
    target = _location(path)
    directory = directory_identity(target.parent)
    before = record_version(target)
    balance = balance_summary(await kalshi_client.get_balance())
    rows = await fetch_all_pages(kalshi_client.get_positions, "market_positions")
    if target != _location(path) or directory != directory_identity(target.parent):
        raise ValueError("Account snapshot destination changed during the read")
    snap = _assemble(balance, rows, tag, datetime.now(timezone.utc).isoformat(), meta)
    append_record_line(target, _encode(snap), expected=before)
    return snap

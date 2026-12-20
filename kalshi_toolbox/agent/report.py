"""Record report renderer: one markdown page about your own account.

Turns the files the loop already persists (settlements, decision journal,
Edge Policy) plus an optional live account snapshot into one markdown report.
It is a local, private report: nothing is uploaded or published.

Pure / deterministic: ``render_report`` never touches the network, the
filesystem, or the clock — every input (including ``date``) is passed in, so
the output is reproducible and testable. All IO lives in the CLI.
"""

from __future__ import annotations

import re
from datetime import date as calendar_date
from decimal import Decimal
from fractions import Fraction
from typing import Any, Dict, List, Optional

from kalshi_toolbox.utils.balances import fixed_amount, fixed_count
from kalshi_toolbox.utils.order_evidence import order_path_id
from kalshi_toolbox.utils.position_book import checked_ticker, unique_ticker

__all__ = ["render_report"]


def _money(v: Any) -> str:
    """Keep the sign and any significant fractions of a cent in settled cash."""
    if type(v) is str:
        if not re.fullmatch(r"-?[0-9]{1,30}(?:\.[0-9]{1,6})?", v):
            return "unknown"
    elif not _number(v):
        return "unknown"
    value = Decimal(str(v))
    sign = "-" if value < 0 else "+"
    amount = format(value.copy_abs(), ",.6f").rstrip("0")
    whole, fraction = amount.split(".")
    return f"{sign}${whole}.{fraction.ljust(2, '0')}"


def _pct(v: Any) -> str:
    return f"{float(v) * 100:.0f}%"


def _date(value: Any) -> str:
    try:
        if type(value) is str and calendar_date.fromisoformat(value).isoformat() == value:
            return value
    except ValueError:
        pass
    return "unknown"


def _number(value: Any) -> bool:
    if type(value) is Decimal:
        return value.is_finite() and -30 <= value.adjusted() < 30
    return type(value) in (float, int) and abs(value) < 10**30


def _count(value: Any) -> str:
    return str(value) if type(value) is int and 0 <= value < 2**63 else "unknown"


def _band(row: dict) -> str:
    """Rebuild probabilities from typed endpoints instead of copying a label."""
    low, high = row.get("lo"), row.get("hi")
    if not _number(low) or not _number(high) or not 0 <= low < high <= 1:
        return "unknown"
    return f"[{low:.2f},{high:.2f}" + ("]" if high == 1 else ")")


def _account_cents(value: Any) -> int | None:
    if not _number(value) or not 0 <= value < 2 * 10**17:
        return None
    numerator, denominator = Decimal(str(value)).as_integer_ratio()
    cents, remainder = divmod(numerator * 100, denominator)
    return cents if not remainder else None


def _dollars(cents: int) -> str:
    whole, fraction = divmod(abs(cents), 100)
    return f"${whole:,}.{fraction:02d}"


def _peak_history(rebase: dict, gov: dict, current: int) -> str | None:
    """Use every known peak, including a high observed after the latest reset."""
    prior = rebase.get("prior_peak_cents")
    active = gov.get("peak_equity_cents", current)
    if type(prior) is not int or not 0 < prior < 2**64:
        return None
    if "peak_equity_cents" in gov and (type(active) is not int or not 0 < active < 2**64):
        return None
    peak = max(current, prior, active)
    tenths, remainder = divmod((peak - current) * 1000, peak)
    tenths += 2 * remainder >= peak
    return f"| Drawdown from all-time peak ({_dollars(peak)}) | {tenths // 10}.{tenths % 10}% |"


def _matches_governor(gov: dict, total: int) -> bool:
    """Check the source cents when available, allowing the governor's two-decimal rounding."""
    dd = gov.get("drawdown_pct")
    daily = gov.get("daily_pnl_cents")
    if not _number(dd) or not 0 <= dd <= 100 or type(daily) is not int or abs(daily) >= 2**64:
        return False
    if "sod_equity_cents" in gov:
        start = gov["sod_equity_cents"]
        if type(start) is not int or not 0 < start < 2**64 or total - start != daily:
            return False
    if "peak_equity_cents" in gov:
        peak = gov["peak_equity_cents"]
        if type(peak) is not int or not 0 < peak < 2**64 or peak < gov.get("sod_equity_cents", 0):
            return False
        peak = max(peak, total)
        measured = Fraction(100 * (peak - total), peak)
        if abs(measured - Fraction(str(dd))) > Fraction(1, 200):
            return False
    return True


def _messages(values: object) -> bool:
    return isinstance(values, (list, tuple)) and all(
        isinstance(value, str) and value.strip() for value in values
    )


def _open_count(rows: object, partial: bool, marked: bool) -> tuple[str, bool]:
    """A mark with no inventory or a repeated market cannot certify a flat book."""
    if not isinstance(rows, list) or (not rows and marked):
        return "unavailable (read failed)", False
    seen = set()
    try:
        for row in rows:
            unique_ticker(row, "ticker", seen)
            if "count" in row and (not _number(row["count"]) or not fixed_count(str(row["count"]))):
                raise ValueError
            if "side" in row and row["side"] not in ("YES", "NO"):
                raise ValueError
    except ValueError:
        return "unavailable (read failed)", False
    if partial:
        return f"at least {len(seen)} (read incomplete)", False
    return str(len(seen)), True


def _orders_valid(rows: object) -> bool:
    """Validate the optional private brief format without rendering its order details."""
    if not isinstance(rows, list):
        return False
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            return False
        try:
            identity = order_path_id(row.get("order_id"))
            checked_ticker(row.get("ticker"))
            if identity in seen or not fixed_count(row.get("remaining")):
                return False
            seen.add(identity)
            if row.get("outcome_side") not in (None, "yes", "no"):
                return False
            if row.get("no_price") is not None and not 0 < fixed_amount(row["no_price"]) < 1:
                return False
        except ValueError:
            return False
    return True


def _account_section(equity: Optional[Dict[str, Any]]) -> List[str]:
    if not isinstance(equity, dict) or not equity:
        return [
            "## Account",
            "",
            "_Live account snapshot unavailable this run (rendered offline)._",
            "",
        ]
    # Raw diagnostic strings may contain market names, notes or local paths.
    original = equity.get("governor", {})
    gov = original if isinstance(original, dict) else {}
    raw_errors = equity.get("read_errors")
    errors = [] if raw_errors is None else raw_errors
    if not _messages(errors):
        errors = ["balance", "positions"]
    total, cash = _account_cents(equity.get("equity")), _account_cents(equity.get("cash"))
    balance_read = (
        "balance" not in errors and total is not None and cash is not None and cash <= total
    )
    marked = balance_read and total > cash
    if "portfolio" in equity:
        mark = _account_cents(equity["portfolio"])
        marked = marked or (mark is not None and mark > 0)
        balance_read = balance_read and mark == total - cash
    unavailable = "unavailable (read failed)"
    open_cell, complete = _open_count(
        equity.get("positions"),
        any(e.startswith("position") for e in errors),
        marked,
    )
    lines = [
        "## Account (whole account)",
        "",
        "These are **whole-account** figures. Equity changes include external cash flows "
        "such as deposits and withdrawals, plus positions traded by hand or by another program. "
        "Reconcile cash flows and trade ownership before attributing profit.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Equity | {_dollars(total) if balance_read else unavailable} |",
        f"| Cash | {_dollars(cash) if balance_read else unavailable} |",
        f"| Open positions | {open_cell} |",
    ]
    observed = gov.get("current_equity_cents", total)
    reasons = gov.get("reasons", [])
    consistent = (
        balance_read
        and complete
        and not errors
        and ("resting_orders" not in equity or _orders_valid(equity["resting_orders"]))
        and isinstance(original, dict)
        and ("halted" not in gov or type(gov["halted"]) is bool)
        and _messages(reasons)
        and not (gov.get("halted") is False and reasons)
        and type(observed) is int
        and observed == total
        and not any(r.startswith(("STATE_CORRUPT", "SNAPSHOT_")) for r in reasons)
    )
    rebase = equity.get("rebase")
    peak = None
    if rebase is not None and balance_read:
        peak = _peak_history(rebase, gov, total) if consistent and isinstance(rebase, dict) else None
        lines.append(peak or "| Peak history unavailable | Review the saved peaks and account snapshot. |")
    needs_review = not consistent
    if gov:
        dd = gov.get("drawdown_pct")
        daily = gov.get("daily_pnl_cents")
        valid = consistent and _matches_governor(gov, total)
        needs_review = needs_review or not valid
        if valid:
            label = "Drawdown from peak"
            if isinstance(rebase, dict):
                label = f"Drawdown since governor re-baseline ({_date(rebase.get('date'))})"
            lines += [
                f"| {label} | {dd}% |",
                f"| Equity change today | {'-' if daily < 0 else '+'}{_dollars(daily)} |",
            ]
        elif balance_read:
            lines.append("| Daily figures unavailable | Verify the saved baseline and snapshot. |")
        status = "YES" if gov.get("halted") is True else "unknown"
        if valid and gov.get("halted") is False:
            status = "no"
        lines.append(f"| Governor halted | {status} |")
    if needs_review:
        lines += [
            "",
            "**Account review required.** Verify the balance, holdings, resting orders and "
            "saved baseline before using the risk figures. Some reads are incomplete or inconsistent.",
        ]
    if peak:
        lines += [
            "",
            "_The all-time drawdown includes external cash flows and positions outside the "
            "journal. The peak covers recorded observations only._",
        ]
    if gov.get("preview") is True:
        lines += [
            "",
            "_The governor is a read-only preview. It cannot authorize orders, reset the day "
            "or save a new peak. Missing or stale baselines require separate review._",
        ]
    lines.append("")
    return lines


def _verdict_section(edge: Dict[str, Any]) -> List[str]:
    def _metric(m: Optional[Dict[str, Any]]) -> str:
        return f"{m['value']:.4f} (n={_count(m['n'])})" if m else "n/a"

    verdict = edge.get("verdict", "n/a")
    if type(verdict) is not str or not re.fullmatch(r"[A-Za-z0-9 .,'’—()+$%>=/;-]{1,500}", verdict):
        verdict = "REVIEW REQUIRED. Unexpected verdict text."

    def optional_count(key: str) -> str:
        return _count(edge[key]) if key in edge else "unchecked"

    checked = "n_scored" in edge
    verification = "Forward outcomes excluded" if checked else "Older forward outcomes to verify"
    description = (
        "The scored sample uses verified settlement allocations including fees. "
        "The event check removes all included markets for the most profitable event. "
        "Per-order fee splits are estimates. "
        if checked else "Review missed fills, earlier outcomes and mixed markets separately. "
    )
    details = []
    if checked:
        details.append(f"| Scored after verification | {_count(edge['n_scored'])} |")
        details.append(f"| Disputed outside forward sample | {_count(edge.get('unverified_excluded', 0))} |")
        cash = edge.get("settled_cash")
        if cash:
            stress = cash["net_without_best_event"]
            units = cash.get("units")
            if type(units) is not str or not re.fullmatch(r"[0-9]{1,30}\.[0-9]{2}", units):
                units = "unknown"
            details.extend([
                f"| Contracts in sample | {units} |",
                f"| Distinct events | {_count(cash['events'])} |",
                f"| Net after fees | {_money(cash['net_dollars'])} |",
                f"| Net without best event | {_money(stress) if stress is not None else 'unknown'} |",
            ])

    coverage = edge.get("forecast_coverage")
    if coverage:
        details.extend([
            f"| Valid forecasts | {_count(coverage['valid'])} of {_count(coverage['total'])} |",
            f"| Missing forecasts | {_count(coverage['missing'])} |",
            f"| Invalid forecasts | {_count(coverage['invalid'])} |",
            f"| Invalid outcomes | {_count(coverage['invalid_outcomes'])} |",
            f"| Forecasts with an entry price | {_count(coverage['paired'])} |",
        ])

    return [
        "## Edge verdict (forward-only)",
        "",
        f"> **{verdict}**",
        "",
        "Scores cover journal entries where the recorded resolution followed the trade. "
        f"{description}A timing check alone cannot establish out-of-sample performance.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Settled trades (journal) | {_count(edge.get('n_settled', 0))} |",
        f"| Settled markets with unassigned buys | {optional_count('unassigned_settlements')} |",
        f"| {verification} | {optional_count('unverified_outcomes')} |",
        f"| Forward by timestamp | {_count(edge.get('n_forward', 0))} |",
        *details,
        f"| Quarantined (suspect / unknown) | "
        f"{_count(edge.get('n_suspect', 0))} / {_count(edge.get('n_unknown', 0))} |",
        f"| Brier score | {_metric(edge.get('brier'))} |",
        f"| Log loss | {_metric(edge.get('log_loss'))} |",
        "",
    ]


def _settlements_section(summary: Dict[str, Any]) -> List[str]:
    n = summary.get("n", 0)
    wr = summary.get("win_rate")
    lines = [
        "## Account settlement history",
        "",
        "Local records only. Recent pulls request the primary subaccount. "
        "Check the scope of older rows. The recent settlements endpoint excludes archived history. "
        "A market held on both sides contributes dollars without a directional win. "
        "These sums may omit earlier exits, transfers and other activity. "
        "Reconcile them with the full account ledger before drawing conclusions.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Settled markets | {n} |",
        f"| Binary outcomes | {summary.get('binary_n', n)} |",
        f"| Binary win rate | {_pct(wr) if wr is not None else 'n/a'} |",
        f"| Net settlement P&L | {_money(summary.get('pnl', 0))} |",
        "",
    ]
    by_side = summary.get("by_side") or {}
    if by_side:
        lines += ["| Side held | n | Binary n | Binary win rate | P&L |", "|---|---|---|---|---|"]
        for side, d in sorted(by_side.items()):
            side_name = side.upper() if side in ("yes", "no", "mixed", "YES", "NO", "MIXED") else "UNKNOWN"
            side_n = d.get("n", 0)
            binary = d.get("binary_n", side_n)
            side_wr = _pct(d.get("wins", 0) / binary) if binary else "n/a"
            lines.append(
                f"| {side_name} | {side_n} | {binary} | {side_wr} | {_money(d.get('pnl', 0))} |"
            )
        lines.append("")
    return lines


def _calibration_section(edge: Dict[str, Any]) -> List[str]:
    table = edge.get("calibration_table") or []
    if not table:
        if edge.get("forecast_coverage", {}).get("total"):
            return [
                "## Calibration", "",
                "_No usable probability and binary result pairs. Check forecast coverage above._", "",
            ]
        return [
            "## Calibration",
            "",
            "_No forward-settled journaled trades with predictions yet — the "
            "calibration curve appears once enough agent trades settle._",
            "",
        ]
    lines = [
        "## Calibration (predicted vs. actual)",
        "",
        "Each usable forecast counts once. The final band includes 100%.",
        "",
        "| est_prob band | n | Predicted | Actual win rate |",
        "|---|---|---|---|",
    ]
    for b in table:
        lines.append(
            f"| {_band(b)} | {_count(b.get('n'))} | "
            f"{_pct(b.get('predicted'))} | {_pct(b.get('actual'))} |"
        )
    lines.append("")
    pair = edge.get("entry_comparison")
    if pair:
        lines += [
            "### Forecast and entry price",
            "",
            f"Both rows use the same {_count(pair['n'])} {'trade' if pair['n'] == 1 else 'trades'}. "
            "Lower scores are better. The entry price may reflect a later fill. "
            "It cannot establish which estimate was available pre-trade. "
            "Neither score measures profit or accounts for related events.",
            "",
            "| Estimate | Brier score | Log loss |",
            "|---|---|---|",
            f"| Recorded forecast | {pair['forecast_brier']:.4f} | {pair['forecast_log_loss']:.4f} |",
            f"| Entry price | {pair['entry_brier']:.4f} | {pair['entry_log_loss']:.4f} |",
            "",
        ]
    return lines


def _policy_section(policy: Optional[Dict[str, Any]]) -> List[str]:
    lines = [
        "## Edge Policy — what the record currently blocks",
        "",
        "This section describes the saved rules. It cannot confirm which rules were active "
        "for a particular decision or predict future losses.",
        "",
    ]
    if not policy:
        lines += [
            "_No readable policy. Preserve and check existing records privately before "
            "considering `python cli.py improve`._", "",
        ]
        return lines
    meta = policy.get("meta") or {}
    lines.append(
        f"Derived from **{_count(meta.get('settled_n'))} settled trades** "
        f"on {_date(meta.get('generated_date'))}."
    )
    lines.append("")
    blocks = policy.get("blocks") or []
    if blocks:
        lines += [
            "Labels are private. Row numbers follow the saved block list.", "",
            "| Blocked | n | P&L |", "|---|---|---|",
        ]
        for number, block in enumerate(blocks, 1):
            # Labels may be proprietary or contain Markdown. A numbered row
            # still lets the operator find this entry in the original record.
            dimension = block.get("dimension")
            kind = dimension if dimension in ("category", "method") else "unknown"
            pnl = block.get("pnl")
            net = _money(pnl) if _number(pnl) else "unknown"
            lines.append(f"| {kind} #{number} | {_count(block.get('n'))} | {net} |")
    else:
        lines.append("_No blocks listed in the saved policy._")
    lines.append("")
    haircuts = policy.get("haircuts") or []
    if haircuts:
        lines += ["### Overconfidence adjustments", ""]
        for h in haircuts:
            shrink, gap = h.get("shrink_to"), h.get("gap")
            target = _pct(shrink) if _number(shrink) and 0 <= shrink <= 1 else "unknown"
            difference = _pct(gap) if _number(gap) and 0 <= gap <= 1 else "unknown"
            lines.append(
                f"- Band {_band(h)}, shrink to {target} "
                f"(gap {difference}, n={_count(h.get('n'))})"
            )
        lines.append("")
    return lines


def render_report(
    *,
    date: str,
    equity: Optional[Dict[str, Any]],
    settle_summary: Dict[str, Any],
    edge: Dict[str, Any],
    policy: Optional[Dict[str, Any]],
) -> str:
    """Render the record report as a markdown string. PURE.

    ``date`` MUST be passed in (the CLI passes today's ISO date) — this
    function never calls ``datetime.now`` so its output stays reproducible.
    ``equity`` is the (optional) ``account_brief`` snapshot; ``settle_summary``
    is ``settle.summarize_settlements`` output; ``edge`` is
    ``edge.edge_report`` output; ``policy`` is the persisted Edge Policy or
    ``None``. The legacy ``daily_pnl_cents`` input measures a change in whole-account
    equity. The report labels it accordingly because it includes external flows.
    """
    lines: List[str] = [
        "# Account Record Report",
        "",
        f"_Generated by `python cli.py report` on {_date(date)}._",
        "",
        "A private report for your own Kalshi account, computed locally from "
        "Kalshi's settlements, your decision journal and the saved Edge Policy.",
        "",
    ]
    lines += _account_section(equity)
    lines += _verdict_section(edge)
    lines += _settlements_section(settle_summary)
    lines += _calibration_section(edge)
    lines += _policy_section(policy)
    lines += [
        "---",
        "",
        "**Method.** `settle` pulls recent account settlements, "
        "`learnings` joins them to the decision journal, `improve` re-derives "
        "the Edge Policy, and `report` renders this page from those files. The "
        "scoring code is `kalshi_toolbox/agent/edge.py` (pure, deterministic, "
        "forward-only gated).",
        "",
    ]
    return "\n".join(lines)

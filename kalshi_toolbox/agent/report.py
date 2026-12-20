"""Record report renderer: one markdown page about your own account.

Turns the files the loop already persists (settlements, decision journal,
Edge Policy) plus an optional live account snapshot into one markdown report.
It is a local, private report: nothing is uploaded or published.

Pure / deterministic: ``render_report`` never touches the network, the
filesystem, or the clock — every input (including ``date``) is passed in, so
the output is reproducible and testable. All IO lives in the CLI.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, List, Optional

__all__ = ["render_report"]


def _money(v: Any) -> str:
    """Keep the sign and any significant fractions of a cent in settled cash."""
    value = Decimal(str(v))
    sign = "-" if value < 0 else "+"
    amount = format(value.copy_abs(), ",.6f").rstrip("0")
    whole, fraction = amount.split(".")
    return f"{sign}${whole}.{fraction.ljust(2, '0')}"


def _pct(v: Any) -> str:
    return f"{float(v) * 100:.0f}%"


def _account_section(equity: Optional[Dict[str, Any]]) -> List[str]:
    if not equity:
        return [
            "## Account",
            "",
            "_Live account snapshot unavailable this run (rendered offline)._",
            "",
        ]
    gov = equity.get("governor") or {}
    # read_errors holds tickers, which this report does not print: use it, never print it.
    errors = equity.get("read_errors") or []
    balance_read = "balance" not in errors
    # A corrupt state file leaves the governor no baselines to measure from.
    state_ok = (
        not any(r.startswith("STATE_CORRUPT") for r in gov.get("reasons") or [])
        and gov.get("drawdown_pct") is not None
        and gov.get("daily_pnl_cents") is not None
    )
    unavailable = "unavailable (read failed)"
    equity_cell = f"${float(equity.get('equity', 0)):,.2f}" if balance_read else unavailable
    cash_cell = f"${float(equity.get('cash', 0)):,.2f}" if balance_read else unavailable
    n_open = len(equity.get("positions") or [])
    open_cell = (
        f"at least {n_open} (read incomplete)"
        if any(e.startswith("position") for e in errors)
        else str(n_open)
    )
    lines = [
        "## Account (whole account)",
        "",
        "These are **whole-account** figures. If the account is also traded by "
        "hand or by another program, equity, drawdown and day P&L include those "
        "positions too. The edge of the journaled trades is measured below, "
        "from the decision journal against settled outcomes.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Equity | {equity_cell} |",
        f"| Cash | {cash_cell} |",
        f"| Open positions | {open_cell} |",
    ]
    rebase = equity.get("rebase")
    if rebase and balance_read:
        # The governor's peak was re-baselined, so its drawdown restarts near 0.
        # Show the all-time figure too, so the report never hides a drawdown.
        peak = rebase["prior_peak_cents"] / 100
        all_time = (peak - float(equity.get("equity", 0))) / peak * 100
        lines.append(f"| Drawdown from all-time peak (${peak:,.2f}) | {all_time:.1f}% |")
    if gov:
        dd_label = (
            f"Drawdown since governor re-baseline ({rebase['date']})" if rebase
            else "Drawdown from peak"
        )
        if balance_read and state_ok:
            # Without a balance or baselines these would be false.
            lines += [
                f"| {dd_label} | {gov.get('drawdown_pct', 0)}% |",
                f"| Day P&L | {_money(gov.get('daily_pnl_cents', 0) / 100)} |",
            ]
        lines.append(f"| Governor halted | {'YES' if gov.get('halted') else 'no'} |")
    if gov.get("preview"):
        lines += [
            "",
            "_The governor is a read-only preview. It cannot authorize orders, reset the day "
            "or save a new peak. Missing or stale baselines require separate review._",
        ]
    if rebase and balance_read:
        lines += [
            "",
            "_The all-time drawdown includes withdrawals and any trades made "
            "outside the journal, so it is not the journaled strategy's drawdown._",
        ]
    lines.append("")
    return lines


def _verdict_section(edge: Dict[str, Any]) -> List[str]:
    def _metric(m: Optional[Dict[str, Any]]) -> str:
        return f"{m['value']:.4f} (n={m['n']})" if m else "n/a"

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
        details.append(f"| Scored after verification | {edge['n_scored']} |")
        details.append(f"| Disputed outside forward sample | {edge.get('unverified_excluded', 0)} |")
        cash = edge.get("settled_cash")
        if cash:
            stress = cash["net_without_best_event"]
            details.extend([
                f"| Contracts in sample | {cash['units']} |",
                f"| Distinct events | {cash['events'] if cash['events'] is not None else 'unknown'} |",
                f"| Net after fees | {_money(cash['net_dollars'])} |",
                f"| Net without best event | {_money(stress) if stress is not None else 'unknown'} |",
            ])

    coverage = edge.get("forecast_coverage")
    if coverage:
        details.extend([
            f"| Valid forecasts | {coverage['valid']} of {coverage['total']} |",
            f"| Missing forecasts | {coverage['missing']} |",
            f"| Invalid forecasts | {coverage['invalid']} |",
            f"| Invalid outcomes | {coverage['invalid_outcomes']} |",
            f"| Forecasts with an entry price | {coverage['paired']} |",
        ])

    return [
        "## Edge verdict (forward-only)",
        "",
        f"> **{edge.get('verdict', 'n/a')}**",
        "",
        "Scores cover journal entries where the recorded resolution followed the trade. "
        f"{description}A timing check alone cannot establish out-of-sample performance.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Settled trades (journal) | {edge.get('n_settled', 0)} |",
        f"| Settled markets with unassigned buys | {edge.get('unassigned_settlements', 'unchecked')} |",
        f"| {verification} | {edge.get('unverified_outcomes', 'unchecked')} |",
        f"| Forward by timestamp | {edge.get('n_forward', 0)} |",
        *details,
        f"| Quarantined (suspect / unknown) | {edge.get('n_suspect', 0)} / {edge.get('n_unknown', 0)} |",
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
            side_n = d.get("n", 0)
            binary = d.get("binary_n", side_n)
            side_wr = _pct(d.get("wins", 0) / binary) if binary else "n/a"
            lines.append(
                f"| {side.upper()} | {side_n} | {binary} | {side_wr} | {_money(d.get('pnl', 0))} |"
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
            f"| {b.get('bucket')} | {b.get('n')} | "
            f"{_pct(b.get('predicted'))} | {_pct(b.get('actual'))} |"
        )
    lines.append("")
    pair = edge.get("entry_comparison")
    if pair:
        lines += [
            "### Forecast and entry price",
            "",
            f"Both rows use the same {pair['n']} {'trade' if pair['n'] == 1 else 'trades'}. "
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
        "The pre-trade gate the settled record has *earned*: categories the "
        "account provably loses money in are blocked on the next `cli trade` "
        "(the example strategies don't read the policy). It is re-derived "
        "from the whole record each run, so a block lifts if the group's "
        "net P&L returns to break-even.",
        "",
    ]
    if not policy:
        lines += ["_No derived policy yet (run `python cli.py improve`)._", ""]
        return lines
    meta = policy.get("meta") or {}
    lines.append(
        f"Derived from **{meta.get('settled_n', 0)} settled trades** "
        f"on {meta.get('generated_date', '?')}."
    )
    lines.append("")
    blocks = policy.get("blocks") or []
    if blocks:
        lines += ["| Blocked | n | P&L |", "|---|---|---|"]
        for b in blocks:
            lines.append(
                f"| {b.get('dimension')}={b.get('label')} | {b.get('n')} | "
                f"{_money(b.get('pnl', 0))} |"
            )
    else:
        lines.append("_No blocks — no n≥5 group is net-negative._")
    lines.append("")
    haircuts = policy.get("haircuts") or []
    if haircuts:
        lines += ["Overconfidence haircuts:", ""]
        for h in haircuts:
            lines.append(
                f"- band {h.get('band')}: shrink to {_pct(h.get('shrink_to'))} "
                f"(gap {_pct(h.get('gap'))}, n={h.get('n')})"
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
    ``None``.
    """
    lines: List[str] = [
        "# Account Record Report",
        "",
        f"_Generated by `python cli.py report` on {date}._",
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

"""Record report renderer: one markdown page about your own account.

Turns the files the loop already persists (settlements, decision journal,
Edge Policy) plus an optional live account snapshot into one markdown report.
It is a local, private report: nothing is uploaded or published.

Pure / deterministic: ``render_report`` never touches the network, the
filesystem, or the clock — every input (including ``date``) is passed in, so
the output is reproducible and testable. All IO lives in the CLI.
"""

from __future__ import annotations

from datetime import date as calendar_date
from typing import Any, Dict, List, Optional

__all__ = ["render_report"]


def _money(v: Any) -> str:
    """Format a float dollar amount with sign, e.g. ``+$3.10`` / ``-$12.40``."""
    f = float(v)
    sign = "-" if f < 0 else "+"
    return f"{sign}${abs(f):,.2f}"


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
    balance_read = "balance" not in errors and all(
        type(v) in (int, float) and 0 <= v < 2**53
        for v in (equity.get("cash"), equity.get("equity"))
    )
    # A missing, busy or corrupt file leaves no baseline to measure from.
    state_ok = not any(r.startswith("STATE_") for r in gov.get("reasons") or [])
    unavailable = "unavailable (read failed)"
    equity_cell = f"${equity['equity']:,.2f}" if balance_read else unavailable
    cash_cell = f"${equity['cash']:,.2f}" if balance_read else unavailable
    positions = equity.get("positions")
    open_cell = unavailable
    if isinstance(positions, list) and all(isinstance(row, dict) for row in positions):
        open_cell = str(len(positions))
        if any(e.startswith("position") for e in errors):
            open_cell = f"at least {open_cell} (read incomplete)"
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
    rebase = equity.get("rebase") or {}
    if not isinstance(rebase, dict):
        rebase = {}
        state_ok = False
    try:
        prior_date = calendar_date.fromisoformat(rebase["date"]).isoformat()
    except (KeyError, ValueError, TypeError):
        prior_date = None
    old, recent = rebase.get("prior_peak_cents"), gov.get("peak_equity_cents", 0)
    show_prior = (
        prior_date and balance_read and state_ok
        and type(old) is int and 0 < old < 2**53
        and type(recent) is int and 0 <= recent < 2**53
    )
    if show_prior:
        # A new high after a rebase can exceed every prior peak in the audit.
        peak = max(old / 100, recent / 100, equity["equity"])
        all_time = (peak - equity["equity"]) / peak * 100
        lines.append(f"| Drawdown from all-time peak (${peak:,.2f}) | {all_time:.1f}% |")
    if gov:
        dd_label = (
            f"Drawdown since governor re-baseline ({prior_date})" if prior_date
            else "Drawdown from peak"
        )
        if (
            balance_read and state_ok and (not rebase or prior_date)
            and type(gov.get("drawdown_pct")) in (int, float) and 0 <= gov["drawdown_pct"] <= 100
            and type(gov.get("daily_pnl_cents")) is int and abs(gov["daily_pnl_cents"]) < 2**53
        ):
            # Without a balance or baselines these would be false.
            lines += [
                f"| {dd_label} | {gov['drawdown_pct']}% |",
                f"| Day P&L | {_money(gov['daily_pnl_cents'] / 100)} |",
            ]
        lines.append(f"| Governor halted | {'YES' if gov.get('halted') else 'no'} |")
    if show_prior:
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

    return [
        "## Edge verdict (forward-only)",
        "",
        f"> **{edge.get('verdict', 'n/a')}**",
        "",
        "Only *forward-settled* trades — where the market resolved strictly "
        "after the trade — count as out-of-sample evidence. Everything else is "
        "quarantined, never silently counted.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Settled trades (journal) | {edge.get('n_settled', 0)} |",
        f"| Forward-settled (scorable) | {edge.get('n_forward', 0)} |",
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
        "Every settlement Kalshi reports for this account, wins and losses.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Settled markets | {n} |",
        f"| Win rate | {_pct(wr) if wr is not None else 'n/a'} |",
        f"| Net realized P&L | {_money(summary.get('pnl', 0))} |",
        "",
    ]
    by_side = summary.get("by_side") or {}
    if by_side:
        lines += ["| Side held | n | Win rate | P&L |", "|---|---|---|---|"]
        for side, d in sorted(by_side.items()):
            side_n = d.get("n", 0)
            decided = side_n - d.get("undecided", 0)
            side_wr = _pct(d.get("wins", 0) / decided) if decided else "n/a"
            lines.append(
                f"| {side.upper()} | {side_n} | {side_wr} | {_money(d.get('pnl', 0))} |"
            )
        lines.append("")
    return lines


def _calibration_section(edge: Dict[str, Any]) -> List[str]:
    table = edge.get("calibration_table") or []
    if not table:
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
        "| est_prob band | n | Predicted | Actual win rate |",
        "|---|---|---|---|",
    ]
    for b in table:
        lines.append(
            f"| {b.get('bucket')} | {b.get('n')} | "
            f"{_pct(b.get('predicted'))} | {_pct(b.get('actual'))} |"
        )
    lines.append("")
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
        lines.append("_No blocks — no group with ≥5 markets is net-negative._")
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
        "**How this report is made:** `settle` pulls the account's settlements, "
        "`learnings` joins them to the decision journal, `improve` re-derives "
        "the Edge Policy, and `report` renders this page from those files. The "
        "scoring code is `kalshi_toolbox/agent/edge.py` (pure, deterministic, "
        "forward-only gated).",
        "",
    ]
    return "\n".join(lines)

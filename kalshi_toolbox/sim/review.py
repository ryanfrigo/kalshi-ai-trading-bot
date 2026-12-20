"""Self-contained replay reviews. Only explicitly selected aggregate values enter HTML."""

from __future__ import annotations

import json
from importlib.resources import files

from kalshi_toolbox.sim.evidence import MIN_BINARY, MIN_GROUPS, RESAMPLES
from kalshi_toolbox.sim.replay import ReplayResult
from kalshi_toolbox.utils.local_html import lock_inline_script, write_local_html

# Never copy a trade, category, strategy name, journal, path, refusal or timestamp.
FIELDS = (
    "days",
    "halted_days",
    "fills",
    "settled",
    "open",
    "open_cost",
    "closed_pnl",
    "fees",
    "max_drawdown_pct",
    "max_drawdown_with_settlements_pct",
    "settled_contracts",
    "settled_fees",
    "binary_settled",
    "paired_n",
    "entry_days",
    "paired_events",
    "paired_groups",
    "largest_group_n",
    "unlinked_pairs",
    "brier_gain_per_event",
    "brier_model",
    "brier_book",
    "brier_gain",
    "win_rate",
    "avg_price",
    "missing_days",
    "invalid_outcomes",
    "unreadable_snapshots",
    "closed_days",
    "closed_events",
    "pnl_ex_best_day",
    "pnl_ex_best_event",
    "depth_checked",
    "depth_limited",
    "depth_missing",
)


def _series(result: ReplayResult, summary: dict) -> dict:
    series = {key: summary.get(key) for key in FIELDS}
    series["curve"] = [amount for _, amount in result.equity_curve]
    series["interim"] = [list(point) for point in result.settlement_points]
    series["interval"] = summary.get("brier_gain_ci95")
    series["requireDepth"] = int(result.require_depth)
    return series


def render_review(
    runs: list[tuple[ReplayResult, dict]], *, seed: int | None = None, practice: bool = False
) -> str:
    """Keep practice, public demos and private backtests in distinct report files."""
    if len(runs) != (1 if seed is None else 2):
        raise ValueError("Expected one backtest or two generated demo runs")
    if practice and (seed is None or [r.require_depth for r, _ in runs] != [False, True]):
        raise ValueError("Practice needs both generated fill assumptions")
    payload = {
        "seed": seed,
        "practice": int(practice),
        "minPairs": MIN_BINARY,
        "minGroups": MIN_GROUPS,
        "resamples": RESAMPLES,
        "runs": [_series(*run) for run in runs],
    }

    def numeric_only(value):
        if isinstance(value, dict):
            return all(numeric_only(x) for x in value.values())
        if isinstance(value, list):
            return all(numeric_only(x) for x in value)
        return value is None or type(value) in (int, float)

    if not numeric_only(payload):
        raise ValueError("Unexpected non-numeric review data")
    template = files("kalshi_toolbox.sim").joinpath("review.html").read_text(encoding="utf-8")
    mode = "practice" if practice else "demo" if seed is not None else "private"
    template = template.replace("__MODE__", mode)
    html = template.replace(
        "__REVIEW_DATA__", json.dumps(payload, allow_nan=False, separators=(",", ":"))
    )
    return lock_inline_script(html)


def write_review(
    destination: str, runs: list[tuple[ReplayResult, dict]], *, seed=None, practice=False
) -> None:
    """Owner-only file. Refresh a previous review without clobbering other documents."""
    html = render_review(runs, seed=seed, practice=practice)
    write_local_html(destination, html)

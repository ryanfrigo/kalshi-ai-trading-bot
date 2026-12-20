"""Score binary forecasts over a declared sample, independently of policy or trade size."""

from __future__ import annotations

import math
import re

from kalshi_toolbox.agent.learnings import DEFAULT_CALIBRATION_EDGES, calibration_table

_EPS = 1e-15


def binary_result(row: dict) -> bool:
    """Require a recorded boolean. Missing and malformed wins cannot stand for losses."""
    outcome = row.get("outcome")
    return isinstance(outcome, dict) and type(outcome.get("won")) is bool


def _forecast(row: dict) -> bool:
    p = row.get("est_prob")
    # Match the journal writer's inclusive probability range. Check bounds
    # before any float conversion so even huge JSON integers fail safely.
    return type(p) in (int, float) and 0 <= p <= 1


def entry_price(row: dict) -> float | None:
    """Prices may also come from a legacy fixed-point dollar field."""
    price = row.get("price")
    if isinstance(price, str) and re.fullmatch(r"0\.[0-9]{1,24}", price):
        price = float(price)
    if type(price) in (int, float) and 0 < price < 1:
        return float(price)
    return None


def _brier(pairs: list[tuple[float, bool]]) -> float:
    return math.fsum((p - won) ** 2 for p, won in pairs) / len(pairs)


def _loss(pairs: list[tuple[float, bool]], eps: float = _EPS) -> float:
    # Clip the probability assigned to the observed outcome so opposite
    # wrong certainties have the same penalty even when 1-eps rounds to 1.
    observed = (p if won else 1 - p for p, won in pairs)
    return math.fsum(-math.log(min(1 - eps, max(eps, p))) for p in observed) / len(pairs)


def _pairs(records: list[dict]) -> list[tuple[float, bool]]:
    return [
        (r["est_prob"], r["outcome"]["won"]) for r in records if binary_result(r) and _forecast(r)
    ]


def brier_score(records: list[dict]) -> dict | None:
    """Mean squared probability error, one observation per valid labeled forecast."""
    pairs = _pairs(records)
    return {"value": _brier(pairs), "n": len(pairs)} if pairs else None


def log_loss(records: list[dict], eps: float = _EPS) -> dict | None:
    """Mean negative natural log probability of the observed binary outcome."""
    if type(eps) not in (int, float) or not 0 < eps < 0.5:
        raise ValueError("eps must be a number strictly between zero and one half")
    pairs = _pairs(records)
    return {"value": _loss(pairs, eps), "n": len(pairs)} if pairs else None


def forecast_summary(records: list[dict]) -> dict:
    """Keep forecast, label and price coverage distinct from settlement coverage.

    The headline scores use every valid forecast. The entry comparison uses only
    rows that have both values. An entry price may be observed after a decision.
    """
    valid = []
    paired = []
    prices = []
    missing = invalid = bad_label = 0
    for row in records:
        if not binary_result(row):
            bad_label += 1
        elif row.get("est_prob") is None:
            missing += 1
        elif not _forecast(row):
            invalid += 1
        else:
            valid.append(row)
            price = entry_price(row)
            if price is not None:
                paired.append((row["est_prob"], row["outcome"]["won"]))
                prices.append((price, row["outcome"]["won"]))

    # The policy uses its original bands. Reporting also needs [0, 0.50).
    table = calibration_table(valid, edges=(0.0, *DEFAULT_CALIBRATION_EDGES))
    for band in table:
        if band["hi"] < 1:
            band["bucket"] = f"[{band['lo']:.2f},{band['hi']:.2f})"

    all_paired = len(paired) == len(valid)
    forecasts = paired if all_paired else _pairs(valid)
    score = _brier(forecasts) if forecasts else None
    penalty = _loss(forecasts) if forecasts else None
    comparison = None
    if paired:
        comparison = {
            "n": len(paired),
            "forecast_brier": score if all_paired else _brier(paired),
            "entry_brier": _brier(prices),
            "forecast_log_loss": penalty if all_paired else _loss(paired),
            "entry_log_loss": _loss(prices),
        }
    return {
        "forecast_coverage": {
            "total": len(records),
            "valid": len(valid),
            "missing": missing,
            "invalid": invalid,
            "invalid_outcomes": bad_label,
            "paired": len(paired),
        },
        "brier": {"value": score, "n": len(valid)} if valid else None,
        "log_loss": {"value": penalty, "n": len(valid)} if valid else None,
        "calibration_table": table,
        "entry_comparison": comparison,
    }

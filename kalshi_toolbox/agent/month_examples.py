"""Three complete, invented months. No source files, settings or account data."""

import calendar
import json
from datetime import date, timedelta


def _event(at: str, kind: str, ident: str, ticker: str, fee: str, **terms) -> dict:
    return dict(at=at, type=kind, id=ident, ticker=ticker, fee_cost=fee, **terms)


def _month(
    number: int,
    checkpoints: dict[int, tuple[str, dict]],
    events: list[dict],
    flows: dict[int, dict] | None = None,
) -> str:
    """Use stated closing controls. Never derive the checked balances from the fills."""
    opening = date(2032, number, 1)
    rows = []
    cash, held = checkpoints[1]
    pending = 0
    for i in range(calendar.monthrange(opening.year, number)[1] + 1):
        day = opening + timedelta(days=i)
        cash, held = checkpoints.get(i + 1, (cash, held))
        rows.append(
            dict(
                type="checkpoint",
                at=f"{day}T00:00:00Z",
                scope="fiction",
                verified=True,
                cash=cash,
                positions=held,
                mark_policy="fictional-bid",
                events=pending,
                flow_after=(flows or {}).get(i + 1),
            )
        )
        active = [r for r in events if r["at"].startswith(day.isoformat())]
        pending = len(active)
        rows.extend(dict(r, scope="fiction") for r in active)
    return "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)


def _held(ticker: str, size: str, mark: str) -> dict:
    return {ticker: dict(position_fp=size, mark_dollars=mark)}


def examples() -> dict[str, str]:
    """A deposit, a losing settlement, a withdrawal and a partial exit."""
    return {
        "2032-01": _month(
            1,
            {
                1: ("100", {}),
                2: ("94.90", _held("ALPHA", "10", "0.80")),
                3: ("94.90", _held("ALPHA", "10", "0.70")),
                4: ("144.90", _held("ALPHA", "10", "0.60")),
            },
            [
                _event(
                    "2032-01-01T12:00:00Z",
                    "fill",
                    "f1",
                    "ALPHA",
                    "0.10",
                    order_id="o1",
                    book_side="bid",
                    count_fp="10",
                    yes_price_dollars="0.50",
                )
            ],
            {3: {"id": "deposit", "amount": "50"}},
        ),
        "2032-02": _month(
            2,
            {
                1: ("144.90", _held("ALPHA", "10", "0.60")),
                2: ("144.90", _held("ALPHA", "10", "0.30")),
                3: ("144.90", {}),
                4: ("94.90", {}),
            },
            [
                _event(
                    "2032-02-02T12:00:00Z",
                    "settlement",
                    "s1",
                    "ALPHA",
                    "0",
                    result="no",
                    position_fp="10",
                    revenue="0",
                )
            ],
            {3: {"id": "withdrawal", "amount": "-50"}},
        ),
        "2032-03": _month(
            3,
            {
                1: ("94.90", {}),
                2: ("91.85", _held("BETA", "5", "0.70")),
                3: ("93.33", _held("BETA", "3", "0.75")),
                4: ("96.35", {}),
            },
            [
                _event(
                    "2032-03-01T12:00:00Z",
                    "fill",
                    "f2",
                    "BETA",
                    "0.05",
                    order_id="o2",
                    book_side="bid",
                    count_fp="5",
                    yes_price_dollars="0.60",
                ),
                _event(
                    "2032-03-02T12:00:00Z",
                    "fill",
                    "f3",
                    "BETA",
                    "0.02",
                    order_id="o3",
                    book_side="ask",
                    count_fp="2",
                    yes_price_dollars="0.75",
                ),
                _event(
                    "2032-03-03T12:00:00Z",
                    "settlement",
                    "s2",
                    "BETA",
                    "0",
                    result="yes",
                    position_fp="3",
                    revenue="3",
                ),
                dict(at="2032-03-03T16:00:00Z", type="rebate", id="rebate", amount="0.02"),
            ],
        ),
    }

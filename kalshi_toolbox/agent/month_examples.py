"""Three complete, invented months. No source files, settings or account data."""

import calendar
import json
from datetime import date, datetime, timedelta, timezone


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


def examples(*, corrected: bool = False) -> dict[str, str]:
    """A deposit, a losing settlement, a withdrawal and a partial exit."""
    return {
        "2032-01": _month(
            1,
            {
                1: ("100", {}),
                2: ("94.90", _held("ALPHA", "10", "0.90" if corrected else "0.80")),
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


def receipt_examples(*, conflict: bool = False) -> dict[str, str]:
    """Independent page fixtures. Each active month matches when checked alone."""
    cutoff = dict(source="cutoff", scope="fiction", trades_created_ts="2032-02-15T00:00:00Z")

    def receipt(n, request, ticker, day, side, qty, price, fee):
        return dict(
            fill_id=f"f{n}",
            order_id=f"o{n}",
            client_order_id=request,
            ticker=ticker,
            book_side=side,
            count_fp=qty,
            yes_price_dollars=price,
            fee_cost=fee,
            created_time=f"2032-{day}T12:00:00Z",
            subaccount_number=0,
            exchange_index=0,
        )

    def pages(number, **sources):
        def boundary(i):
            return int(datetime(2032, i, 1, tzinfo=timezone.utc).timestamp())

        query = dict(min_ts=boundary(number), max_ts=boundary(number + 1), subaccount=0, limit=100)
        rows = [cutoff]
        for source, fills in sources.items():
            rows.append(
                dict(
                    source=source,
                    scope="fiction",
                    query=query,
                    response=dict(fills=fills, cursor=""),
                )
            )
        rows.append(cutoff)
        return "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)

    return {
        "2032-01": pages(
            1,
            historical=[
                receipt(1, "r1", "ALPHA", "01-01", "bid", "10.00", "0.50", "0.10"),
            ],
        ),
        "2032-02": pages(2, historical=[], portfolio=[]),
        "2032-03": pages(
            3,
            portfolio=[
                receipt(
                    2, "r1" if conflict else "r2", "BETA", "03-01", "bid", "5.00", "0.60", "0.05"
                ),
                receipt(3, "r3", "BETA", "03-02", "ask", "2.00", "0.75", "0.02"),
            ],
        ),
    }

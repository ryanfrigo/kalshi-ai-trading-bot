"""Fixed receipts for the fictional ledger. No file access, credentials or network."""
import json

from kalshi_toolbox.agent.activity_example import DEMO


def fictional_pages(*, missing_page: bool = False) -> str:
    """Independent fictional receipts, including one fill seen in both sources."""

    def fill(i, order, ticker, book, quantity, price, fee, hour):
        return dict(
            fill_id=f"f{i}",
            order_id=f"o{order}",
            ticker=ticker,
            book_side=book,
            count_fp=quantity,
            yes_price_dollars=price,
            fee_cost=fee,
            created_time=f"2026-01-01T{hour:02d}:00:00Z",
            subaccount_number=0,
            exchange_index=0,
        )

    def page(source, fills, cursor="", next_cursor=""):
        query = dict(min_ts=1767225600, max_ts=1767355200, limit=2, subaccount=0)
        if cursor:
            query["cursor"] = cursor
        return dict(
            scope="fiction",
            source=source,
            query=query,
            response=dict(fills=fills, cursor=next_cursor),
        )

    first = fill(1, 1, "RED", "bid", "1.5", "0.4", "0.0100", 1)
    second = fill(2, 1, "RED", "bid", "0.5", "0.41", "0.0050", 1)
    shared = fill(3, 2, "BLUE", "ask", "1", "0.5", "0.01", 2)
    final = fill(4, 3, "RED", "ask", "0.50", "0.56", "0.01", 16)
    cutoff = dict(scope="fiction", source="cutoff", trades_created_ts="2026-01-01T02:00:00.001Z")
    rows = [
        cutoff,
        page("historical", [shared, second], next_cursor="next"),
        page("historical", [first], "next"),
        page("portfolio", [final, shared]),
        cutoff,
    ]
    if missing_page:
        del rows[2]  # The first page still promises another historical page.
    return "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)


def swapped_fees() -> str:
    rows = [json.loads(line) for line in DEMO.splitlines()]
    rows[1]["fee_cost"], rows[2]["fee_cost"] = rows[2]["fee_cost"], rows[1]["fee_cost"]
    return "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)

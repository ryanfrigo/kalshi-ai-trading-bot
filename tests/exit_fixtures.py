"""V2 responses for fake clients. By default the simulated sell executes at its limit."""


def sell_response(request, filled=None, *, ioc=None, oid="o1"):
    if ioc is None:
        ioc = request.get("reduce_only", False)
    count = request["count"]
    if filled is None:
        filled = count
    order = {
        "order_id": oid,
        "client_order_id": request["client_order_id"],
        "fill_count": f"{filled:.2f}",
        "remaining_count": f"{0 if ioc else count-filled:.2f}",
    }
    if filled:
        yes = request["yes_price"] if request["side"] == "yes" else 100 - request["no_price"]
        order.update(average_fill_price=f"{yes / 100:.4f}", average_fee_paid="0.01")
    return {"order": order, **({"reduce_only_ioc": True} if ioc else {})}


def legacy_fills(*quantities, ticker="RX-1", oid="o1"):
    """Script separate timed executions for the earlier ID-only YES sale fixtures."""

    async def page(method, path, params):
        assert method == "GET" and params["ticker"] == ticker and params["subaccount"] == 0
        if path == "/trade-api/v2/historical/fills":
            return {"cursor": "", "fills": []}
        assert path == "/trade-api/v2/portfolio/fills" and params["order_id"] == oid
        return {
            "cursor": "",
            "fills": [
                dict(
                    fill_id=f"f{i}",
                    trade_id=f"f{i}",
                    order_id=oid,
                    ticker=ticker,
                    book_side="ask",
                    yes_price_dollars="0.60",
                    no_price_dollars="0.40",
                    count_fp=f"{count:.2f}",
                    is_taker=True,
                    fee_cost="0.01",
                    created_time=f"2026-01-01T00:00:{i:02d}Z",
                )
                for i, count in enumerate(quantities, 1)
                if count
            ],
        }

    return page

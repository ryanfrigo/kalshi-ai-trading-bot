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

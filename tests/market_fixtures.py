"""Fictional binary market with internally consistent wire prices and sizes."""

from decimal import Context, Decimal


def active_market(ticker="DEMO-ABC", *, bid="0.4800", ask="0.5000", **changes):
    math = Context(prec=12)
    return dict(
        {
            "ticker": ticker,
            "event_ticker": "DEMO",
            "title": "Will the fictional ferry be early?",
            "rules_primary": "Use the harbor clock.",
            "status": "active",
            "market_type": "binary",
            "notional_value_dollars": "1.0000",
            "open_time": "2000-01-01T00:00:00Z",
            "close_time": "2099-01-01T00:00:00Z",
            "latest_expiration_time": "2099-01-02T00:00:00Z",
            "yes_bid_dollars": bid,
            "yes_ask_dollars": ask,
            "no_bid_dollars": str(math.subtract(1, Decimal(ask))),
            "no_ask_dollars": str(math.subtract(1, Decimal(bid))),
            "yes_bid_size_fp": "12.50",
            "yes_ask_size_fp": "20.25",
        },
        **changes,
    )


def bid_book(market):
    """Matching one-level depth for a fully specified fictional active market."""
    return {
        "ticker": market["ticker"],
        "orderbook_fp": {
            "yes_dollars": [[market["yes_bid_dollars"], market["yes_bid_size_fp"]]],
            "no_dollars": [[market["no_bid_dollars"], market["yes_ask_size_fp"]]],
        },
    }


def with_bids(ticker, *, yes=0, no=0):
    """Specify the two held-side bids in cents, leaving a one-cent spread by default."""
    if not yes and no:
        yes = 99 - no
    if not no:
        no = 99 - yes
    return active_market(ticker, bid=f"{yes / 100:.4f}", ask=f"{(100 - no) / 100:.4f}")

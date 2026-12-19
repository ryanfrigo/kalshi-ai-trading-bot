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

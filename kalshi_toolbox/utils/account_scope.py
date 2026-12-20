"""Check explicit partition metadata on primary-account evidence.

Omitted fields are supported for legacy replies. These checks cannot identify
the account behind a key or prove who owns an order or holding.
"""


def require_primary_subaccount(row: dict) -> None:
    """The account report compares exchange partitions independently."""
    for key in ("subaccount_number", "subaccount"):
        value = row.get(key, 0)
        if type(value) is not int or value != 0:
            raise ValueError("primary account only")


def require_primary(row: dict) -> None:
    """The default order client cannot certify another exchange partition."""
    require_primary_subaccount(row)
    exchange = row.get("exchange_index", 0)
    if type(exchange) is not int or exchange != 0:
        raise ValueError("unexpected exchange")

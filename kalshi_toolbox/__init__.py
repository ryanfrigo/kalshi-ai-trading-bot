"""Kalshi toolbox: building blocks for Kalshi strategies and agents.

The common entry points are importable from the package root::

    from kalshi_toolbox import KalshiClient, RiskGovernor, place_guarded_order

They load on first use, so importing the package reads no configuration.
"""

from importlib import import_module

_EXPORTS = {
    "KalshiClient": "kalshi_toolbox.clients.kalshi_client",
    "KalshiAPIError": "kalshi_toolbox.clients.kalshi_client",
    "KalshiWebSocket": "kalshi_toolbox.clients.kalshi_ws",
    "RiskGovernor": "kalshi_toolbox.risk.risk_governor",
    "account_brief": "kalshi_toolbox.agent.toolbelt",
    "place_guarded_order": "kalshi_toolbox.agent.toolbelt",
    "close_position": "kalshi_toolbox.agent.toolbelt",
    "edge_report": "kalshi_toolbox.agent.edge",
    "best_book": "kalshi_toolbox.utils.orderbook",
    "taker_fee": "kalshi_toolbox.utils.fees",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name in _EXPORTS:
        return getattr(import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

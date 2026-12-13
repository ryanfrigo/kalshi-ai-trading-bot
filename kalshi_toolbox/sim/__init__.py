"""A simulated exchange and a replay engine.

``SimExchange`` stands in for ``KalshiClient`` so the real guard stack
(governor, Edge Policy, position and cash caps, journal) can run against
recorded or generated market snapshots. ``replay`` drives a ``decide``
function through those snapshots day by day.
"""
from kalshi_toolbox.sim.exchange import SimExchange
from kalshi_toolbox.sim.replay import ReplayResult, format_report, replay, summarize

__all__ = ["SimExchange", "ReplayResult", "replay", "summarize", "format_report"]

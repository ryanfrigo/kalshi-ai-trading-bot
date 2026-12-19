"""Generated markets for the no-keys demo. Nothing here is Kalshi data.

Each market has a hidden true probability. Its price is that probability plus a
persistent error and daily noise, with a 2-cent spread. The row also carries
``model_prob``: a noisy reading of the truth, standing in for a model that is
better than the price. The demo strategy trades the gap; a real strategy has to
earn that gap, and most do not.
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from kalshi_toolbox.utils.fees import taker_fee

CATEGORIES = ("Demo weather", "Demo sports", "Demo economics", "Demo politics")
START = datetime(2030, 1, 1, 15, 0, tzinfo=timezone.utc)
MIN_EDGE = 0.05
COUNT = 10


def _clip(x: float, lo: float = 0.03, hi: float = 0.97) -> float:
    return max(lo, min(hi, x))


def demo_days(seed: int = 6, n_days: int = 30, n_markets: int = 80
              ) -> Tuple[List[Tuple[datetime, List[Dict[str, Any]]]], Dict[str, Dict[str, Any]]]:
    """(days, outcomes) for ``replay``: deterministic for a given seed."""
    rng = random.Random(seed)
    markets = []
    for i in range(n_markets):
        opens = rng.randint(0, max(0, n_days - 6))
        markets.append({
            "ticker": f"DEMO-{i + 1:03d}",
            "cat": CATEGORIES[i % len(CATEGORIES)],
            "p": rng.uniform(0.08, 0.92),
            "error": rng.gauss(0.0, 0.07),
            "model_noise": rng.gauss(0.0, 0.03),
            "opens": opens,
            "closes": opens + rng.randint(4, 12),
            "volume": rng.randint(500, 50000),
        })

    days = []
    for d in range(n_days):
        now = START + timedelta(days=d)
        rows = []
        for m in markets:
            if not m["opens"] <= d < m["closes"]:
                continue
            mid = round(_clip(m["p"] + m["error"] + rng.gauss(0.0, 0.015)), 2)
            yes_bid, yes_ask = round(mid - 0.01, 2), round(mid + 0.01, 2)
            rows.append({
                "ts": now.isoformat(), "ticker": m["ticker"], "cat": m["cat"],
                "event_ticker": m["ticker"],  # Distinct generated outcome per market.
                "yes_bid": yes_bid, "yes_ask": yes_ask,
                "no_bid": round(1 - yes_ask, 2), "no_ask": round(1 - yes_bid, 2),
                "last": mid, "vol24": float(m["volume"] // 10), "vol": float(m["volume"]),
                "oi": float(m["volume"] // 2),
                "close": (START + timedelta(days=m["closes"])).isoformat(),
                "model_prob": round(_clip(m["p"] + m["model_noise"]), 3),
            })
        days.append((now, rows))

    outcomes = {
        m["ticker"]: {"yes_value": 1.0 if rng.random() < m["p"] else 0.0,
                      "settled_ts": (START + timedelta(days=m["closes"])).isoformat()}
        for m in markets
    }
    return days, outcomes


def demo_decide(market: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Buy the side whose ask is at least MIN_EDGE below the model, net of the taker fee."""
    p_yes = market["model_prob"]
    for side, p_win, ask in (("yes", p_yes, market["yes_ask"]), ("no", 1 - p_yes, market["no_ask"])):
        edge = p_win - ask - taker_fee(COUNT, ask) / COUNT
        if edge >= MIN_EDGE:
            return {"side": side, "est_prob": round(p_win, 3), "count": COUNT,
                    "rationale": f"demo: model {p_win:.2f} vs ask {ask:.2f}, net edge {edge:+.3f}"}
    return None

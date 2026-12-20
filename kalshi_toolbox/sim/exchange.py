"""An in-memory exchange with the parts of the KalshiClient surface the guard stack uses.

Model, stated plainly:
  * One snapshot per market per step. A buy can fill only at that snapshot's ask
    if the limit price reaches it. Nothing rests.
  * Every fill pays the taker fee.
  * Default fills assume sufficient size. require_depth limits fills to the
    remaining displayed whole contracts on that level in the snapshot.
  * A position is held until its market settles or it is sold at the bid.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Optional

from kalshi_toolbox.clients.kalshi_client import KalshiAPIError
from kalshi_toolbox.data.outcomes import checked_outcome
from kalshi_toolbox.data.snapshot import OUTCOME_FIELDS
from kalshi_toolbox.utils.balances import fixed_amount, fixed_count, money_math
from kalshi_toolbox.utils.fees import affordable_contracts, taker_fee_cents
from kalshi_toolbox.utils.order_evidence import identifier

POSITIONS_PATH = "/trade-api/v2/portfolio/positions"


def starting_cash_cents(cash: object) -> int:
    """Require positive whole cents that stay distinguishable in a dollar report."""
    if type(cash) in (int, float, Decimal):
        amount = Decimal(str(cash)) if type(cash) is float else Decimal(cash)
        if amount.is_finite() and amount >= Decimal("0.01") and math.ulp(float(amount)) <= 0.01:
            units, scale = amount.as_integer_ratio()
            cents, remainder = divmod(units * 100, scale)
            if remainder == 0:
                return cents
    raise ValueError("Initial cash must be positive and reportable in whole cents")


def parse_ts(value) -> datetime:
    """An aware UTC datetime from a datetime or an ISO string (``Z`` allowed)."""
    if isinstance(value, datetime):
        dt = value
    else:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _cents(price: Optional[float], *, ask: bool = False) -> Optional[int]:
    """Cross or mark at a conservative whole cent. Never improve the recorded book."""
    try:
        p = fixed_amount(str(price))
    except ValueError:
        return None
    if not 0 < p < 1:
        return None
    scaled = money_math().multiply(p, 100)
    c = int(scaled.to_integral_value(rounding=ROUND_CEILING if ask else ROUND_FLOOR))
    return c if 1 <= c <= 99 else None


def _mark(row: Dict[str, Any], side: str) -> int:
    """What a held contract is worth now, in cents: the bid, and 0 when there is none."""
    try:
        bid = fixed_amount(str(row.get(f"{side}_bid")))
    except ValueError:
        return 0
    return int(money_math().multiply(100, bid)) if bid <= 1 else 0


def _available_size(row: dict, bid_side: str) -> int | None:
    """A YES bid is the same liquidity as the complementary NO ask and vice versa.

    https://docs.kalshi.com/getting_started/orderbook_responses
    """
    ask_side = "no" if bid_side == "yes" else "yes"
    size_key = "yes_bid_size_fp" if bid_side == "yes" else "yes_ask_size_fp"
    try:
        bid = fixed_amount(str(row[f"{bid_side}_bid"]))
        ask = fixed_amount(str(row[f"{ask_side}_ask"]))
        other_ask = row.get(f"{bid_side}_ask")
        if not 0 < bid < 1 or money_math().add(bid, ask) != 1:
            return None
        if other_ask and fixed_amount(str(other_ask)) < bid:
            return None
        return int(fixed_count(row[size_key]))
    except (KeyError, ValueError):
        return None


class SimExchange:
    def __init__(self, cash: float = 1000.0, *, require_depth: bool = False):
        if type(require_depth) is not bool:
            raise ValueError("require_depth must be a boolean")
        self.require_depth = require_depth
        self._remaining: dict[tuple[str, str], int | None] = {}
        self.depth_checked = self.depth_limited = self.depth_missing = 0
        self.cash_cents = starting_cash_cents(cash)
        self.now: Optional[datetime] = None
        self.markets: Dict[str, Dict[str, Any]] = {}
        self.positions: Dict[str, Dict[str, Any]] = {}
        self.closed: List[Dict[str, Any]] = []
        self.fees_cents = 0
        self._orders = 0

    # ---- driving the simulation -------------------------------------------------

    def load_day(self, now, rows: Iterable[Dict[str, Any]]) -> None:
        """Make ``rows`` the current market snapshot and refresh the marks of held positions.

        A held market with no bid is marked at 0. One that is missing from the
        snapshot keeps its last mark. If a ticker appears twice, the last row wins.
        """
        markets = {}
        for row in rows:
            if not OUTCOME_FIELDS.isdisjoint(row):
                raise ValueError("Outcome field in replay input")
            if row.get("ticker"):
                markets[row["ticker"]] = row
        self.now = parse_ts(now)
        self.markets = markets
        self._remaining.clear()
        for ticker, pos in self.positions.items():
            row = self.markets.get(ticker)
            if row is not None:
                pos["mark_cents"] = _mark(row, pos["side"])

    def settle(self, outcomes: Dict[str, Dict[str, Any]], final: bool = False) -> List[Dict[str, Any]]:
        """Pay out every held position whose market has settled by ``now``
        (or, with ``final``, every position with a known outcome)."""
        trades, _ = self.settle_with_equity(outcomes, final)
        return trades

    def settle_with_equity(
        self, outcomes: dict[str, dict], final: bool = False,
    ) -> tuple[list[dict], list[tuple[datetime, int]]]:
        """Return trades and one equity observation in cents per distinct payout time.

        Call before loading the next quotes. Unsettled lots keep their previous
        marks until the next snapshot. No order or new quote is simulated here.
        """
        # Stage the batch first. One malformed receipt must never leave an
        # earlier credit applied or a position removed without proceeds.
        pending = []
        ctx = money_math()
        for ticker, pos in self.positions.items():
            if ticker not in outcomes:
                continue
            outcome = checked_outcome(ticker, outcomes[ticker])
            settled = parse_ts(outcome["settled_ts"])
            if settled <= parse_ts(pos["opened"]):
                raise ValueError("Settlement must follow entry")
            if not final and settled > self.now:
                continue
            yes = Decimal(str(outcome["yes_value"]))
            value = yes if pos["side"] == "yes" else ctx.subtract(1, yes)
            # Simulation assumption: round the total nonnegative cash credit
            # down once per held lot, without binary floating-point subtraction.
            payout = int(ctx.multiply(value, pos["count"] * 100))
            binary = outcome["result"] != "scalar" and value in (0, 1)
            pending.append((settled, ticker, outcome["settled_ts"], payout, bool(value) if binary else None))

        done = []
        points = []
        equity = self.equity_cents()
        for stamp, ticker, when, payout, won in sorted(pending, key=lambda item: item[0]):
            pos = self.positions.pop(ticker)
            self.cash_cents += payout
            equity += payout - pos["count"] * pos["mark_cents"]
            if points and stamp == points[-1][0]:
                points[-1] = (stamp, equity)
            else:
                points.append((stamp, equity))
            trade = self._closed_trade(ticker, pos, payout, "settled", when)
            trade["won"] = won
            done.append(trade)
        return done, points

    def _closed_trade(self, ticker, pos, proceeds_cents, how, when) -> Dict[str, Any]:
        trade = {
            "ticker": ticker, "side": pos["side"], "count": pos["count"],
            "price": pos["cost_cents"] / pos["count"] / 100.0,
            "cost": pos["cost_cents"] / 100.0, "fee": pos["fee_cents"] / 100.0,
            "proceeds": proceeds_cents / 100.0,
            "pnl": (proceeds_cents - pos["cost_cents"] - pos["fee_cents"]) / 100.0,
            "opened": pos["opened"], "closed": str(when), "how": how,
            "category": pos["category"],
            "event_ticker": pos.get("event_ticker"),
        }
        self.closed.append(trade)
        return trade

    def equity_cents(self) -> int:
        return self.cash_cents + sum(p["count"] * p["mark_cents"] for p in self.positions.values())

    # ---- the KalshiClient surface ----------------------------------------------

    async def get_balance(self) -> Dict[str, Any]:
        return {"balance": self.cash_cents, "portfolio_value": self.equity_cents() - self.cash_cents}

    def replay_ask(self, ticker: str, side: str):
        """Validate against the snapshot clock. The fill model checks available size."""
        row = self.markets.get(ticker)
        if (self.now is None or not row or row.get("ticker") != ticker
                or row.get("market_ticker", ticker) != ticker or side not in ("yes", "no")
                or parse_ts(row.get("close")) <= self.now):
            raise ValueError("Invalid replay market")
        yes = fixed_amount(str(row.get("yes_ask")))
        no = fixed_amount(str(row.get("no_ask")))
        ask = yes if side == "yes" else no
        if not 0 < ask < 1 or min(yes, no) >= fixed_amount("0.99"):
            raise ValueError("Invalid replay ask")
        return ask

    async def get_market(self, ticker: str) -> Dict[str, Any]:
        row = self.markets.get(identifier(ticker))
        if row is None:
            raise KalshiAPIError("sim: market is not in the current snapshot", status_code=404)
        return {"market": {
            "ticker": ticker, "status": "active", "category": row.get("cat", ""),
            "close_time": row.get("close", ""),
            **{f"{k}_dollars": float(row.get(k) or 0) for k in ("yes_bid", "yes_ask", "no_bid", "no_ask")},
        }}

    async def get_orderbook(self, ticker: str, depth: int = 10) -> Dict[str, Any]:
        row = (await self.get_market(ticker))["market"]
        levels = {}
        for name in ("yes", "no"):
            remaining = self._level(ticker, name) if self.require_depth else 1_000_000
            price = row[name + "_bid_dollars"]
            levels[name + "_dollars"] = (
                [[format(Decimal(str(price)), "f"), f"{remaining}.00"]]
                if remaining and 0 < price < 1 else []
            )
        return {"orderbook_fp": levels}

    async def get_positions(self, ticker: Optional[str] = None, **_) -> Dict[str, Any]:
        rows = [{
            "ticker": t,
            "position_fp": f"{p['count'] if p['side'] == 'yes' else -p['count']:.2f}",
            "market_exposure_dollars": f"{p['cost_cents'] / 100:.2f}",
            "total_traded_dollars": f"{p['cost_cents'] / 100:.2f}",
        } for t, p in self.positions.items() if ticker is None or t == ticker]
        return {"market_positions": rows, "event_positions": [], "cursor": ""}

    async def get_orders(self, **_) -> Dict[str, Any]:
        return {"orders": [], "cursor": ""}

    async def _make_authenticated_request(self, method: str, endpoint: str, params=None, **_):
        if method == "GET" and endpoint == POSITIONS_PATH:
            return await self.get_positions(ticker=(params or {}).get("ticker"))
        raise KalshiAPIError(f"sim: {method} {endpoint} is not simulated", status_code=404)

    async def place_order(self, ticker: str, side: str, action: str, count: int,
                          type_: str = "limit", yes_price: Optional[int] = None,
                          no_price: Optional[int] = None, client_order_id: str | None = None,
                          **unsupported) -> Dict[str, Any]:
        """Validate the entire simulated instruction before consuming cash or depth."""
        if unsupported or side not in ("yes", "no") or action not in ("buy", "sell"):
            raise ValueError("Unsupported simulated order")
        if type(count) is not int or count < 1:
            raise ValueError("Simulated count must be a positive whole number")
        limit, opposite = (yes_price, no_price) if side == "yes" else (no_price, yes_price)
        if opposite is not None or type_ not in ("limit", "market"):
            raise ValueError("Unexpected simulated order type or price")
        # A market order may carry a protective cap. Honor it on either side.
        if (type_ == "limit" or limit is not None) and (type(limit) is not int or not 1 <= limit <= 99):
            raise ValueError("Simulated limit must be 1 to 99 whole cents on the selected side")
        row = self.markets.get(identifier(ticker))
        if row is None:
            raise KalshiAPIError("sim: market is not in the current snapshot", status_code=404)
        fill = self._buy if action == "buy" else self._sell
        filled = fill(ticker, row, side, count, limit)
        self._orders += 1
        # Replay consumes visible depth once and never maintains a resting
        # order. A partial fill cancels the remainder on this snapshot.
        return {"order": {"order_id": f"SIM-{self._orders}",
                          "status": "executed" if filled == count and filled else "canceled",
                          "remaining_count_fp": "0.00", "fill_count_fp": f"{filled:.2f}"}}

    def _level(self, ticker: str, bid_side: str) -> int | None:
        key = ticker, bid_side
        if key not in self._remaining:
            self._remaining[key] = _available_size(self.markets[ticker], bid_side)
        return self._remaining[key]

    def _consume(self, ticker: str, bid_side: str, count: int) -> int:
        if not self.require_depth or count < 1:
            return count
        self.depth_checked += 1
        available = self._level(ticker, bid_side)
        if available is None:
            self.depth_missing += 1
            return 0
        if available < count:
            self.depth_limited += 1
        filled = min(count, available)
        self._remaining[ticker, bid_side] = available - filled
        return filled

    def _buy(self, ticker, row, side, count, limit) -> int:
        ask = _cents(row.get(f"{side}_ask"), ask=True)
        held = self.positions.get(ticker)
        if ask is None or count < 1 or (held and held["side"] != side):
            return 0
        if limit is not None and limit < ask:
            return 0

        count = min(count, affordable_contracts(self.cash_cents, ask))
        count = self._consume(ticker, "no" if side == "yes" else "yes", count)
        if count < 1:
            return 0
        fee = taker_fee_cents(count, ask)
        self.cash_cents -= count * ask + fee
        self.fees_cents += fee
        if held:
            held["count"] += count
            held["cost_cents"] += count * ask
            held["fee_cents"] += fee
        else:
            self.positions[ticker] = {
                "side": side, "count": count, "cost_cents": count * ask, "fee_cents": fee,
                "mark_cents": _mark(row, side),
                "opened": self.now.isoformat() if self.now else "", "category": row.get("cat", ""),
                "event_ticker": row.get("event_ticker"),
            }
        return count

    def _sell(self, ticker, row, side, count, limit) -> int:
        held = self.positions.get(ticker)
        bid = _cents(row.get(f"{side}_bid"))
        if not held or held["side"] != side or bid is None:
            return 0
        if limit is not None and limit > bid:
            return 0
        count = self._consume(ticker, side, min(count, held["count"]))
        if count < 1:
            return 0
        fee = taker_fee_cents(count, bid)
        self.cash_cents += count * bid - fee
        self.fees_cents += fee
        # Allocate in whole cents, ties to even. Leave the exact remainder on the open lot.
        share = Fraction(count, held["count"])
        part = {**held, "count": count, "cost_cents": round(held["cost_cents"] * share),
                "fee_cents": round(held["fee_cents"] * share) + fee}
        self._closed_trade(ticker, part, count * bid, "sold", self.now.isoformat() if self.now else "")
        if count == held["count"]:
            del self.positions[ticker]
        else:
            held["count"] -= count
            held["cost_cents"] -= part["cost_cents"]
            held["fee_cents"] -= part["fee_cents"] - fee
        return count

    async def close(self) -> None:
        return None

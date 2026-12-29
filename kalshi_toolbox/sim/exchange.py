"""An in-memory exchange with the parts of the KalshiClient surface the guard stack uses.

Model, stated plainly:
  * One snapshot per market per step. A buy fills in full at that snapshot's ask
    if the limit price reaches it, and otherwise does not fill at all. Nothing rests.
  * Every fill pays the taker fee.
  * There is no depth: the book is assumed to hold any size at the best price.
  * A position is held until its market settles or it is sold at the bid.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from kalshi_toolbox.clients.kalshi_client import KalshiAPIError
from kalshi_toolbox.utils.fees import taker_fee

POSITIONS_PATH = "/trade-api/v2/portfolio/positions"


def parse_ts(value) -> datetime:
    """An aware UTC datetime from a datetime or an ISO string (``Z`` allowed)."""
    if isinstance(value, datetime):
        dt = value
    else:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def closed_at(row: Dict[str, Any], now: datetime) -> bool:
    """Use replay time. Legacy snapshots sometimes omit the close column."""
    close = row.get("close")
    if close is None or close == "":
        return False
    try:
        return parse_ts(close) <= now
    except (TypeError, ValueError, OverflowError):
        return True


def _cents(price: Optional[float]) -> Optional[int]:
    """A price in dollars as whole cents, or None unless it is strictly between 0 and 1."""
    if price is None:
        return None
    c = int(round(float(price) * 100))
    return c if 1 <= c <= 99 else None


def _mark(row: Dict[str, Any], side: str) -> int:
    """What a held contract is worth now, in cents: the bid, and 0 when there is none."""
    try:
        cents = int(round(float(row.get(f"{side}_bid") or 0) * 100))
    except (TypeError, ValueError):
        return 0
    return max(0, min(100, cents))


class SimExchange:
    def __init__(self, cash: float = 1000.0):
        self.cash_cents = int(round(cash * 100))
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
        self.now = parse_ts(now)
        self.markets = {r["ticker"]: r for r in rows if r.get("ticker")}
        for ticker, pos in self.positions.items():
            row = self.markets.get(ticker)
            if row is not None:
                pos["mark_cents"] = _mark(row, pos["side"])

    def settle(self, outcomes: Dict[str, Dict[str, Any]], final: bool = False) -> List[Dict[str, Any]]:
        """Pay out every held position whose market has settled by ``now``
        (or, with ``final``, every position with a known outcome)."""
        done = []
        for ticker in list(self.positions):
            outcome = outcomes.get(ticker)
            if not outcome:
                continue
            if not final and parse_ts(outcome["settled_ts"]) > self.now:
                continue
            pos = self.positions.pop(ticker)
            yes_value = float(outcome["yes_value"])
            per_contract = yes_value if pos["side"] == "yes" else 1.0 - yes_value
            payout = int(round(pos["count"] * per_contract * 100))
            self.cash_cents += payout
            trade = self._closed_trade(ticker, pos, payout, "settled", outcome["settled_ts"])
            # A fractional payout is neither a win nor a loss.
            trade["won"] = per_contract == 1.0 if per_contract in (0.0, 1.0) else None
            done.append(trade)
        return done

    def _closed_trade(self, ticker, pos, proceeds_cents, how, when) -> Dict[str, Any]:
        trade = {
            "ticker": ticker, "side": pos["side"], "count": pos["count"],
            "price": pos["cost_cents"] / pos["count"] / 100.0,
            "cost": pos["cost_cents"] / 100.0, "fee": pos["fee_cents"] / 100.0,
            "proceeds": proceeds_cents / 100.0,
            "pnl": (proceeds_cents - pos["cost_cents"] - pos["fee_cents"]) / 100.0,
            "opened": pos["opened"], "closed": str(when), "how": how,
            "category": pos["category"],
        }
        self.closed.append(trade)
        return trade

    def equity_cents(self) -> int:
        return self.cash_cents + sum(p["count"] * p["mark_cents"] for p in self.positions.values())

    # ---- the KalshiClient surface ----------------------------------------------

    async def get_balance(self) -> Dict[str, Any]:
        return {"balance": self.cash_cents, "portfolio_value": self.equity_cents() - self.cash_cents}

    async def get_market(self, ticker: str) -> Dict[str, Any]:
        row = self.markets.get(ticker)
        if row is None:
            raise KalshiAPIError(f"sim: market {ticker} is not in the current snapshot", status_code=404)
        # The strategy sees the original close in its snapshot. The guard
        # needs status at this step, independent of the computer's wall clock.
        return {"market": {
            "ticker": ticker, "status": "closed" if closed_at(row, self.now) else "active",
            "category": row.get("cat", ""),
            **{f"{k}_dollars": float(row.get(k) or 0) for k in ("yes_bid", "yes_ask", "no_bid", "no_ask")},
        }}

    async def get_orderbook(self, ticker: str, depth: int = 10) -> Dict[str, Any]:
        row = (await self.get_market(ticker))["market"]
        side = lambda bid: [[f"{bid:.2f}", "1000000.00"]] if 0 < bid < 1 else []  # noqa: E731
        return {"orderbook_fp": {"yes_dollars": side(row["yes_bid_dollars"]),
                                 "no_dollars": side(row["no_bid_dollars"])}}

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
                          no_price: Optional[int] = None,
                          client_order_id: Optional[str] = None, **_) -> Dict[str, Any]:
        row = self.markets.get(ticker)
        if row is None:
            raise KalshiAPIError(f"sim: market {ticker} is not in the current snapshot", status_code=404)
        if closed_at(row, self.now):
            raise KalshiAPIError("sim: market closed at this step", status_code=400)
        limit = yes_price if side == "yes" else no_price
        filled = self._buy(ticker, row, side, int(count), type_, limit) if action == "buy" \
            else self._sell(ticker, row, side, int(count), type_, limit)
        self._orders += 1
        order = {
            "order_id": f"SIM-{self._orders}", "fill_count": f"{filled:.2f}",
            "remaining_count": "0.00", "ts_ms": int(self.now.timestamp() * 1000),
        }
        if client_order_id is not None:
            order["client_order_id"] = client_order_id
        if filled:
            leg = _cents(row[f"{side}_{'ask' if action == 'buy' else 'bid'}"])
            yes_price = leg if side == "yes" else 100 - leg
            order["average_fill_price"] = f"{yes_price / 100:.4f}"
            order["average_fee_paid"] = f"{taker_fee(filled, leg / 100) / filled:.10f}"
        return {"order": order, **order}

    def _buy(self, ticker, row, side, count, type_, limit) -> int:
        ask = _cents(row.get(f"{side}_ask"))
        held = self.positions.get(ticker)
        if ask is None or count < 1 or (held and held["side"] != side):
            return 0
        if (limit is None and type_ != "market") or (limit is not None and limit < ask):
            return 0

        def fee_for(n: int) -> int:
            return int(round(taker_fee(n, ask / 100.0) * 100))

        while count > 0 and count * ask + fee_for(count) > self.cash_cents:
            count -= 1
        if count < 1:
            return 0
        fee = fee_for(count)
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
            }
        return count

    def _sell(self, ticker, row, side, count, type_, limit) -> int:
        held = self.positions.get(ticker)
        bid = _cents(row.get(f"{side}_bid"))
        if not held or held["side"] != side or bid is None:
            return 0
        if (limit is None and type_ != "market") or (limit is not None and limit > bid):
            return 0
        count = min(count, held["count"])
        if count < 1:
            return 0
        fee = int(round(taker_fee(count, bid / 100.0) * 100))
        self.cash_cents += count * bid - fee
        self.fees_cents += fee
        share = count / held["count"]
        part = {**held, "count": count, "cost_cents": int(round(held["cost_cents"] * share)),
                "fee_cents": int(round(held["fee_cents"] * share)) + fee}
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

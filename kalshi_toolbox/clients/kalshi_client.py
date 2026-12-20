"""
Kalshi API client for trading operations.
Handles authentication, market data, and trade execution.
"""

import asyncio
import base64
import hashlib
import hmac
import json
import math
import os
import time
from decimal import ROUND_DOWN, Decimal
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from urllib.parse import urlencode

import httpx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.config.trading_mode import run_blocks_write
from kalshi_toolbox.utils.strict_json import loads as strict_loads
from kalshi_toolbox.utils.logging_setup import TradingLoggerMixin


class KalshiAPIError(Exception):
    """Custom exception for Kalshi API errors.

    ``status_code`` is the HTTP status of a definitive (non-retried) error response;
    None for anything else, so callers can tell a real 404 from a timeout.
    """
    def __init__(self, *args, status_code: Optional[int] = None):
        super().__init__(*args)
        self.status_code = status_code


class KalshiOrderNotSent(KalshiAPIError):
    """A local risk check refused the order before transport was invoked."""


class KalshiOrderOutcomeUnknown(KalshiAPIError):
    """An order-creating POST may have landed but could not be confirmed.

    Do NOT assume the order failed: check the exchange (orders/positions) for
    ``client_order_id`` before acting. Subclasses KalshiAPIError so existing
    callers keep treating it as "not confirmed placed" and do not retry.
    """


def build_order_v2_payload(
    ticker: str,
    client_order_id: str,
    side: str,
    action: str,
    count: int,
    type_: str = "market",
    yes_price: Optional[int] = None,
    no_price: Optional[int] = None,
    expiration_ts: Optional[int] = None,
    reduce_only: bool = False,
) -> Dict[str, Any]:
    """Translate the legacy order spec into Kalshi's current events/orders payload.

    Kalshi deprecated POST /portfolio/orders (side=yes/no, action=buy/sell, prices
    in cents) with HTTP 410. The live endpoint quotes the unified order book from
    the YES leg:

        buy YES  -> bid        sell YES -> ask
        buy NO   -> ask        sell NO  -> bid     (a NO position is the YES short)

    ``price`` is always the YES-leg price in dollars; a NO price of ``p`` cents is
    a YES price of ``100 - p`` cents. ``count`` is a string with two decimals.
    ``reduce_only`` adds Kalshi's reduce_only flag and forces immediate_or_cancel
    (the exchange rejects reduce_only on anything else); expiration_time is GTC-only.
    """
    side_l = side.lower()
    action_l = action.lower()
    if action_l not in ("buy", "sell"):
        raise ValueError(f"action must be 'buy' or 'sell', got {action!r}")

    if side_l == "yes":
        yes_leg_cents = yes_price
    elif side_l == "no":
        if no_price is None:
            raise ValueError("no_price required for NO orders")
        yes_leg_cents = 100 - no_price
    else:
        raise ValueError(f"side must be 'yes' or 'no', got {side!r}")

    if yes_leg_cents is None:
        raise ValueError("a price (yes_price/no_price) is required")

    # buy YES or sell NO => bid (buy the YES leg); sell YES or buy NO => ask.
    is_bid = (action_l == "buy" and side_l == "yes") or (action_l == "sell" and side_l == "no")
    new_side = "bid" if is_bid else "ask"

    # reduce_only: IOC at the limit price, any unfilled remainder cancels, so the
    # caller must re-check the position.
    tif = ("immediate_or_cancel" if type_ == "market" or reduce_only
           else "good_till_canceled")

    payload: Dict[str, Any] = {
        "ticker": ticker,
        "side": new_side,
        "count": f"{float(count):.2f}",
        "price": f"{yes_leg_cents / 100:.4f}",
        "time_in_force": tif,
        "self_trade_prevention_type": "taker_at_cross",
    }
    if client_order_id:
        payload["client_order_id"] = client_order_id
    if expiration_ts and tif == "good_till_canceled":
        payload["expiration_time"] = int(expiration_ts)
    if reduce_only:
        payload["reduce_only"] = True
    return payload


PRIVATE_KEY_ENV = "KALSHI_PRIVATE_KEY"


def read_private_key_pem(path: str) -> bytes:
    """PEM bytes of the Kalshi private key.

    The file at ``path`` wins when it exists. Otherwise the PEM text is read from
    the ``KALSHI_PRIVATE_KEY`` environment variable, which is how a container host
    passes a secret. A host that stores the value on one line may write the line
    breaks as a literal backslash-n; both forms are accepted.
    """
    if Path(path).exists():
        return Path(path).read_bytes()
    pem = os.environ.get(PRIVATE_KEY_ENV, "").strip()
    if not pem:
        raise FileNotFoundError(
            f"Private key file not found: {path} (and {PRIVATE_KEY_ENV} is not set)"
        )
    return pem.replace("\\n", "\n").encode() + b"\n"


def sign_text(private_key, text: str) -> str:
    """Base64 signature of ``text`` in the scheme that matches the key type.

    Kalshi issues Ed25519 keys by default and RSA keys on request. An Ed25519 key
    signs the text itself; an RSA key signs with RSA-PSS over SHA-256. Kalshi picks
    the verification scheme from the registered public key.
    """
    message = text.encode("utf-8")
    if isinstance(private_key, Ed25519PrivateKey):
        signature = private_key.sign(message)
    else:
        signature = private_key.sign(
            message,
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
            hashes.SHA256(),
        )
    return base64.b64encode(signature).decode("utf-8")


class KalshiClient(TradingLoggerMixin):
    """
    Kalshi API client for automated trading.
    Handles authentication, market data retrieval, and trade execution.
    """
    
    def __init__(
        self, 
        api_key: Optional[str] = None, 
        private_key_path: str = None,
        max_retries: int = 5,
        backoff_factor: float = 0.5
    ):
        """
        Initialize Kalshi client.
        
        Args:
            api_key: Kalshi API key (Key ID from the API key generation)
            private_key_path: Path to private key file
            max_retries: Maximum number of retries for failed requests
            backoff_factor: Factor for exponential backoff
        """
        self.api_key = api_key or settings.api.kalshi_api_key
        self.base_url = settings.api.kalshi_base_url
        self.private_key_path = private_key_path or os.environ.get("KALSHI_PRIVATE_KEY_PATH", "kalshi_private_key.pem")
        self.private_key = None
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        
        # Load private key
        self._load_private_key()
        
        # HTTP client with timeouts
        self.client = httpx.AsyncClient(
            timeout=30.0,
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=20)
        )
        
        self.logger.info("Kalshi client initialized", api_key_length=len(self.api_key) if self.api_key else 0)
    
    def _load_private_key(self) -> None:
        """Load the private key: the file if it exists, else the KALSHI_PRIVATE_KEY variable."""
        try:
            self.private_key = serialization.load_pem_private_key(
                read_private_key_pem(self.private_key_path), password=None
            )
            self.logger.info("Private key loaded successfully")
        except Exception as e:
            self.logger.error("Failed to load private key", error=str(e))
            raise KalshiAPIError(f"Failed to load private key: {e}")
    
    def _sign_request(self, timestamp: str, method: str, path: str) -> str:
        """
        Sign a request with the account's key (Ed25519 or RSA; see ``sign_text``).
        
        Args:
            timestamp: Request timestamp in milliseconds
            method: HTTP method
            path: Request path
        
        Returns:
            Base64 encoded signature
        """
        # Create message to sign: timestamp + method + path
        message = timestamp + method.upper() + path

        try:
            return sign_text(self.private_key, message)
        except Exception as e:
            self.logger.error("Failed to sign request", error=str(e))
            raise KalshiAPIError(f"Failed to sign request: {e}")
    
    async def _make_authenticated_request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict] = None,
        json_data: Optional[Dict] = None,
        require_auth: bool = True,
        ambiguous_order_create: bool = False
    ) -> Dict[str, Any]:
        """
        Make authenticated request to Kalshi API with retry logic.
        
        Args:
            method: HTTP method
            endpoint: API endpoint
            params: Query parameters
            json_data: JSON request body
            require_auth: Whether authentication is required
            ambiguous_order_create: Set only by place_order. The request creates
                an order carrying json_data["client_order_id"]; after an unclear
                failure it is looked up by that id, never resent.
        
        Returns:
            API response data
        """
        # Prepare request
        url = f"{self.base_url}{endpoint}"
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json"
        }
        
        # Add authentication headers if required
        if require_auth:
            # Get current timestamp in milliseconds
            timestamp = str(int(time.time() * 1000))
            
            # Create signature
            signature = self._sign_request(timestamp, method, endpoint)
            
            headers.update({
                "KALSHI-ACCESS-KEY": self.api_key,
                "KALSHI-ACCESS-TIMESTAMP": timestamp,
                "KALSHI-ACCESS-SIGNATURE": signature
            })
        
        # Prepare body
        body = None
        if json_data:
            body = json.dumps(json_data, separators=(',', ':'))
        
        # Add query parameters to URL if present
        if params:
            query_string = urlencode(params)
            url = f"{url}?{query_string}"
        
        order_create = ambiguous_order_create and bool((json_data or {}).get("client_order_id"))
        if ambiguous_order_create:
            from kalshi_toolbox.risk.risk_governor import OrderStop

            stop = OrderStop()

        last_exception = None
        for attempt in range(self.max_retries):
            try:
                self.logger.debug(
                    "Making API request",
                    method=method,
                    endpoint=endpoint,
                    has_auth=require_auth,
                    attempt=attempt + 1
                )
                
                # Rate limit delay to prevent 429s (200ms = 5 req/s)
                await asyncio.sleep(0.2)
                
                if method.upper() != "GET" and run_blocks_write():
                    raise KalshiAPIError("The original trading run no longer permits writes")
                if ambiguous_order_create:
                    # A stop may arrive after the governor check, during rate
                    # limiting or during retry backoff. Leave reads available.
                    if stop.blocked():
                        if attempt:
                            raise KalshiOrderOutcomeUnknown(
                                "MANUAL_HALT before retry. Reconcile the earlier attempt."
                            )
                        raise KalshiOrderNotSent("RISK_HALT: MANUAL_HALT before dispatch")
                response = await self.client.request(
                    method=method,
                    url=url,
                    headers=headers,
                    content=body if body else None
                )
                
                response.raise_for_status()
                if not response.content.strip():
                    # 201/200 with empty body (e.g. api_usage_level upgrade):
                    # treat as success rather than a JSON parse error
                    return {"status_code": response.status_code, "empty_body": True}
                if order_create:
                    return strict_loads(response.content)
                if method.upper() == "GET" and endpoint.startswith((
                    "/trade-api/v2/portfolio/", "/trade-api/v2/markets/",
                )):
                    try:
                        return strict_loads(response.content)
                    except (TypeError, ValueError, RecursionError):
                        raise KalshiAPIError("Invalid exchange JSON") from None
                return response.json()

            except KalshiAPIError:
                raise
            except httpx.HTTPStatusError as e:
                last_exception = e
                if order_create and (e.response.status_code == 409
                                     or e.response.status_code >= 500):
                    # 409 = likely duplicate client_order_id; 5xx = outcome unknown.
                    return await self._resolve_order_create(json_data, e)
                # Rate limit (429) or server errors (5xx) are worth retrying
                if e.response.status_code == 429 or e.response.status_code >= 500:
                    sleep_time = self.backoff_factor * (2 ** attempt)
                    self.logger.warning(
                        f"API request failed with status {e.response.status_code}. Retrying in {sleep_time:.2f}s...",
                        endpoint=endpoint,
                        attempt=attempt + 1
                    )
                    await asyncio.sleep(sleep_time)
                else:
                    # Don't retry on other client errors (e.g., 400, 401, 404)
                    error_msg = f"HTTP {e.response.status_code}: {e.response.text}"
                    self.logger.error("API request failed without retry", error=error_msg, endpoint=endpoint)
                    raise KalshiAPIError(error_msg, status_code=e.response.status_code)
            except Exception as e:
                last_exception = e
                if order_create and not isinstance(
                        e, (httpx.ConnectError, httpx.ConnectTimeout)):
                    # Timeout / reset / bad body: the POST may have landed. Never resend.
                    return await self._resolve_order_create(json_data, e)
                self.logger.warning(f"Request failed with general exception. Retrying...", error=str(e), endpoint=endpoint)
                sleep_time = self.backoff_factor * (2 ** attempt)
                await asyncio.sleep(sleep_time)
        
        raise KalshiAPIError(f"API request failed after {self.max_retries} retries: {last_exception}")
    
    async def _resolve_order_create(self, json_data: Dict, cause: Exception) -> Dict[str, Any]:
        """After an ambiguous order POST, find the order by client_order_id.

        The docs (docs.kalshi.com get-orders) offer no client_order_id filter, so
        list the ticker's orders and match locally. Found -> return it; not found
        or unreadable -> KalshiOrderOutcomeUnknown (no resend).
        https://docs.kalshi.com/api-reference/orders/get-orders
        """
        coid = json_data["client_order_id"]
        ticker = json_data.get("ticker")
        self.logger.warning("Order POST outcome unclear; looking up by client_order_id",
                            client_order_id=coid, error=str(cause))
        try:
            cursor = None
            for _ in range(10):
                params: Dict[str, Any] = {"limit": 200}
                if ticker:
                    params["ticker"] = ticker
                if cursor:
                    params["cursor"] = cursor
                page = await self._make_authenticated_request(
                    "GET", "/trade-api/v2/portfolio/orders", params=params)
                for o in page.get("orders") or []:
                    if o.get("client_order_id") == coid:
                        return {**o, "recovered_by_client_order_id": True}
                cursor = page.get("cursor")
                if not cursor:
                    break
        except Exception as lookup_exc:
            raise KalshiOrderOutcomeUnknown(
                f"order client_order_id={coid} outcome unknown ({cause}); "
                f"lookup failed: {lookup_exc}") from cause
        raise KalshiOrderOutcomeUnknown(
            f"order client_order_id={coid} outcome unknown ({cause}); "
            f"not found in orders for {ticker}; not resent")

    async def get_balance(self) -> Dict[str, Any]:
        """Get account balance."""
        return await self._make_authenticated_request("GET", "/trade-api/v2/portfolio/balance")
    
    async def get_positions(self, ticker: Optional[str] = None,
                            limit: Optional[int] = None,
                            cursor: Optional[str] = None) -> Dict[str, Any]:
        """Get portfolio positions (one page; pass ``limit``/``cursor`` to page)."""
        params = {}
        if ticker:
            params["ticker"] = ticker
        if limit:
            params["limit"] = limit
        if cursor:
            params["cursor"] = cursor
        return await self._make_authenticated_request("GET", "/trade-api/v2/portfolio/positions", params=params)
    
    async def get_fills(self, ticker: Optional[str] = None, limit: int = 100,
                        order_id: Optional[str] = None) -> Dict[str, Any]:
        """Get order fills. ``order_id`` scopes to one order's fills exactly —
        the only honest way to ask "did this specific order fill?" (a recency-
        limited window can miss old fills and prove nothing by absence)."""
        params = {"limit": limit}
        if ticker:
            params["ticker"] = ticker
        if order_id:
            params["order_id"] = order_id
        return await self._make_authenticated_request("GET", "/trade-api/v2/portfolio/fills", params=params)
    
    async def get_order(self, order_id: str) -> Dict[str, Any]:
        """One order by id: status, fill_count_fp, prices (GET only).
        https://docs.kalshi.com/api-reference/orders/get-order"""
        return await self._make_authenticated_request(
            "GET", f"/trade-api/v2/portfolio/orders/{order_id}")

    async def get_historical_orders(self, ticker: str, limit: int = 1000,
                                    cursor: Optional[str] = None) -> Dict[str, Any]:
        """One page of archived orders for a ticker (GET only): {orders, cursor}.
        https://docs.kalshi.com/api-reference/historical/get-historical-orders"""
        params = {"ticker": ticker, "limit": limit}
        if cursor:
            params["cursor"] = cursor
        return await self._make_authenticated_request(
            "GET", "/trade-api/v2/historical/orders", params=params)

    async def get_orders(self, ticker: Optional[str] = None, status: Optional[str] = None,
                         limit: Optional[int] = None,
                         cursor: Optional[str] = None) -> Dict[str, Any]:
        """Get orders (one page; pass ``limit``/``cursor`` to page)."""
        params = {}
        if ticker:
            params["ticker"] = ticker
        if status:
            params["status"] = status
        if limit:
            params["limit"] = limit
        if cursor:
            params["cursor"] = cursor
        return await self._make_authenticated_request("GET", "/trade-api/v2/portfolio/orders", params=params)
    
    async def get_markets(
        self,
        limit: int = 100,
        cursor: Optional[str] = None,
        event_ticker: Optional[str] = None,
        series_ticker: Optional[str] = None,
        status: Optional[str] = None,
        tickers: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Get markets data.
        
        Args:
            limit: Maximum number of markets to return
            cursor: Pagination cursor
            event_ticker: Filter by event ticker
            series_ticker: Filter by series ticker
            status: Filter by market status
            tickers: List of specific tickers to fetch
        
        Returns:
            Markets data
        """
        params = {"limit": limit}
        
        if cursor:
            params["cursor"] = cursor
        if event_ticker:
            params["event_ticker"] = event_ticker
        if series_ticker:
            params["series_ticker"] = series_ticker
        if status:
            params["status"] = status
        if tickers:
            params["tickers"] = ",".join(tickers)
        
        return await self._make_authenticated_request(
            "GET", "/trade-api/v2/markets", params=params, require_auth=True
        )
    
    async def get_events(
        self,
        limit: int = 100,
        cursor: Optional[str] = None,
        status: Optional[str] = None,
        series_ticker: Optional[str] = None,
        with_nested_markets: bool = False,
    ) -> Dict[str, Any]:
        """
        Get one page of events.

        With ``with_nested_markets`` each event carries its markets. Walk these
        pages to list the tradeable universe: ``get_markets`` also returns
        multi-leg combo tickers.

        Returns:
            ``{"events": [...], "cursor": "..."}``; an empty cursor ends the walk.
        """
        params: Dict[str, Any] = {"limit": limit}
        if cursor:
            params["cursor"] = cursor
        if status:
            params["status"] = status
        if series_ticker:
            params["series_ticker"] = series_ticker
        if with_nested_markets:
            params["with_nested_markets"] = "true"
        return await self._make_authenticated_request(
            "GET", "/trade-api/v2/events", params=params
        )

    async def get_market(self, ticker: str) -> Dict[str, Any]:
        """Get specific market data."""
        return await self._make_authenticated_request(
            "GET", f"/trade-api/v2/markets/{ticker}", require_auth=False
        )
    
    async def get_orderbook(self, ticker: str, depth: int = 100) -> Dict[str, Any]:
        """
        Get market orderbook.
        
        Args:
            ticker: Market ticker
            depth: Orderbook depth
        
        Returns:
            Orderbook data
        """
        params = {"depth": depth}
        return await self._make_authenticated_request(
            "GET", f"/trade-api/v2/markets/{ticker}/orderbook", params=params, require_auth=False
        )
    
    async def get_market_history(
        self,
        ticker: str,
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
        limit: int = 100
    ) -> Dict[str, Any]:
        """
        Get market price history.
        
        Args:
            ticker: Market ticker
            start_ts: Start timestamp
            end_ts: End timestamp
            limit: Number of records to return
        
        Returns:
            Price history data
        """
        params = {"limit": limit}
        if start_ts:
            params["start_ts"] = start_ts
        if end_ts:
            params["end_ts"] = end_ts
        
        return await self._make_authenticated_request(
            "GET", f"/trade-api/v2/markets/{ticker}/history", params=params, require_auth=False
        )
    
    async def place_order(
        self,
        ticker: str,
        client_order_id: str,
        side: str,
        action: str,
        count: int,
        type_: str = "market",
        yes_price: Optional[int] = None,
        no_price: Optional[int] = None,
        expiration_ts: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Place a trading order.
        
        Args:
            ticker: Market ticker
            client_order_id: Unique client order ID
            side: "yes" or "no"
            action: "buy" or "sell"
            count: Number of contracts
            type_: Order type ("market" or "limit")
            yes_price: Yes price in cents (for limit orders)
            no_price: No price in cents (for limit orders)
            expiration_ts: Order expiration timestamp
        
        Returns:
            Order response
        """
        payload = build_order_v2_payload(
            ticker, client_order_id, side, action, count, type_,
            yes_price, no_price, expiration_ts,
        )
        reduce_only = False
        # --- risk governor gate ---
        # Every order passes the risk governor: daily-loss / drawdown halts and
        # the single-position cap. A limit breach always blocks, and so does a
        # governor *infrastructure* error (issue #98): with no check, an order
        # is unguarded whether it opens or closes exposure. Sells are gated too,
        # since a sell can open a short. One exception: when every halt reason is
        # a trading limit (DAILY_LOSS / DRAWDOWN), a sell no larger than the
        # position held on that same side passes, so a halt can still de-risk.
        # Buys, other halt reasons (MANUAL_HALT, STATE_CORRUPT) and any held
        # position we cannot confirm stay blocked.
        gate_error: Optional[str] = None
        try:
            import asyncio as _asyncio
            from kalshi_toolbox.risk.risk_governor import OrderStop, RiskGovernor
            stop = OrderStop()
            drawdown_pct = 15.0
            try:
                from kalshi_toolbox.config import settings as _s
                drawdown_pct = getattr(_s, "max_drawdown", 0.15) * 100.0
            except Exception as cfg_exc:
                try:
                    self.logger.warning("drawdown setting unreadable, using 15%% default: %s",
                                        cfg_exc)
                except Exception:
                    pass
            gov = RiskGovernor(kalshi_client=self,
                               max_daily_loss_pct=settings.trading.max_daily_loss_pct,
                               max_drawdown_pct=drawdown_pct)
            decision = await gov.check()
            if decision.halted:
                gate_error = f"RISK_HALT: {'; '.join(decision.reasons)}"
                limit_only = bool(decision.reasons) and all(
                    r.startswith(("DAILY_LOSS:", "DRAWDOWN:")) for r in decision.reasons)
                if limit_only and action.lower() == "sell":
                    held = await self._held_on_side(ticker, side)
                    # Compare what is actually sent (count at 2dp, as the payload
                    # serializes it) to held rounded DOWN to 2dp, never up.
                    if self._within_held(count, held):
                        # held is not net of resting orders; reduce_only is the backstop.
                        gate_error = None
                        reduce_only = True
            else:
                # Cost of the leg being bought: the explicit price for that side.
                # (A buy NO costs the NO price, not the YES leg.)
                side_price = yes_price if side.lower() == "yes" else no_price
                if side_price is not None and action.lower() == "buy":
                    cost = side_price / 100.0 * float(count)
                    equity = decision.current_equity_cents / 100.0
                    cap = equity * settings.trading.max_position_size_pct / 100.0
                    if cost > cap:
                        gate_error = (f"POSITION_CAP: order cost ${cost:.2f} exceeds "
                                      f"{settings.trading.max_position_size_pct:.0f}% of "
                                      f"equity ${equity:.2f}")
        except Exception as gate_exc:  # governor infra failure: fail closed
            gate_error = f"RISK_GATE_UNAVAILABLE: {gate_exc}"
            try:
                self.logger.warning("risk governor unavailable, order refused: %s", gate_exc)
            except Exception:
                pass
        if gate_error:
            raise KalshiOrderNotSent(gate_error)
        if stop.blocked():
            raise KalshiOrderNotSent("RISK_HALT: MANUAL_HALT during order checks")
        if reduce_only:
            payload = build_order_v2_payload(
                ticker, client_order_id, side, action, count, type_,
                yes_price, no_price, expiration_ts, reduce_only=True,
            )
        # ----------------------------------------------------------------------

        resp = await self._make_authenticated_request(
            "POST", "/trade-api/v2/portfolio/events/orders", json_data=payload,
            ambiguous_order_create=True,
        )
        # Backward-compat: legacy callers read resp["order"]["order_id"]. The v2
        # response is flat ({order_id, fill_count, ...}), so expose it both ways.
        if isinstance(resp, dict) and "order" not in resp:
            resp = {"order": resp, **resp}
        if reduce_only and isinstance(resp, dict):
            # The halt-exempt sell went out IOC: any unfilled remainder is already
            # cancelled. Callers that record a close must read fill_count.
            resp["reduce_only_ioc"] = True
        return resp
    
    @staticmethod
    def _within_held(count: Any, held: Optional[float]) -> bool:
        """True iff the serialized count is positive and <= held floored to 2dp."""
        if held is None or isinstance(count, bool) or not isinstance(count, (int, float)):
            return False
        if not (math.isfinite(count) and math.isfinite(held)):
            return False
        sent = Decimal(f"{count:.2f}")
        held_floor = Decimal(str(held)).quantize(Decimal("0.01"), rounding=ROUND_DOWN)
        return 0 < sent <= held_floor

    async def _held_on_side(self, ticker: str, side: str) -> Optional[float]:
        """Contracts currently held on ``side`` of ``ticker``; None if unconfirmable."""
        try:
            from kalshi_toolbox.utils.account_pages import position_units

            if side.lower() not in ("yes", "no"):
                return None
            units = position_units(await self.get_positions(ticker=ticker), ticker)
            return max(units if side.lower() == "yes" else -units, 0) / 100
        except Exception:
            return None

    async def cancel_order(self, order_id: str) -> Dict[str, Any]:
        """Cancel an order (v2; the v1 /portfolio/orders/{id} path returns HTTP 410)."""
        return await self._make_authenticated_request(
            "DELETE", f"/trade-api/v2/portfolio/events/orders/{order_id}"
        )
    
    async def get_trades(
        self,
        ticker: Optional[str] = None,
        limit: int = 100,
        cursor: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Get trade history.
        
        Args:
            ticker: Filter by ticker
            limit: Maximum number of trades to return
            cursor: Pagination cursor
        
        Returns:
            Trades data
        """
        params = {"limit": limit}
        if ticker:
            params["ticker"] = ticker
        if cursor:
            params["cursor"] = cursor
        
        return await self._make_authenticated_request(
            "GET", "/trade-api/v2/portfolio/trades", params=params
        )
    
    async def close(self) -> None:
        """Close the HTTP client."""
        await self.client.aclose()
        self.logger.info("Kalshi client closed")
    
    async def __aenter__(self):
        """Async context manager entry."""
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close()

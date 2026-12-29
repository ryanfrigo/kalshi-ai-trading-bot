"""
Kalshi API client for trading operations.
Handles authentication, market data, and trade execution.
"""

import asyncio
import base64
import hashlib
import hmac
import json
import os
import re
import time
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from urllib.parse import urlencode

import httpx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.config.trading_mode import run_blocks_write
from kalshi_toolbox.utils.account_pages import hundredths
from kalshi_toolbox.utils.order_lookup import check_create_identity, check_request_id, recover_recent_order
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
    """A local check refused the order before transport was invoked."""


class KalshiInvalidOrder(KalshiOrderNotSent, ValueError):
    """Invalid local terms. Also a ValueError for legacy argument checks."""


class KalshiOrderOutcomeUnknown(KalshiAPIError):
    """An order-creating POST may have landed but could not be confirmed.

    Do NOT assume the order failed: check the exchange (orders/positions) for
    ``client_order_id`` before acting. Subclasses KalshiAPIError so existing
    callers keep treating it as "not confirmed placed" and do not retry.
    """


def _buy_within_cap(payload: dict, equity_cents: int, cap_pct: float) -> bool:
    """Compare the serialized principal to the exact percent of whole-cent equity.

    A sell is priced as the opposite-side buy, its cost if it opens a short.
    """
    if (type(equity_cents) is not int or not 0 < equity_cents < 2**53
            or type(cap_pct) not in (int, float) or not 0 < cap_pct <= 100):
        return False
    # Dollars per contract × hundredths of a contract = cents.
    # The API price is on the YES book. A buy on the ask side buys NO.
    yes = Fraction(payload["price"])
    cost_cents = (yes if payload["side"] == "bid" else 1 - yes) * hundredths(payload["count"])
    return cost_cents <= equity_cents * Fraction(str(cap_pct)) / 100


def build_order_v2_payload(
    ticker: str,
    client_order_id: str,
    side: str,
    action: str,
    count: int | float,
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
    if type(ticker) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", ticker):
        raise ValueError("Invalid ticker")
    if type(client_order_id) is not str:
        raise ValueError("Invalid client_order_id")
    if client_order_id:
        check_request_id(client_order_id)
    if type(type_) is not str or type_ not in ("market", "limit"):
        raise ValueError("Expected order type 'market' or 'limit'")
    if type(reduce_only) is not bool:
        raise ValueError("Expected a boolean reduce_only flag")
    if expiration_ts is not None and (
        type_ != "limit" or type(expiration_ts) is not int or not 0 < expiration_ts < 2**63
    ):
        raise ValueError("Expiration requires a limit order and positive whole Unix seconds")
    if type(count) not in (int, float) or not 0 < count < 10**13:
        raise ValueError("Expected a positive contract count")
    units = hundredths(count)
    side_l = side.lower() if type(side) is str else None
    action_l = action.lower() if type(action) is str else None
    if action_l not in ("buy", "sell"):
        raise ValueError(f"action must be 'buy' or 'sell', got {action!r}")

    if side_l not in ("yes", "no"):
        raise ValueError(f"side must be 'yes' or 'no', got {side!r}")
    if yes_price is not None and no_price is not None:
        raise ValueError("Give only the price for the selected side")
    price = yes_price if side_l == "yes" else no_price
    if price is None:
        if side_l == "no":
            raise ValueError("no_price required for NO orders")
        raise ValueError("a price (yes_price) is required")
    if type(price) is not int or not 1 <= price <= 99:
        raise ValueError("Use an integer price from 1 through 99 cents")
    yes_leg_cents = price if side_l == "yes" else 100 - price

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
        "count": f"{units // 100}.{units % 100:02d}",
        "price": f"0.{yes_leg_cents:02d}00",
        "time_in_force": tif,
        "self_trade_prevention_type": "taker_at_cross",
    }
    if client_order_id:
        payload["client_order_id"] = client_order_id
    if expiration_ts is not None and tif == "good_till_canceled":
        payload["expiration_time"] = expiration_ts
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
            ambiguous_order_create: Force the same protection as the V2 order
                endpoint. An unclear outcome triggers a lookup, never a resend.
        
        Returns:
            API response data
        """
        order_create = ambiguous_order_create or (
            method.upper() == "POST" and endpoint == "/trade-api/v2/portfolio/events/orders"
        )
        if order_create:
            from kalshi_toolbox.risk.risk_governor import OrderStop

            stop = OrderStop()
            # Capture the exact flat request before any await. A caller can
            # mutate its own dictionary while this request is in flight.
            json_data = dict(json_data or {})
            try:
                check_request_id(json_data.get("client_order_id"))
            except ValueError as exc:
                raise KalshiOrderNotSent(str(exc)) from None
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
                if order_create:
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
                if order_create:
                    result = strict_loads(response.content)
                    check_create_identity(result, json_data)
                    return result
                if not response.content.strip():
                    # 201/200 with empty body (e.g. api_usage_level upgrade):
                    # treat as success rather than a JSON parse error
                    return {"status_code": response.status_code, "empty_body": True}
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

        Search all current pages for one consistent request. Incomplete or
        contradictory evidence keeps the order on hold. No resend.
        https://docs.kalshi.com/api-reference/orders/get-orders
        """
        self.logger.warning("Order POST outcome unclear. Checking current orders.",
                            cause=type(cause).__name__)
        try:
            return await recover_recent_order(json_data, self)
        except Exception:
            raise KalshiOrderOutcomeUnknown(
                "Order outcome unknown. Reconcile the original request before acting. No resend."
            ) from None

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
        count: int | float,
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
            count: Positive number of contracts with up to two decimals
            type_: Order type ("market" or "limit")
            yes_price: Integer cents for YES only, including immediate orders
            no_price: Integer cents for NO only, including immediate orders
            expiration_ts: Order expiration timestamp
        
        Returns:
            Order response
        """
        try:
            check_request_id(client_order_id)
            payload = build_order_v2_payload(
                ticker, client_order_id, side, action, count, type_,
                yes_price, no_price, expiration_ts,
            )
        except ValueError as exc:
            raise KalshiInvalidOrder(str(exc)) from None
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
            from kalshi_toolbox.risk.risk_governor import OrderStop, RiskGovernor, configured_limits
            stop = OrderStop()
            _, drawdown_pct = configured_limits()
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
                    # Refuse unsupported precision on either side of the comparison.
                    if self._within_held(count, held):
                        # held is not net of resting orders; reduce_only is the backstop.
                        gate_error = None
                        reduce_only = True
            elif not _buy_within_cap(
                payload, decision.current_equity_cents, settings.trading.max_position_size_pct
            ):
                # A sell above the cap passes only within a confirmed holding that
                # resting sells do not already use.
                from kalshi_toolbox.jobs.execute import _sellable_contracts
                if action.lower() == "buy" or not self._within_held(
                    count, await _sellable_contracts(self, ticker, side)
                ):
                    gate_error = "POSITION_CAP: invalid limit or order principal above cap"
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
        """Compare positive, representable quantities in hundredths of a contract."""
        if type(count) not in (int, float) or type(held) not in (int, float):
            return False
        try:
            return 0 < hundredths(count) <= hundredths(held)
        except ValueError:
            return False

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

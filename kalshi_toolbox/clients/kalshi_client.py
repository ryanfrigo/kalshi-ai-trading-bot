"""
Kalshi API client for trading operations.
Handles authentication, market data, and trade execution.
"""

import asyncio
import base64
import json
import math
import os
import time
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional
from urllib.parse import urlencode

import httpx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.config.trading_mode import run_blocks_write, stop_current_run
from kalshi_toolbox.risk.risk_governor import DispatchState, halt_reason_codes
from kalshi_toolbox.utils.account_scope import require_primary
from kalshi_toolbox.utils.logging_setup import TradingLoggerMixin
from kalshi_toolbox.utils.exposure import SaleReview
from kalshi_toolbox.utils.market_quote import MarketQuote
from kalshi_toolbox.utils.direct_receipts import verify_acknowledgement
from kalshi_toolbox.utils.order_evidence import (
    checked_order_response, find_order_by_request, identifier, order_path_id, position_size,
    verify_submission,
)
from kalshi_toolbox.utils.strict_json import exchange_object


class KalshiAPIError(Exception):
    """Custom exception for Kalshi API errors.

    ``status_code`` is the HTTP status of a definitive (non-retried) error response;
    None for anything else, so callers can tell a real 404 from a timeout.
    """
    def __init__(self, *args, status_code: Optional[int] = None):
        super().__init__(*args)
        self.status_code = status_code


class KalshiOrderOutcomeUnknown(KalshiAPIError):
    """An order-creating POST may have landed but could not be confirmed.

    Do NOT assume the order failed: check the exchange (orders/positions) for
    ``client_order_id`` before acting. Subclasses KalshiAPIError so existing
    callers keep treating it as "not confirmed placed" and do not retry.
    """


class KalshiOrderBlocked(KalshiAPIError):
    """The client refused the order before any order-creating request."""


def order_veto_code(error: KalshiOrderBlocked) -> str:
    """Keep a typed refusal without forwarding provider text or operator notes."""
    codes = ("RISK_HALT: MANUAL_HALT", "RISK_HALT", "RISK_GATE_UNAVAILABLE",
             "POSITION_CAP", "MARKET_STALE", "EXIT_QUANTITY_CHANGED", "RESERVATION_CHANGED",
             "ENTRY_EXPOSURE_CHANGED")
    return next((code for code in codes if str(error).startswith(code)), "ORDER_BLOCKED")


def order_definitely_rejected(error: Exception) -> bool:
    """Only classify a local veto or a definitive client error as a refusal.

    A 408 can be a timeout after dispatch. A 409 can be a duplicate ID.
    Generic exceptions and exception text never prove an order failed.
    """
    if isinstance(error, KalshiOrderBlocked):
        return True
    if not isinstance(error, KalshiAPIError) or isinstance(error, KalshiOrderOutcomeUnknown):
        return False
    code = error.status_code
    return type(code) is int and 400 <= code < 500 and code not in (408, 409)


def _order_limits() -> tuple[float, float, float]:
    """Capture the effective percentages used for one decision, including closes."""
    from kalshi_toolbox.config import settings as config
    from kalshi_toolbox.risk.risk_governor import configured_limits

    daily, drawdown = configured_limits()
    position = config.settings.trading.max_position_size_pct
    if not daily or not drawdown or type(position) not in (int, float) or not 0 < position <= 100:
        raise ValueError("Invalid risk settings")
    return daily, drawdown, position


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
    if not isinstance(ticker, str) or not ticker.strip() or ticker.strip() != ticker:
        raise ValueError("ticker must be a nonempty market identifier")
    if type_ not in ("market", "limit"):
        raise ValueError("Unknown order type. Use market or limit.")
    if type(reduce_only) is not bool:
        raise ValueError("reduce_only must be a boolean")
    if expiration_ts is not None and (type(expiration_ts) is not int or expiration_ts <= 0):
        raise ValueError("expiration_ts must be a positive timestamp")
    side_l = side.lower() if isinstance(side, str) else ""
    action_l = action.lower() if isinstance(action, str) else ""
    if action_l not in ("buy", "sell"):
        raise ValueError(f"action must be 'buy' or 'sell', got {action!r}")

    if yes_price is not None and no_price is not None:
        raise ValueError("Specify only the chosen side price")
    offered = yes_price if side_l == "yes" else no_price
    if offered is not None and (type(offered) is not int or not 1 <= offered <= 99):
        raise ValueError("A limit in whole cents from 1 to 99 is required")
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
    if type(count) not in (int, float) or not 0 < count < 10**17:
        raise KalshiAPIError("Invalid order count")
    wire_count = f"{count:.2f}" if type(count) is float else f"{count}.00"
    # Never increase size on the wire. Keep supported fractional closes
    # that round down, rejecting a buy that would silently change size.
    sent, wanted = Decimal(wire_count), Decimal(str(count))
    if sent <= 0 or sent > wanted or (action_l == "buy" and sent != wanted):
        raise KalshiAPIError("Unsupported contract precision")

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
        "count": wire_count,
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
            f"Private key file not found and {PRIVATE_KEY_ENV} is not set"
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
        
        self.logger.info("Kalshi client initialized")
    
    def _load_private_key(self) -> None:
        """Load the private key: the file if it exists, else the KALSHI_PRIVATE_KEY variable."""
        try:
            self.private_key = serialization.load_pem_private_key(
                read_private_key_pem(self.private_key_path), password=None
            )
            self.logger.info("Private key loaded successfully")
        except FileNotFoundError:
            raise KalshiAPIError("Private key file not found. Check the configured location.") from None
        except Exception:
            self.logger.error("Failed to load private key")
            raise KalshiAPIError("Failed to load private key. Check local credentials.") from None
    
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
        except Exception:
            self.logger.error("Failed to sign request")
            raise KalshiAPIError("Failed to sign request. Check the configured key type.") from None
    
    async def _make_authenticated_request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict] = None,
        json_data: Optional[Dict] = None,
        require_auth: bool = True,
        ambiguous_order_create: bool = False,
        *,
        guarded_quote: Optional[MarketQuote] = None,
        dispatch_state: Optional[DispatchState] = None,
        reviewed_limits: Optional[tuple[float, float, float]] = None,
        guarded_intent: Optional[Callable[[], bool]] = None,
        guarded_account: Optional[Callable[[], Awaitable[bool]]] = None,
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
        mutating = method.upper() != "GET"
        if mutating and run_blocks_write():
            raise KalshiOrderBlocked("The current bot run forbids exchange writes")
        # Prepare request
        url = f"{self.base_url}{endpoint}"
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json"
        }
        
        # Prepare body
        body = None
        if json_data:
            body = json.dumps(json_data, separators=(',', ':'))
        
        # Add query parameters to URL if present
        query_string = urlencode(params) if params else ""
        if query_string:
            url = f"{url}?{query_string}"
        
        order_create = ambiguous_order_create or (
            method.upper() == "POST" and endpoint.rstrip("/") == "/trade-api/v2/portfolio/events/orders"
        )
        if order_create:
            # Decode the actual wire image once. A caller still has a reference
            # to its dict while we wait, including after the request leaves.
            supplied = json_data
            try:
                json_data = exchange_object(body)
                identifier(json_data["client_order_id"])
                identifier(json_data["ticker"])
            except (KeyError, TypeError, ValueError, RecursionError):
                raise KalshiOrderBlocked("Missing order request identity") from None
            # Recovery is restricted to the primary account and exchange.
            # Refuse any other partition before signing or sending a request.
            try:
                require_primary(json_data)
                if params is not None:
                    if not isinstance(params, dict):
                        raise ValueError
                    require_primary(params)
            except ValueError:
                raise KalshiOrderBlocked("Unsupported order scope") from None
            try:
                review_paths = DispatchState.locations()
                if dispatch_state is None:
                    dispatch_state = DispatchState.capture()
                if reviewed_limits is None:
                    reviewed_limits = _order_limits()
            except Exception:
                raise KalshiOrderBlocked("RISK_GATE_UNAVAILABLE") from None
        last_exception = None
        attempts = 1 if mutating or order_create else self.max_retries
        for attempt in range(attempts):
            # Keep the veto outside transport error handling. There was no
            # dispatch, so neither retry nor search for a missing response.
            await asyncio.sleep(0.2)
            if mutating and run_blocks_write():
                raise KalshiOrderBlocked("Bot mode changed before dispatch")
            if guarded_account is not None:
                # A manual fill can land during the wait. Confirm again before
                # signing, outside recovery. No order has left this process.
                try:
                    unchanged = order_create and await guarded_account() is True
                except asyncio.CancelledError:
                    stop_current_run()
                    raise
                except Exception:
                    unchanged = False
                if not unchanged:
                    stop_current_run()
                    reason = ("EXIT_QUANTITY_CHANGED" if order_create and json_data.get("reduce_only")
                              else "ENTRY_EXPOSURE_CHANGED")
                    raise KalshiOrderBlocked(reason)
            try:
                self.logger.debug(
                    "Preparing API request", method=method, has_auth=require_auth, attempt=attempt + 1
                )
            except Exception:
                if order_create:
                    raise KalshiOrderBlocked("Request preparation failed") from None
                raise KalshiAPIError("Request preparation failed") from None
            # A retry is a new read. Sign the original path again after the
            # wait, keeping query parameters out of the signed bytes.
            if require_auth:
                timestamp = str(int(time.time() * 1000))
                headers.update({
                    "KALSHI-ACCESS-KEY": self.api_key,
                    "KALSHI-ACCESS-TIMESTAMP": timestamp,
                    "KALSHI-ACCESS-SIGNATURE": self._sign_request(timestamp, method, endpoint),
                })
            if guarded_intent is not None:
                # A cooperating writer may have changed the local evidence.
                # Release the journal lock before rechecking time and stops.
                try:
                    reserved = order_create and guarded_intent() is True
                except Exception:
                    reserved = False
                if not reserved:
                    stop_current_run()
                    raise KalshiOrderBlocked("RESERVATION_CHANGED")
            if order_create:
                # Compare encoded terms, since False and 0 compare equal in
                # Python. Once dispatched, only the original terms can guide
                # acknowledgement checks or a read-only lookup.
                try:
                    same_request = (
                        json.dumps(supplied, separators=(',', ':')) == body
                        and (urlencode(params) if params else "") == query_string
                    )
                except (TypeError, ValueError, RuntimeError):
                    same_request = False
                if not same_request:
                    stop_current_run()
                    raise KalshiOrderBlocked("RESERVATION_CHANGED")
                try:
                    unchanged = dispatch_state.unchanged() and review_paths == DispatchState.locations()
                    stopped = dispatch_state.stopped()
                    if not stopped and unchanged:
                        unchanged = reviewed_limits == _order_limits()
                except Exception:
                    raise KalshiOrderBlocked("RISK_GATE_UNAVAILABLE") from None
                if stopped:
                    raise KalshiOrderBlocked("RISK_HALT: MANUAL_HALT")
                if not unchanged:
                    raise KalshiOrderBlocked("RISK_GATE_UNAVAILABLE")
            # The state and halt checks above may block on the filesystem.
            # Check the run and clock after that work, just before transport.
            # A veto here is still a local refusal, never an ambiguous request.
            if mutating and run_blocks_write():
                raise KalshiOrderBlocked("Bot mode changed before dispatch")
            if guarded_quote is not None and (
                not order_create
                or type(guarded_quote) is not MarketQuote
                or guarded_quote.ticker != json_data["ticker"]
                or not guarded_quote.current()
            ):
                raise KalshiOrderBlocked("MARKET_STALE")
            try:
                response = await self.client.request(
                    method=method,
                    url=url,
                    headers=headers,
                    content=body if body else None
                )
                
                response.raise_for_status()
                if "content-range" in response.headers:
                    raise ValueError("Incomplete response")
                if order_create:
                    # A plausible ID in any other response still needs read-only recovery.
                    if response.status_code != 201:
                        raise ValueError("Unconfirmed order creation")
                    data = exchange_object(response.content)
                    verify_acknowledgement(data, json_data)
                    return data
                if mutating and not response.content.strip():
                    # Some successful non-order writes have no response body.
                    return {"status_code": response.status_code, "empty_body": True}
                if not mutating and response.status_code != 200:
                    raise ValueError("Incomplete response")
                return exchange_object(response.content)
                
            except asyncio.CancelledError:
                if mutating:
                    stop_current_run()
                raise
            except httpx.HTTPStatusError as e:
                last_exception = e
                if order_create:
                    code = e.response.status_code
                    if 400 <= code < 500 and code not in (408, 409):
                        raise KalshiAPIError(f"Order refused with HTTP {code}", status_code=code) from None
                    return await self._resolve_order_create(json_data)
                if mutating:
                    code = e.response.status_code
                    if not 400 <= code < 500 or code in (408, 409):
                        stop_current_run()
                    raise KalshiAPIError(
                        f"Exchange change not confirmed (HTTP {code}). Verify before retrying.",
                        status_code=code,
                    ) from None
                # Retry rate limits and server errors on reads only.
                if e.response.status_code == 429 or e.response.status_code >= 500:
                    sleep_time = self.backoff_factor * (2 ** attempt)
                    self.logger.warning(
                        f"API request failed with status {e.response.status_code}. Retrying in {sleep_time:.2f}s...",
                        attempt=attempt + 1
                    )
                    await asyncio.sleep(sleep_time)
                else:
                    # Don't retry on other client errors (e.g., 400, 401, 404)
                    error_msg = f"HTTP {e.response.status_code}"
                    self.logger.error("API request failed without retry", error=error_msg)
                    raise KalshiAPIError(error_msg, status_code=e.response.status_code) from None
            except Exception as e:
                last_exception = e
                if order_create:
                    return await self._resolve_order_create(json_data)
                if mutating:
                    stop_current_run()
                    raise KalshiAPIError("Exchange change not confirmed. Verify before retrying.") from None
                if isinstance(e, (ValueError, RecursionError, httpx.DecodingError)):
                    # A contradictory page cannot be repaired by trying until a
                    # different snapshot parses. Start a new review later.
                    raise KalshiAPIError("Invalid or incomplete exchange response") from None
                self.logger.warning("Request failed. Retrying.", error_type=type(e).__name__)
                sleep_time = self.backoff_factor * (2 ** attempt)
                await asyncio.sleep(sleep_time)
        
        raise KalshiAPIError(f"API request failed after {attempts} attempts ({type(last_exception).__name__})")

    async def _resolve_order_create(self, submitted: Dict) -> Dict[str, Any]:
        """One submission only. Recover identity across both complete order lists.

        An order record is not a create response or proof of realized proceeds.
        Keep the recovery marker so consumers can require execution evidence.
        https://docs.kalshi.com/api-reference/orders/get-orders
        """
        # Freeze sibling tasks before the first lookup. Even a recovered ID
        # cannot tell the run what funds and inventory are still available.
        stop_current_run()
        self.logger.warning("Order acknowledgement uncertain. Checking order history.")
        try:
            found = await find_order_by_request(submitted["client_order_id"], submitted["ticker"], self)
            if found is not None:
                verify_submission(found, submitted)
                return {**found, "recovered_by_client_order_id": True}
        except Exception:
            # Do not leak a transport payload, account context or identifiers.
            pass
        raise KalshiOrderOutcomeUnknown(
            "Order outcome unknown. Hold the original request for review. No resend."
        ) from None

    async def get_balance(self) -> Dict[str, Any]:
        """Preserve dollar fields and supply whole-cent aliases for older consumers."""
        from kalshi_toolbox.utils.balances import amount_cents, validate_balance_reply

        response = await self._make_authenticated_request("GET", "/trade-api/v2/portfolio/balance")
        try:
            validate_balance_reply(response)
            result = dict(response)
            for field in ("balance", "portfolio_value"):
                if field in response or field + "_dollars" in response:
                    result[field] = amount_cents(response, field)
            return result
        except ValueError:
            raise KalshiAPIError("invalid balance response") from None
    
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
        response = await self._make_authenticated_request(
            "GET", f"/trade-api/v2/portfolio/orders/{order_path_id(order_id)}")
        try:
            return checked_order_response(response, order_id)
        except ValueError:
            raise KalshiAPIError("Could not verify order response") from None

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
        expiration_ts: Optional[int] = None,
        *,
        reduce_only: bool = False,
        guarded_quote: Optional[MarketQuote] = None,
        guarded_intent: Optional[Callable[[], bool]] = None,
        guarded_runtime: Optional[tuple[Path, Path]] = None,
        guarded_entry: Optional[Callable[[int], Awaitable[bool]]] = None,
        guarded_exit: Optional[SaleReview] = None,
    ) -> Dict[str, Any]:
        """
        Place a trading order.

        The configured principal cap applies to every order capable of opening
        exposure, including an ordinary sell. Only verified, exchange-enforced
        reductions are exempt. This per-order check cannot reserve a position
        against other writers, determine ownership or cover fees.
        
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
            reduce_only: Explicit sell with no expiry. Recheck the holding net of
                resting commitments and require a price-bounded IOC on the wire.
            guarded_quote: Local quote check for the guarded helpers. Never serialized.
            guarded_intent: Local reservation check after signing. Never serialized.
            guarded_runtime: State and stop locations from before the first account read.
            guarded_entry: Read-only check after the governor and again after the dispatch wait.
            guarded_exit: Require the inventory reviewed for an explicit close.
        
        Returns:
            Order response
        """
        if run_blocks_write():
            raise KalshiOrderBlocked("The current bot run forbids orders")
        if type(reduce_only) is not bool or (
            reduce_only and (not isinstance(action, str) or action.lower() != "sell"
                             or expiration_ts is not None)
        ):
            raise KalshiOrderBlocked("Invalid reduction request")
        if (not isinstance(client_order_id, str) or not client_order_id.strip()
                or client_order_id != client_order_id.strip()):
            raise KalshiAPIError("A stable client order ID is required")
        payload = build_order_v2_payload(
            ticker, client_order_id, side, action, count, type_,
            yes_price, no_price, expiration_ts, reduce_only=reduce_only,
        )
        requested_reduction = reduce_only
        if guarded_exit is not None and (not requested_reduction or type(guarded_exit) is not SaleReview):
            raise KalshiOrderBlocked("EXIT_QUANTITY_CHANGED")
        if requested_reduction and Decimal(payload["count"]) != Decimal(str(count)):
            raise KalshiOrderBlocked("Unsupported reduction precision")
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
        from kalshi_toolbox.utils.exposure import available_to_sell

        gate_error: Optional[str] = None
        try:
            from kalshi_toolbox.risk.risk_governor import RiskGovernor
            reviewed_limits = _order_limits()
            daily_pct, drawdown_pct, configured = reviewed_limits
            locations = DispatchState.locations()
            if guarded_runtime is not None and locations != guarded_runtime:
                stop_current_run()
                gate_error = "RESERVATION_CHANGED"
                raise ValueError("Runtime changed after reservation")
            gov = RiskGovernor(kalshi_client=self,
                               max_daily_loss_pct=daily_pct,
                               max_drawdown_pct=drawdown_pct)
            decision = await gov.check()
            observed = getattr(gov, "dispatch_state", None)
            dispatch = observed if isinstance(observed, DispatchState) else DispatchState.capture()
            if (DispatchState.locations() != locations or not dispatch.unchanged()
                    or _order_limits() != reviewed_limits):
                raise ValueError("Risk runtime changed during review")
            if (type(decision.halted) is not bool or type(decision.reasons) is not list
                    or any(type(r) is not str for r in decision.reasons)
                    or (not decision.halted and decision.reasons)
                    or type(decision.current_equity_cents) is not int):
                raise ValueError("Invalid risk decision")
            if decision.halted:
                safe = halt_reason_codes(decision.reasons)
                gate_error = "RISK_HALT" + (": " + ", ".join(safe) if safe else "")
                limit_only = bool(decision.reasons) and all(
                    r.startswith(("DAILY_LOSS:", "DRAWDOWN:")) for r in decision.reasons)
                verify_exit = limit_only and decision.current_equity_cents > 0 and action.lower() == "sell"
            else:
                if decision.current_equity_cents <= 0:
                    raise ValueError("Invalid risk decision")
                verify_exit = requested_reduction
                if not requested_reduction:
                    # V2 always quotes YES. An ask can open NO at the complement
                    # even if the writer intended to close a holding. Do not
                    # discount a balance that another fill could consume.
                    yes_cents = Fraction(payload["price"]) * 100
                    entry_cents = yes_cents if payload["side"] == "bid" else 100 - yes_cents
                    cost_cents = Fraction(payload["count"]) * entry_cents
                    cap_cents = decision.current_equity_cents * Fraction(str(configured)) / 100
                    if cost_cents > cap_cents:
                        gate_error = "POSITION_CAP"
            if verify_exit:
                # The limit-halt exception and explicit closes need the same
                # inventory evidence. Keep any halt until all pages agree.
                if guarded_exit is not None:
                    sale = await available_to_sell(self, ticker, side, with_evidence=True)
                    available = sale.available if sale == guarded_exit else None
                else:
                    available = await available_to_sell(self, ticker, side)
                if DispatchState.locations() != locations:
                    raise ValueError("Runtime changed during exit review")
                if self._within_held(count, available):
                    reduce_only = True
                    gate_error = None
                else:
                    gate_error = gate_error or "EXIT_QUANTITY_CHANGED"
        except Exception:
            gate_error = gate_error or "RISK_GATE_UNAVAILABLE"
            try:
                self.logger.warning("Risk checks unavailable. Order refused.")
            except Exception:
                pass
        if gate_error:
            if guarded_exit is not None:
                stop_current_run()
            raise KalshiOrderBlocked(gate_error)
        if guarded_entry is not None:
            try:
                ready = (action.lower() == "buy"
                         and await guarded_entry(decision.current_equity_cents) is True
                         and DispatchState.locations() == locations)
            except Exception:
                ready = False
            if not ready:
                stop_current_run()
                raise KalshiOrderBlocked("ENTRY_EXPOSURE_CHANGED")
        if reduce_only and not requested_reduction:
            payload = build_order_v2_payload(
                ticker, client_order_id, side, action, count, type_,
                yes_price, no_price, expiration_ts, reduce_only=True,
            )
        # ----------------------------------------------------------------------

        opts = {"guarded_quote": guarded_quote} if guarded_quote is not None else {}
        if guarded_intent is not None:
            opts["guarded_intent"] = guarded_intent
        if guarded_entry is not None or guarded_exit is not None:
            equity = decision.current_equity_cents

            async def recheck() -> bool:
                if guarded_entry is not None:
                    return await guarded_entry(equity)
                from kalshi_toolbox.utils.balances import balance_cents

                latest = await available_to_sell(self, ticker, side, with_evidence=True)
                cash, marks = balance_cents(await self.get_balance())
                return latest == guarded_exit and cash + marks == equity

            opts["guarded_account"] = recheck
        resp = await self._make_authenticated_request(
            "POST", "/trade-api/v2/portfolio/events/orders", json_data=payload,
            ambiguous_order_create=True, dispatch_state=dispatch, reviewed_limits=reviewed_limits, **opts,
        )
        # Backward-compat: legacy callers read resp["order"]["order_id"]. The v2
        # response is flat ({order_id, fill_count, ...}), so expose it both ways.
        if isinstance(resp, dict) and "order" not in resp:
            resp = {"order": resp, **resp}
        if reduce_only and isinstance(resp, dict):
            # This flag describes the submitted terms. Check fill_count separately.
            resp["reduce_only_ioc"] = True
        return resp
    
    @staticmethod
    def _within_held(count: Any, held: Optional[Decimal]) -> bool:
        """True iff the serialized count is positive and <= held floored to 2dp."""
        if (type(held) not in (Decimal, int, float) or type(count) not in (int, float)
                or not 0 < count < 10**17):
            return False
        if not (math.isfinite(count) and math.isfinite(held)):
            return False
        # Match the actual serialization. Formatting an integer with .2f
        # would first convert it to float and can lose a whole contract.
        sent = Decimal(f"{count:.2f}" if type(count) is float else f"{count}.00")
        # Since sent is already in hundredths, comparing against the exact
        # holding is equivalent to flooring held to that grid first.
        return 0 < sent <= Decimal(str(held))

    async def _held_on_side(self, ticker: str, side: str) -> Optional[Decimal]:
        """Contracts currently held on ``side`` of ``ticker``; None if unconfirmable."""
        try:
            from kalshi_toolbox.utils.exposure import position_for
            from kalshi_toolbox.utils.pagination import fetch_all_pages
            page_rows = await fetch_all_pages(
                self.get_positions, "market_positions", ticker=ticker, page_size=None
            )
            row = position_for(page_rows, ticker)
            if row is None or side.lower() not in ("yes", "no"):
                return None
            pos = position_size(row, ticker)
            return max(pos if side.lower() == "yes" else pos.copy_negate(), Decimal(0))
        except Exception:
            return None

    async def cancel_order(self, order_id: str) -> Dict[str, Any]:
        """Cancel an order (v2; the v1 /portfolio/orders/{id} path returns HTTP 410)."""
        if run_blocks_write():
            raise KalshiOrderBlocked("The current bot run forbids cancellations")
        return await self._make_authenticated_request(
            "DELETE", f"/trade-api/v2/portfolio/events/orders/{order_path_id(order_id)}"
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

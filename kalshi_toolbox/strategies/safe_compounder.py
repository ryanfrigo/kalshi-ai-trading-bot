"""
Safe Compounder Strategy

NO-side only, edge-based, capital-efficient.

STRATEGY:
- NO side ONLY
- Find near-certain outcomes (EV ~95-99¢)
- Edge = estimated true NO probability minus the lowest NO ask, required to exceed 3¢
- Lowest NO ask must be > 80¢
- Place resting order at lowest_no_ask - 1¢ (maker order)
- Position size: max 10% of total equity (cash plus positions) per position (Kelly
  optional), and never more than the cash left in the run after estimated fees

KEY INSIGHT: We estimate true probability dynamically:
- The signal is the higher of the YES last price and the current YES bid
  (lower = more certain NO wins). A YES bid above the last trade means the
  market moved against NO, so it lowers the estimate.
- Time to expiry amplifies certainty (if YES is at 3¢ with 2 days left, it's ~99%)
- We compare our EV estimate to the actual NO ask price
- Edge = EV - NO ask. Only trade when edge is at least 3¢.
- Edge comes only from the time bump: at most 4¢ inside 24 hours, 3¢ inside
  72 hours and 2¢ beyond that. With the default 3¢ minimum there are no
  signals beyond 72 hours.

Integrated with the repo's KalshiClient and DatabaseManager.
Available via: python cli.py run --safe-compounder
"""

import asyncio
import logging
import math
import time
import uuid
from datetime import datetime, timezone, timedelta
from threading import Lock
from typing import Dict, List, Optional, Tuple

import aiosqlite

from kalshi_toolbox.risk.risk_governor import OrderStop
from kalshi_toolbox.utils.account_pages import account_ticker, fetch_all_pages, inventory_units
from kalshi_toolbox.utils.funding import affordable_count, estimate_entry_cents, funding_from_balance
from kalshi_toolbox.utils.position_sizing import kelly_fraction

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------

# Skip sports/entertainment — too unpredictable for "near-certain" plays
SKIP_PREFIXES = [
    "KXNBA", "KXNFL", "KXNHL", "KXMLB", "KXUFC", "KXPGA", "KXATP",
    "KXEPL", "KXUCL", "KXLIGA", "KXSERIE", "KXBUNDES", "KXLIGUE",
    "KXWC", "KXMARMAD", "KXMAKEMARMAD", "KXWMARMAD", "KXRT-",
    "KXPERFORM", "KXACTOR", "KXBOND-", "KXOSCAR", "KXBAFTA", "KXSAG",
    "KXSNL", "KXSURVIVOR", "KXTRAITORS", "KXDAILY",
    "KXALBUM", "KXSONG", "KX1SONG", "KX20SONG", "KXTOUR-",
    "KXFEATURE", "KXGTA", "KXBIG10", "KXBIG12", "KXACC", "KXSEC",
    "KXAAC", "KXBIGEAST", "KXNCAAM", "KXCOACH", "KXMV",
    "KXCHESS", "KXBELGIAN", "KXEFL", "KXSUPER", "KXLAMIN",
    "KXWHATSON", "KXWOWHOCKEY",
    "KXMENTION", "KXTMENTION", "KXTRUMPMENTION", "KXTRUMPSAY",
    "KXSPEECH", "KXTSPEECH", "KXADDRESS",
]

SKIP_TITLE_PHRASES = [
    "mention", "say in", "speech mention", "address mention",
]

# Thresholds (all in dollar format 0.00-1.00)
MIN_VOLUME = 10
MIN_NO_ASK = 0.80      # Lowest NO ask must be > $0.80
MIN_EDGE = 0.03        # Edge (EV - price) must be > $0.03
MAX_POSITION_PCT = 0.10    # Max 10% of portfolio per position
USE_KELLY = True
MIN_CONFIDENCE = 0.4


# -----------------------------------------------------------------------
# Core math
# -----------------------------------------------------------------------

def should_skip(ticker: str) -> bool:
    upper = ticker.upper()
    return any(upper.startswith(p.upper()) for p in SKIP_PREFIXES)


def estimate_true_no_prob(yes_last: float, hours_to_expiry: float) -> float:
    """
    Estimate the true probability that NO wins.
    Returns estimated true NO probability in dollars (0.00-1.00).
    """
    base_prob = 1.0 - yes_last

    if hours_to_expiry <= 0:
        return base_prob

    if hours_to_expiry <= 24:
        if yes_last <= 0.05:
            return min(0.99, base_prob + 0.04)
        elif yes_last <= 0.10:
            return min(0.98, base_prob + 0.03)
        elif yes_last <= 0.15:
            return min(0.97, base_prob + 0.02)
        else:
            return min(0.96, base_prob + 0.01)
    elif hours_to_expiry <= 72:
        if yes_last <= 0.05:
            return min(0.99, base_prob + 0.03)
        elif yes_last <= 0.10:
            return min(0.97, base_prob + 0.02)
        else:
            return base_prob + 0.01
    elif hours_to_expiry <= 168:
        if yes_last <= 0.05:
            return min(0.98, base_prob + 0.02)
        elif yes_last <= 0.10:
            return min(0.96, base_prob + 0.01)
        else:
            return base_prob
    else:
        if yes_last <= 0.03:
            return min(0.97, base_prob + 0.01)
        return base_prob


def market_confidence_score(ticker: str, orderbook: dict, market: dict) -> Tuple[float, str]:
    """Return (confidence_score 0-1, reason_str) for a market."""
    reasons = []

    # Handle both new and old orderbook formats
    no_side = orderbook.get("no_dollars", orderbook.get("no", [])) or []
    yes_side = orderbook.get("yes_dollars", orderbook.get("yes", [])) or []

    all_levels = []
    for price_data, qty_data in yes_side:
        try:
            # Handle both old [price_cents, qty] and new [price_dollars_string, size_string]
            price = float(price_data)
            qty = int(float(qty_data))
            # Convert cents to dollars if needed
            if price > 1.0:
                price = price / 100.0
            all_levels.append((1.0 - price, qty))  # Convert YES to NO price in dollars
        except (ValueError, TypeError):
            continue
    
    for price_data, qty_data in no_side:
        try:
            price = float(price_data)
            qty = int(float(qty_data))
            # Convert cents to dollars if needed
            if price > 1.0:
                price = price / 100.0
            all_levels.append((price, qty))
        except (ValueError, TypeError):
            continue

    if all_levels:
        best_ask = min(p for p, q in all_levels)
        total_vol = sum(q for _, q in all_levels)
        vol_within_3c = sum(q for p, q in all_levels if p <= best_ask + 0.03)  # 3¢ = $0.03
        depth_ratio = vol_within_3c / max(total_vol, 1)
    else:
        depth_ratio = 0.0
        reasons.append("no book")

    best_no_ask = None
    if yes_side:
        try:
            highest_yes_bid = max(float(p) for p, q in yes_side)
            # Convert cents to dollars if needed
            if highest_yes_bid > 1.0:
                highest_yes_bid = highest_yes_bid / 100.0
            best_no_ask = 1.0 - highest_yes_bid
        except (ValueError, TypeError):
            pass
    
    best_no_bid = 0
    if no_side:
        try:
            best_no_bid = max(float(p) for p, q in no_side)
            # Convert cents to dollars if needed
            if best_no_bid > 1.0:
                best_no_bid = best_no_bid / 100.0
        except (ValueError, TypeError):
            pass

    if best_no_ask and best_no_bid > 0:
        spread = best_no_ask - best_no_bid
        spread_pct = spread / max(best_no_ask, 0.01)
        spread_score = max(0, 1.0 - (spread_pct / 0.10))
        if spread_pct > 0.05:
            reasons.append("wide spread")
    else:
        spread_score = 0.3
        if not reasons:
            reasons.append("unclear spread")

    volume = float(market.get("volume_fp", 0) or market.get("volume", 0) or 0)
    days_to_expiry = market.get("_days_to_expiry", 30)
    vol_per_day = volume / max(days_to_expiry, 1)
    volume_score = min(1.0, vol_per_day / 50.0)
    if vol_per_day < 10:
        reasons.append("thin volume")

    # Handle both new and old price formats
    yes_last = float(market.get("last_price_dollars", 0) or market.get("last_price", 0) or 0)
    # Convert old cent format to dollar format if needed
    if yes_last > 1.0:
        yes_last = yes_last / 100.0
    
    if best_no_ask:
        price_gap = abs(best_no_ask - (1.0 - yes_last))
        stability_score = max(0, 1.0 - (price_gap / 0.15))  # 15¢ = $0.15
        if price_gap > 0.08:  # 8¢ = $0.08
            reasons.append("price gap")
    else:
        stability_score = 0.3

    score = (
        depth_ratio * 0.30
        + spread_score * 0.30
        + volume_score * 0.25
        + stability_score * 0.15
    )

    reason_str = ", ".join(reasons) if reasons else "ok"
    return round(score, 3), reason_str


# -----------------------------------------------------------------------
# SafeCompounder class
# -----------------------------------------------------------------------

# Compatibility for callers of the old private import.
_fetch_all_pages = fetch_all_pages


def _has_last_price(m: Dict) -> bool:
    """True iff the market carries a last price > 0 (missing, "", 0 and "0.0000" all fail)."""
    for k in ("last_price_dollars", "last_price"):
        try:
            if float(m.get(k) or 0) > 0:
                return True
        except (TypeError, ValueError):
            continue
    return False


def _to_int_count(v) -> int:
    """Coerce a Kalshi count field to int. The v2 API returns these as strings
    ('0.00', '16.00'); comparing a str to an int raises TypeError."""
    try:
        return int(float(v or 0))
    except (TypeError, ValueError):
        return 0


def _preview_flag(value: object) -> bool:
    if type(value) is not bool:
        raise ValueError("dry_run must be a boolean")
    return value


class _Cycle:
    """Freeze the mode and watch the original stop flag from the first read."""

    def __init__(self, configured: bool, override: Optional[bool] = None):
        self.default_preview = _preview_flag(configured)
        self.preview = self.default_preview if override is None else _preview_flag(override)
        self.stop = None if self.preview else OrderStop()

    def blocked(self, configured: bool) -> bool:
        return self.stop is None or self.default_preview is not configured or self.stop.blocked()


class SafeCompounder:
    """
    Edge-based NO-side strategy integrated with repo's KalshiClient.

    Usage:
        compounder = SafeCompounder(client=kalshi_client, db_path="trading_system.db")
        await compounder.run()  # preview
    """

    def __init__(
        self,
        client,  # KalshiClient instance
        db_path: str = "trading_system.db",
        dry_run: bool = True,
        min_no_ask: int = MIN_NO_ASK,
        min_edge: int = MIN_EDGE,
        max_position_pct: float = MAX_POSITION_PCT,
        use_kelly: bool = USE_KELLY,
        min_confidence: float = MIN_CONFIDENCE,
    ):
        self.client = client
        self.db_path = db_path
        self.dry_run = _preview_flag(dry_run)
        self._running = Lock()
        self.min_no_ask = min_no_ask
        self.min_edge = min_edge
        self.max_position_pct = max_position_pct
        self.use_kelly = use_kelly
        self.min_confidence = min_confidence

    async def run(self, dry_run: Optional[bool] = None) -> Dict:
        """Run one scan. A submission override never arms a subsequent preview."""
        if not self._running.acquire(blocking=False):
            raise RuntimeError("A scan is already in progress on this instance")
        cycle = None
        try:
            cycle = _Cycle(self.dry_run, dry_run)
            return await self._scan(cycle)
        finally:
            # Preserve preview on either side of an override, even after a
            # failed or cancelled scan or a settings change during a lookup.
            if cycle and (cycle.default_preview or cycle.preview):
                self.dry_run = True
            self._running.release()

    async def _scan(self, cycle: _Cycle) -> Dict:
        start = time.time()

        logger.info("=" * 70)
        logger.info("SAFE COMPOUNDER v5 — EDGE-BASED NO-SIDE")
        logger.info(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        logger.info(
            "Rules: NO only | ask > $%.2f | edge > $%.2f | max %.0f%%/position | maker orders",
            self.min_no_ask, self.min_edge, self.max_position_pct * 100,
        )
        logger.info("=" * 70)

        # Get portfolio state
        funds = funding_from_balance(await self.client.get_balance())
        portfolio = funds.equity - funds.cash
        cash = funds.cash

        print(f"\n💰 Cash: ${cash/100:.2f} | Portfolio: ${portfolio/100:.2f} | "
              f"Total: ${(cash+portfolio)/100:.2f}\n", flush=True)

        # (Removed 2026-09-26) The legacy "cancel YES orders" step ran even in dry
        # mode and its deprecated `side` filter matched other strategies' NO
        # orders; with a working v2 cancel it would wipe the whole account's
        # resting book. This strategy must never cancel orders it didn't place.

        # Step 1: Fetch all markets
        print("\n📡 Step 1: Fetching all active markets...", flush=True)
        markets = await self._fetch_all_markets()
        print(f"  Fetched {len(markets)} markets", flush=True)

        # Step 2: Filter NO candidates
        print("\n🔍 Step 2: Finding NO-side candidates (YES ≤ $0.20)...", flush=True)
        candidates = self._find_no_candidates(markets)

        # Step 3: Orderbook + edge check
        print(f"\n📊 Step 3: Checking orderbooks for edge ≥ ${self.min_edge:.2f}...", flush=True)
        opportunities = await self._check_orderbook_and_price(candidates)

        # Display top opportunities
        sorted_opps = sorted(
            opportunities, key=lambda x: (-x["edge"], -x["annualized_roi"])
        )
        print(f"\n📋 Top Opportunities:", flush=True)
        for opp in sorted_opps[:20]:
            print(
                f"  NO ask:${opp['lowest_no_ask']:.2f} → our:${opp['our_price']:.2f} | "
                f"EV:${opp['true_no_prob']:.2f} edge:${opp['edge']:.2f} | "
                f"YES@${opp['yes_last']:.2f} | {opp['roi_pct']:.1f}% "
                f"({opp['annualized_roi']:.0f}%ann) | "
                f"{opp['days_to_expiry']}d | vol:{opp['volume']} | {opp['ticker']}",
                flush=True,
            )
            print(f"    {opp['title']}", flush=True)

        # Step 4: Place orders
        action = "Previewing" if cycle.preview else "Submitting"
        print(f"\nStep 4: {action} maker orders (ask - $0.01)...", flush=True)
        stats = await self._place_resting_orders(sorted_opps, portfolio, cash, cycle=cycle)

        elapsed = time.time() - start
        try:
            final = funding_from_balance(await self.client.get_balance())
        except Exception:
            logger.warning("Final balance unavailable. Check the account before another run.")
            final = None

        print(f"\n{'='*70}", flush=True)
        print(f"📊 SAFE COMPOUNDER REPORT", flush=True)
        print(f"{'='*70}", flush=True)
        print(f"  Markets scanned:      {len(markets)}", flush=True)
        print(f"  NO candidates:        {len(candidates)}", flush=True)
        print(f"  With edge > ${self.min_edge:.2f}:      {len(opportunities)}", flush=True)
        if cycle.preview:
            print(f"  Orders planned:       {stats['placed']} (preview only)", flush=True)
        else:
            print(f"  Submitted:            {stats['placed']}", flush=True)
            print("  Reconcile order IDs, fills and fees before counting any profit.", flush=True)
        print(f"  Skipped (existing):   {stats['skipped_existing']}", flush=True)
        print(f"  Errors:               {stats['errors']}", flush=True)
        print(f"  Limit value:          ${stats['total_deployed']/100:.2f} before fees", flush=True)
        if final is None:
            print("  Cash:                 unavailable (balance read failed)", flush=True)
            print("  Portfolio:            unavailable (balance read failed)", flush=True)
        else:
            print(f"  Cash:                 ${final.cash/100:.2f}", flush=True)
            print(f"  Portfolio:            ${(final.equity-final.cash)/100:.2f}", flush=True)
        print(f"  Elapsed:              {elapsed:.0f}s", flush=True)
        print(f"{'='*70}\n", flush=True)

        return stats

    async def _fetch_all_markets(self) -> List[Dict]:
        """Fetch all active markets from Kalshi via events API.
        
        The /markets endpoint now only returns MVE (parlay) tickers (KXMVE*).
        Real individual markets live under events, so we fetch events with
        nested markets to get the actual tradeable universe.
        Falls back to /markets if events API fails.
        """
        all_markets = []
        seen_tickers = set()
        
        # Primary: fetch via events API (gets real individual markets)
        cursor = None
        page = 0
        try:
            while True:
                params = {"status": "open", "limit": 100, "with_nested_markets": "true"}
                if cursor:
                    params["cursor"] = cursor
                
                resp = await self.client._make_authenticated_request(
                    "GET", "/trade-api/v2/events", params=params
                )
                events = resp.get("events", [])
                if not events:
                    break
                
                for event in events:
                    for m in event.get("markets", []):
                        ticker = m.get("ticker", "")
                        if ticker and ticker not in seen_tickers:
                            seen_tickers.add(ticker)
                            # Carry event category into market for filtering
                            m["_event_category"] = event.get("category", "")
                            m["_event_title"] = event.get("title", "")
                            all_markets.append(m)
                
                cursor = resp.get("cursor")
                if not cursor:
                    break
                
                page += 1
                if page > 100:  # Safety cap
                    break
                
                await asyncio.sleep(0.1)
        except Exception as e:
            logger.warning("Events API failed, falling back to /markets: %s", e)
        
        # Fallback: also fetch /markets for any we missed (includes MVE)
        if len(all_markets) < 100:
            logger.info("Few markets from events (%d), also fetching /markets", len(all_markets))
            cursor = None
            page = 0
            while True:
                try:
                    params = {"status": "open", "limit": 200}
                    if cursor:
                        params["cursor"] = cursor
                    
                    resp = await self.client.get_markets(**params)
                    markets = resp.get("markets", [])
                    for m in markets:
                        ticker = m.get("ticker", "")
                        if ticker and ticker not in seen_tickers:
                            seen_tickers.add(ticker)
                            all_markets.append(m)
                    
                    cursor = resp.get("cursor")
                    if not cursor or not markets:
                        break
                    
                    page += 1
                    if page > 50:
                        break
                    
                    await asyncio.sleep(0.1)
                except Exception as e:
                    logger.error("Error fetching markets page %d: %s", page, e)
                    break
        
        logger.info("Fetched %d unique markets (%d from events)", len(all_markets), len(seen_tickers))
        return all_markets

    def _find_no_candidates(self, markets: List[Dict]) -> List[Dict]:
        """Filter markets to NO-side candidates."""
        candidates = []
        now = datetime.now(timezone.utc)

        for m in markets:
            ticker = m.get("ticker", "")
            if should_skip(ticker):
                continue

            title = m.get("title")
            if not isinstance(title, str):
                continue  # unreadable title: the exclusion filter can't run, so skip
            title_lower = title.lower()
            if any(phrase in title_lower for phrase in SKIP_TITLE_PHRASES):
                continue

            try:
                vol = int(float(m.get("volume_fp", 0) or m.get("volume", 0) or 0))
            except (ValueError, TypeError):
                continue
            if vol < MIN_VOLUME:
                continue

            if not _has_last_price(m):
                continue  # no observed price: don't treat it as a 0% YES chance
            yes_last = float(m.get("last_price_dollars", 0) or m.get("last_price", 0) or 0)
            # Convert old cent format to dollar format if needed
            if yes_last > 1.0:
                yes_last = yes_last / 100.0
            if yes_last > 0.20:  # Only consider markets with YES ≤ $0.20
                continue

            close_time = m.get("close_time", "")
            hours_to_expiry = 720
            if close_time:
                try:
                    expiry = datetime.fromisoformat(close_time.replace("Z", "+00:00"))
                    hours_to_expiry = max(0, (expiry - now).total_seconds() / 3600)
                except Exception:
                    pass

            if hours_to_expiry <= 0:
                continue

            true_no_prob = estimate_true_no_prob(yes_last, hours_to_expiry)

            candidates.append({
                **m,
                "_true_no_prob": true_no_prob,
                "_hours_to_expiry": round(hours_to_expiry, 1),
                "_days_to_expiry": round(hours_to_expiry / 24, 1),
            })

        logger.info("Found %d NO-side candidates (YES last <= $0.20)", len(candidates))
        
        # Sort by estimated edge potential: lowest YES price + highest volume + soonest expiry
        # Then cap to top 500 to keep orderbook checks under ~1 minute
        MAX_ORDERBOOK_CHECKS = 200
        if len(candidates) > MAX_ORDERBOOK_CHECKS:
            candidates.sort(key=lambda c: (
                -c["_true_no_prob"],  # Highest estimated NO probability first
                -float(c.get("volume_fp", 0) or c.get("volume", 0) or 0),  # Highest volume
                c["_hours_to_expiry"],  # Soonest expiry
            ))
            logger.info("Capping to top %d candidates (from %d) for orderbook checks",
                        MAX_ORDERBOOK_CHECKS, len(candidates))
            candidates = candidates[:MAX_ORDERBOOK_CHECKS]
        
        return candidates

    async def _check_orderbook_and_price(self, candidates: List[Dict]) -> List[Dict]:
        """Check orderbooks and find trades with sufficient edge."""
        opportunities = []

        for i, m in enumerate(candidates):
            ticker = m["ticker"]
            true_no_prob = m["_true_no_prob"]

            try:
                ob_resp = await self.client.get_orderbook(ticker, depth=10)
                # Handle both new and old orderbook formats
                ob = ob_resp.get("orderbook_fp", ob_resp.get("orderbook", {})) or {}
                # No extra sleep — client already has 0.5s rate limiter
                if (i + 1) % 50 == 0:
                    logger.info("Orderbook progress: %d/%d checked", i + 1, len(candidates))
            except Exception as e:
                logger.debug("Orderbook fetch failed for %s: %s", ticker, e)
                continue

            conf_score, conf_reason = market_confidence_score(ticker, ob, m)
            if conf_score < self.min_confidence:
                logger.debug(
                    "Low confidence (%.2f) %s — %s", conf_score, ticker, conf_reason
                )
                continue

            # Handle both new and old orderbook formats
            yes_bids = ob.get("yes_dollars", ob.get("yes", []))
            no_bids = ob.get("no_dollars", ob.get("no", []))

            # No YES bids means no real NO ask; never invent one from the NO bids.
            if not yes_bids:
                logger.info("no NO ask: no YES bids (%s)", ticker)
                continue

            lowest_no_ask = None
            try:
                highest_yes_bid = max(float(b[0]) for b in yes_bids)
                # Convert cents to dollars if needed
                if highest_yes_bid > 1.0:
                    highest_yes_bid = highest_yes_bid / 100.0
                lowest_no_ask = 1.0 - highest_yes_bid
            except (ValueError, TypeError):
                pass

            best_no_bid = 0
            if no_bids:
                try:
                    best_no_bid = max(float(b[0]) for b in no_bids)
                    # Convert cents to dollars if needed
                    if best_no_bid > 1.0:
                        best_no_bid = best_no_bid / 100.0
                except (ValueError, TypeError):
                    pass

            if lowest_no_ask is None:
                continue

            if lowest_no_ask < self.min_no_ask:
                continue

            yes_last_val = float(m.get("last_price_dollars", 0) or m.get("last_price", 0) or 0)
            # Convert cents to dollars if needed
            if yes_last_val > 1.0:
                yes_last_val = yes_last_val / 100.0

            # A YES bid above the last trade is newer evidence against NO, not edge.
            true_no_prob = min(true_no_prob, estimate_true_no_prob(
                max(yes_last_val, highest_yes_bid), m["_hours_to_expiry"]))

            edge = true_no_prob - lowest_no_ask
            if edge < self.min_edge:
                continue

            our_price = lowest_no_ask - 0.01  # 1¢ = $0.01
            if our_price < self.min_no_ask:
                continue

            profit_per_contract = 1.0 - our_price
            roi_pct = profit_per_contract / our_price * 100
            days = m["_days_to_expiry"] if m["_days_to_expiry"] > 0 else 1
            annualized_roi = (profit_per_contract / our_price) * (365 / days) * 100

            opportunities.append({
                "ticker": ticker,
                "title": m.get("title", "")[:70],
                "side": "no",
                "yes_last": yes_last_val,
                "true_no_prob": true_no_prob,
                "lowest_no_ask": lowest_no_ask,
                "our_price": our_price,
                "edge": edge,
                "profit": profit_per_contract,
                "roi_pct": roi_pct,
                "annualized_roi": annualized_roi,
                "volume": int(float(m.get("volume_fp", 0) or m.get("volume", 0) or 0)),
                "days_to_expiry": m["_days_to_expiry"],
                "close_time": (m.get("close_time") or "")[:10],
                "best_no_bid": best_no_bid,
            })

            if (i + 1) % 25 == 0:
                logger.info(
                    "Checked %d/%d orderbooks, %d viable",
                    i + 1, len(candidates), len(opportunities),
                )

        logger.info(
            "%d opportunities with edge > $%.2f", len(opportunities), self.min_edge
        )
        return opportunities

    async def _place_resting_orders(
        self, opportunities: List[Dict], portfolio: int, cash: int, *, cycle: Optional[_Cycle] = None
    ) -> Dict:
        """Place NO-side resting orders at lowest_ask - 1¢."""
        from kalshi_toolbox.clients.kalshi_client import KalshiOrderNotSent, KalshiOrderOutcomeUnknown

        cycle = cycle or _Cycle(self.dry_run)
        stats = {
            "dry_run": cycle.preview,
            "placed": 0,
            "skipped_existing": 0,
            "skipped_size": 0,
            "filled": 0,
            "errors": 0,
            "total_potential_profit": 0,
            "total_deployed": 0,
        }

        # Get existing positions and orders. If either lookup fails the dedupe set
        # is unknowable: place nothing this run rather than risk doubling exposure.
        try:
            positions = await fetch_all_pages(self.client.get_positions, "market_positions")
            pos_tickers = {ticker for ticker, units in inventory_units(positions).items() if units}
        except Exception:
            logger.error("Incomplete positions lookup. Placing no orders this run.")
            stats["errors"] += 1
            return stats

        try:
            existing_orders = await fetch_all_pages(
                self.client.get_orders, "orders", status="resting")
            ord_tickers = {account_ticker(o) for o in existing_orders}
        except Exception:
            logger.error("Incomplete resting-orders lookup. Placing no orders this run.")
            stats["errors"] += 1
            return stats

        print(
            f"\n{'='*70}\nMAKER ORDERS — Portfolio: ${portfolio/100:.2f} | "
            f"Cash: ${cash/100:.2f} | {'DRY RUN' if cycle.preview else 'LIVE'}\n"
            f"Max per position: ${(portfolio + cash) * self.max_position_pct / 100:.2f} ({self.max_position_pct*100:.0f}%)\n"
            f"{'='*70}\n",
            flush=True,
        )

        for index, opp in enumerate(opportunities):
            ticker = opp["ticker"]

            if ticker in pos_tickers or ticker in ord_tickers:
                stats["skipped_existing"] += 1
                continue

            size_base = portfolio
            if not cycle.preview:
                # The risk governor reads equity again for each order. Size from the
                # lower figure, or a small drop since the scan refuses the order.
                try:
                    current = funding_from_balance(await self.client.get_balance()).equity
                except Exception:
                    logger.error("Balance unavailable before an order. Stopping the batch.")
                    stats["errors"] += len(opportunities) - index
                    break
                size_base = min(portfolio, current - cash)
            contracts = self._calculate_position_size(opp, size_base, cash)
            if contracts < 1:
                stats["skipped_size"] += 1
                continue

            price = opp["our_price"]
            # Hold the cash before sending: a failed call may still have posted the order.
            # Moving it to portfolio keeps the equity base the same for the whole run.
            held = estimate_entry_cents(contracts, int(round(price * 100)) / 100)
            cash -= held
            portfolio += held
            cost = contracts * price * 100  # Convert dollars to cents for cost calculation
            profit = contracts * opp["profit"] * 100  # Convert dollars to cents for profit calculation

            if cycle.preview:
                kelly_info = ""
                if self.use_kelly:
                    true_prob = opp["true_no_prob"]  # Already in 0-1 format
                    odds = (1.0 - price) / price  # Dollar format
                    kf = kelly_fraction(true_prob, odds)
                    kelly_info = f" kelly:{kf:.1%}"
                print(
                    f"  🏷️ [DRY] NO x{contracts} @ ${price:.2f} | "
                    f"ask:${opp['lowest_no_ask']:.2f} EV:${opp['true_no_prob']:.2f} "
                    f"edge:${opp['edge']:.2f} | "
                    f"+${profit/100:.2f} ({opp['roi_pct']:.1f}% / {opp['annualized_roi']:.0f}%ann) | "
                    f"{opp['days_to_expiry']}d{kelly_info}",
                    flush=True,
                )
                print(f"    {opp['ticker']} — {opp['title']}", flush=True)
                stats["placed"] += 1
                stats["total_potential_profit"] += profit
                stats["total_deployed"] += cost
                ord_tickers.add(ticker)
                continue

            # Custom clients may have no risk governor of their own. Once a stop
            # is observed, do not resume this batch even if the flag disappears.
            if cycle.blocked(self.dry_run):
                logger.warning("Halt, runtime or mode change. Stopping the batch.")
                stats["errors"] += len(opportunities) - index
                break

            try:
                # Convert dollar price to cents for API call
                price_cents = int(round(price * 100))
                client_order_id = str(uuid.uuid4())
                r = await self.client.place_order(
                    ticker=ticker,
                    client_order_id=client_order_id,
                    side="no",
                    action="buy",
                    count=contracts,
                    type_="limit",  # resting maker order at ask-1c (was defaulting to market/IOC -> never filled)
                    no_price=price_cents,
                )
                order = r.get("order", {})
                if r.get("recovered_by_client_order_id") or order.get("recovered_by_client_order_id"):
                    raise KalshiOrderOutcomeUnknown("Recovered order needs fill reconciliation")
                filled = _to_int_count(order.get("fill_count_fp", order.get("fill_count", 0)))

                if filled > 0:
                    stats["filled"] += filled
                print(f"  Submitted NO x{contracts} at limit ${price:.2f} | {ticker}", flush=True)

                stats["placed"] += 1
                stats["total_potential_profit"] += profit
                stats["total_deployed"] += cost
                ord_tickers.add(ticker)
                await asyncio.sleep(0.2)

            except (KalshiOrderNotSent, KalshiOrderOutcomeUnknown):
                logger.error("Risk refusal or unresolved order. Stopping the batch for review.")
                stats["errors"] += len(opportunities) - index
                break
            except Exception as e:
                print(f"  ❌ {ticker}: {e}", flush=True)
                stats["errors"] += 1
                await asyncio.sleep(0.3)

        return stats

    def _calculate_position_size(self, opp: Dict, portfolio: int, cash: int) -> int:
        """Size from total equity using Kelly or a fixed fraction, within the cash left.

        portfolio is the value of open positions in cents. It excludes cash.
        """
        equity = portfolio + cash
        max_position_value = int(equity * self.max_position_pct)
        price = opp["our_price"]  # Already in dollar format

        if self.use_kelly:
            true_prob = opp["true_no_prob"]  # Already in 0-1 format
            odds = (1.0 - price) / price  # Dollar format
            kf = kelly_fraction(true_prob, odds)
            half_kelly_f = kf * 0.5
            kelly_position = int(equity * half_kelly_f)
            position_value = min(kelly_position, max_position_value)
        else:
            position_value = max_position_value

        # Convert price to cents for position calculation
        price_cents = int(round(price * 100))
        contracts = position_value // price_cents  # 0 when one contract exceeds the cap
        contracts = min(contracts, affordable_count(cash, price_cents), 200)
        return contracts

    async def check_fills(self) -> None:
        """Check recent fills and resting orders."""
        bal = await self.client.get_balance()
        portfolio = bal.get("portfolio_value", 0)
        cash = bal.get("balance", 0)
        print(
            f"💰 Cash: ${cash/100:.2f} | Portfolio: ${portfolio/100:.2f} | "
            f"Total: ${(cash+portfolio)/100:.2f}",
            flush=True,
        )

        try:
            orders_resp = await self.client.get_orders(status="resting")
            resting = orders_resp.get("orders", [])
            no_resting = [o for o in resting if o.get("side") == "no"]
            yes_resting = [o for o in resting if o.get("side") == "yes"]
            print(
                f"📋 Resting: {len(no_resting)} NO, {len(yes_resting)} YES",
                flush=True,
            )
        except Exception:
            pass

        try:
            fills_resp = await self.client.get_fills(limit=20)
            fill_list = fills_resp.get("fills", [])
            print(f"\n📊 Last 20 fills:", flush=True)
            for f in fill_list:
                ticker = f.get("ticker", "")
                side = f.get("side", "")
                count = f.get("count", 0)
                if f.get("count_fp") is not None:
                    try:
                        c = float(f["count_fp"])
                        count = int(c) if c == int(c) else c
                    except (ValueError, TypeError):
                        count = f["count_fp"]
                leg = "no" if side == "no" else "yes"
                price = f.get(f"{leg}_price_dollars")
                if price is not None:
                    try:
                        price = float(price)
                    except (ValueError, TypeError):
                        pass
                else:
                    price = f.get(f"{leg}_price", f.get("yes_price", f.get("no_price", 0)))
                created = f.get("created_time", "")[:16]
                # Convert cents to dollars if needed for display
                if isinstance(price, (int, float)) and price > 1.0:
                    price_display = f"${price/100:.2f}"
                else:
                    price_display = f"${price:.2f}" if isinstance(price, (int, float)) else f"{price}¢"
                print(f"  {created} | {side} x{count} @ {price_display} | {ticker}", flush=True)
        except Exception:
            pass

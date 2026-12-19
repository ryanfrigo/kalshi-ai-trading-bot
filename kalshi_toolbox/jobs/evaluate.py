"""
Enhanced evaluation system with cost monitoring and trading performance analysis.
"""

import asyncio
import aiosqlite
from datetime import datetime, timedelta
from typing import Dict

from kalshi_toolbox.agent.costs import (
    DAILY_QUERY,
    GATEWAY,
    WRAPPER,
    Meter,
    compare,
    first_day,
    read_meter,
    usage_days,
)
from kalshi_toolbox.clients.usage_record import amount

from kalshi_toolbox.utils.database import DatabaseManager
from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.utils.logging_setup import get_trading_logger


def _read_wrapper() -> Meter:
    return read_meter(WRAPPER, datetime.now().date().isoformat())


async def analyze_ai_costs(db_manager: DatabaseManager) -> Dict:
    """Analyze AI spending patterns and provide cost optimization recommendations."""
    logger = get_trading_logger("cost_analysis")

    today = datetime.now().strftime("%Y-%m-%d")
    yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    week_ago = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")

    async with aiosqlite.connect(db_manager.db_path) as db:
        await db.execute("BEGIN")
        cursor = await db.execute(DAILY_QUERY, (first_day(today),))
        db_meter, days = usage_days(await cursor.fetchall(), today)
        daily_costs = {}
        for day in (today, yesterday):
            cost, analyses, decisions = days.get(day, (0.0, 0, 0))
            daily_costs[day] = {"cost": cost, "analyses": analyses, "decisions": decisions}

        # Most expensive markets by analysis cost
        cursor = await db.execute(
            """
            SELECT market_id, COUNT(*) as analysis_count, SUM(cost_usd) as total_cost,
                   AVG(cost_usd) as avg_cost, analysis_type
            FROM market_analyses 
            WHERE DATE(analysis_timestamp) BETWEEN ? AND ?
            GROUP BY market_id
            ORDER BY total_cost DESC
            LIMIT 10
        """,
            (week_ago, today),
        )
        expensive_markets = await cursor.fetchall()

        # Analysis type breakdown
        cursor = await db.execute(
            """
            SELECT analysis_type, COUNT(*) as count, SUM(cost_usd) as total_cost
            FROM market_analyses 
            WHERE DATE(analysis_timestamp) BETWEEN ? AND ?
            GROUP BY analysis_type
        """,
            (week_ago, today),
        )
        analysis_breakdown = await cursor.fetchall()

    # Counters overlap. Keep a cautious local high-water value for threshold
    # checks, but make the evidence status explicit even when that value is zero.
    gateway = read_meter(GATEWAY, today)
    wrapper = _read_wrapper()
    meters = {"database": db_meter, "gateway": gateway, "wrapper": wrapper}
    meter_status = compare(meters)
    known = [m for m in meters.values() if m.state == "current" and amount(m.cost)]
    today_cost = max((m.cost for m in known), default=0.0)
    xai_requests_today = wrapper.requests if wrapper in known and wrapper.requests else 0
    provider_requests = gateway.requests if gateway in known and gateway.requests else 0
    daily_costs[today]["cost"] = today_cost
    daily_costs[today]["xai_requests"] = xai_requests_today
    today_decisions = daily_costs[today]["decisions"]
    cost_per_decision = today_cost / max(1, today_decisions)

    weekly_cost = today_cost + sum(v[0] for day, v in days.items() if day != today)
    if meter_status == "unavailable":
        weekly_cost = None
    weekly_analyses = sum(v[1] for v in days.values())
    weekly_decisions = sum(v[2] for v in days.values())

    actual_limit = settings.trading.daily_ai_cost_limit
    soft_budget = settings.trading.daily_ai_budget
    if not amount(actual_limit) or not amount(soft_budget):
        meter_status = "unavailable"
        actual_limit = actual_limit if amount(actual_limit) else 0.0
        soft_budget = soft_budget if amount(soft_budget) else 0.0
    trading_paused = (
        meter_status == "unavailable"
        or today_cost >= actual_limit
        or any(m.paused and (m.cost or m.requests) for m in known)
    )
    recommendations = []
    if meter_status == "unavailable":
        recommendations.append(
            "Review model billing. A local cost record is pending, changed or unavailable."
        )
    elif meter_status == "different":
        recommendations.append(
            "Local counters differ. Compare the separate sources with the provider invoice."
        )
    if trading_paused and meter_status != "unavailable":
        recommendations.append(
            f"Trading PAUSED at the local AI limit. Review measured costs and limits. "
            f"Gateway requests {provider_requests}, wrapper requests {xai_requests_today}."
        )

    if today_cost > soft_budget * 0.8:
        recommendations.append(
            f"⚠️  Near soft budget threshold: ${today_cost:.3f} / ${soft_budget:.2f}"
        )

    if today_cost > actual_limit * 0.8:
        recommendations.append(f"🔴 Near local AI limit: ${today_cost:.3f} / ${actual_limit:.2f}")

    if cost_per_decision > settings.trading.max_ai_cost_per_decision:
        recommendations.append(f"💰 High cost per decision: ${cost_per_decision:.3f}")

    if (
        weekly_cost is not None and weekly_cost > soft_budget * 5
    ):  # More than 5 days of soft budget in a week
        recommendations.append("📈 Weekly spending trending high - consider tighter controls")

    if weekly_analyses > weekly_decisions * 3:  # Too many analyses relative to decisions
        recommendations.append("🔄 High analysis-to-decision ratio - improve filtering")

    logger.info(
        "AI Cost Analysis Report",
        meter_status=meter_status,
        total_recommendations=len(recommendations),
    )

    return {
        "daily_costs": daily_costs,
        "weekly_cost": weekly_cost,
        "cost_per_decision": cost_per_decision,
        "expensive_markets": expensive_markets,
        "analysis_breakdown": analysis_breakdown,
        "recommendations": recommendations,
        "trading_paused": trading_paused,
        "xai_requests_today": xai_requests_today,
        "actual_daily_limit": actual_limit,
        "provider_requests_today": provider_requests,
        "meter_status": meter_status,
        "meter_states": {name: view.state for name, view in meters.items()},
        "meter_amounts": {name: view.cost for name, view in meters.items() if view in known},
    }


async def analyze_trading_performance(db_manager: DatabaseManager) -> Dict:
    """Analyze trading performance and position management effectiveness."""
    logger = get_trading_logger("trading_performance")

    week_ago = (datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d')

    async with aiosqlite.connect(db_manager.db_path) as db:
        # Overall P&L
        cursor = await db.execute("""
            SELECT COUNT(*) as total_trades, SUM(pnl) as total_pnl,
                   AVG(pnl) as avg_pnl, SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as winning_trades
            FROM trade_logs WHERE DATE(exit_timestamp) >= ?
        """, (week_ago,))
        perf_stats = await cursor.fetchone()

        # Exit reason analysis
        cursor = await db.execute("""
            SELECT 
                CASE 
                    WHEN rationale LIKE '%market_resolution%' THEN 'market_resolution'
                    WHEN rationale LIKE '%stop_loss%' THEN 'stop_loss'
                    WHEN rationale LIKE '%take_profit%' THEN 'take_profit'
                    WHEN rationale LIKE '%time_based%' THEN 'time_based'
                    ELSE 'other'
                END as exit_reason,
                COUNT(*) as count,
                AVG(pnl) as avg_pnl
            FROM trade_logs 
            WHERE DATE(exit_timestamp) >= ?
            GROUP BY exit_reason
        """, (week_ago,))
        exit_reasons = await cursor.fetchall()

        # Current open positions analysis
        cursor = await db.execute("""
            SELECT COUNT(*) as open_positions,
                   AVG((julianday('now', 'localtime') - julianday(timestamp)) * 24) as avg_hours_held
            FROM positions WHERE status = 'open'
        """)
        position_stats = await cursor.fetchone()

    total_trades = perf_stats[0] if perf_stats and perf_stats[0] is not None else 0
    total_pnl = perf_stats[1] if perf_stats and perf_stats[1] is not None else 0.0
    winning_trades = perf_stats[3] if perf_stats and perf_stats[3] is not None else 0
    win_rate = (winning_trades / max(1, total_trades)) if total_trades > 0 else 0.0

    logger.info("Trading performance analysis completed")

    return {
        'total_trades': total_trades,
        'total_pnl': total_pnl,
        'win_rate': win_rate,
        'exit_reasons': exit_reasons,
        'position_stats': position_stats
    }


async def run_evaluation():
    """
    Enhanced evaluation job that analyzes both costs and trading performance.
    """
    logger = get_trading_logger("evaluation")
    logger.info("Starting enhanced evaluation job.")
    
    try:
        db_manager = DatabaseManager()
        await db_manager.initialize()
        # Analyze AI costs and efficiency
        cost_analysis = await analyze_ai_costs(db_manager)
        
        # Analyze trading performance
        await analyze_trading_performance(db_manager)
        
        # Generate overall system health summary
        daily_cost = cost_analysis['daily_costs'][datetime.now().strftime('%Y-%m-%d')]['cost']
        actual_limit = cost_analysis.get('actual_daily_limit', settings.trading.daily_ai_budget)
        if actual_limit:
            budget_utilization = daily_cost / actual_limit
        else:
            # A zero/unset limit with any spend is over budget, not "0% used".
            budget_utilization = float("inf") if daily_cost > 0 else 0
        trading_paused = cost_analysis.get('trading_paused', False)
        
        xai_requests_today = cost_analysis.get('xai_requests_today', 0)
        meter_status = cost_analysis.get('meter_status')
        health_status = "🟢 HEALTHY"
        if meter_status == "unavailable":
            health_status = "🔴 REVIEW AI USAGE"
        elif trading_paused and (
            daily_cost > 0 or xai_requests_today > 0 or cost_analysis.get("provider_requests_today", 0) > 0
        ):
            health_status = "🔴 PAUSED — DAILY LIMIT REACHED"
        elif meter_status == "different":
            health_status = "🟡 REVIEW AI USAGE"
        elif meter_status == "empty":
            health_status = "NO USAGE EVIDENCE"
        elif meter_status == "partial":
            health_status = "🟡 PARTIAL AI USAGE"
        elif budget_utilization > 0.9:
            health_status = "🔴 OVER BUDGET"
        elif budget_utilization > 0.7:
            health_status = "🟡 HIGH USAGE"
        
        logger.info(
            "System Health Summary",
            status=health_status,
            daily_budget_used=("unavailable" if meter_status in ("unavailable", "empty") else f"{budget_utilization:.1%}"),
            meter_status=meter_status,
            total_recommendations=len(cost_analysis['recommendations']),
        )
        
        # If costs are high, suggest immediate actions
        if budget_utilization > 0.8:
            logger.warning(
                "HIGH COST ALERT: Consider immediate actions",
                suggestions=[
                    "Increase analysis_cooldown_hours",
                    "Raise min_volume_for_ai_analysis threshold", 
                    "Enable skip_news_for_low_volume",
                    "Reduce max_analyses_per_market_per_day"
                ]
            )
    
    except Exception:
        logger.error("Error in evaluation job", error="evaluation_failed")

if __name__ == "__main__":
    asyncio.run(run_evaluation())

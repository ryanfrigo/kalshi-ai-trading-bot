#!/usr/bin/env python3
"""
Kalshi toolbox -- command-line interface.

One entry point for the account, risk, order and measurement tools:
    python cli.py health       Verify API connection, database and configuration
    python cli.py status       Show balance and open positions
    python cli.py brief        Account snapshot plus risk-governor state
    python cli.py trade        Place one risk-gated order
    python cli.py run          Run an example strategy (paper mode by default)

Run ``python cli.py --help`` for the full command list.
"""

import argparse
import asyncio
import math
import os
import sys
import time
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path


# ---------------------------------------------------------------------------
# Subcommand implementations
# ---------------------------------------------------------------------------

def cmd_run(args: argparse.Namespace) -> None:
    """Start the example trading strategy (lower-risk settings by default)."""
    from kalshi_toolbox.utils.logging_setup import setup_logging

    log_level = getattr(args, "log_level", "INFO")
    setup_logging(log_level=log_level)

    live = getattr(args, "live", False)
    paper = getattr(args, "paper", False)
    disciplined = getattr(args, "disciplined", False)
    safe_compounder = getattr(args, "safe_compounder", False)

    if live and paper:
        print("Error: --live and --paper are mutually exclusive.")
        sys.exit(1)

    live_mode = live and not paper

    if live_mode:
        print("⚠️  WARNING: LIVE TRADING MODE ENABLED")
        print("   This will use real money and place actual trades.")

    # --safe-compounder mode: edge-based NO-side only
    if safe_compounder:
        _run_safe_compounder(
            live_mode=live_mode,
            loop=getattr(args, "loop", False),
            interval=getattr(args, "interval", 300),
        )
        return

    # DEFAULT: AI directional example strategy. One OpenRouter call per
    # decision, with a fallback chain on error.
    print("🤖  AI DIRECTIONAL MODE (default)")
    print("   Single-model OpenRouter call per decision (fallback chain on error).")
    print("   Position size and loss limits come from the risk governor and settings.py; category scores are display-only (cli.py scores).")
    print("   Use --safe-compounder for conservative math-only mode.")

    from kalshi_toolbox.bot import TradingBot
    from kalshi_toolbox.strategies.category_scorer import CategoryScorer
    from kalshi_toolbox.strategies.portfolio_enforcer import PortfolioEnforcer

    # Apply disciplined settings overrides
    from kalshi_toolbox.config import settings as cfg
    cfg.settings.trading.min_confidence_to_trade = 0.45
    cfg.settings.trading.max_position_size_pct = 3.0
    cfg.settings.trading.kelly_fraction = 0.25
    cfg.max_drawdown = 0.15
    cfg.max_sector_exposure = 0.30

    bot = TradingBot(live_mode=live_mode)
    try:
        asyncio.run(bot.run())
    except KeyboardInterrupt:
        print("\nTrading bot stopped by user.")


def _run_safe_compounder(
    live_mode: bool = False,
    loop: bool = False,
    interval: int = 300,
) -> None:
    """Run the Safe Compounder strategy.

    When ``loop`` is True, run the strategy repeatedly with ``interval``
    seconds between cycles until the user sends Ctrl-C.
    """
    from kalshi_toolbox.clients.kalshi_client import KalshiClient
    from kalshi_toolbox.strategies.safe_compounder import SafeCompounder

    print("🔒 SAFE COMPOUNDER MODE")
    print("   NO-side only | Edge-based | Near-certain outcomes")
    if not live_mode:
        print("   DRY RUN — no real orders will be placed")
    if loop:
        print(f"   Continuous mode — re-running every {interval}s. Ctrl-C to stop.")

    async def _run_once():
        client = KalshiClient()
        try:
            compounder = SafeCompounder(
                client=client,
                dry_run=not live_mode,
            )
            return await compounder.run()
        finally:
            await client.close()

    async def _run_forever():
        cycle = 0
        while True:
            cycle += 1
            print(f"\n──── Cycle {cycle} — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ────")
            try:
                await _run_once()
            except Exception as exc:
                # One bad cycle shouldn't kill the loop. Log and keep going.
                print(f"Cycle {cycle} failed: {exc}. Continuing after {interval}s.")
            print(f"\n⏳ Sleeping {interval}s before next cycle...")
            await asyncio.sleep(interval)

    try:
        if loop:
            asyncio.run(_run_forever())
        else:
            asyncio.run(_run_once())
    except KeyboardInterrupt:
        print("\nSafe Compounder stopped by user.")


def cmd_daily(args: argparse.Namespace) -> None:
    """Bounded once-through daily run: kill switch -> governed trade -> snapshot.

    Unlike ``run`` (an infinite loop), ``daily`` executes a single cycle and
    exits — the right shape for a cron/launchd schedule. The risk governor runs
    FIRST: if the account is down past the daily-loss or drawdown limit (or a
    manual halt file exists), new buys are skipped (exits still allowed).
    """
    from kalshi_toolbox.utils.logging_setup import setup_logging

    setup_logging(log_level=getattr(args, "log_level", "INFO"))
    live = getattr(args, "live", False)

    async def _daily() -> None:
        from kalshi_toolbox.clients.kalshi_client import KalshiClient
        from kalshi_toolbox.strategies.safe_compounder import SafeCompounder
        from kalshi_toolbox.risk.risk_governor import RiskGovernor
        from kalshi_toolbox.data.collector import snapshot_account

        client = KalshiClient()
        try:
            gov = RiskGovernor(kalshi_client=client)
            decision = await gov.check()

            print("=" * 60)
            print(f"  DAILY RUN — {'LIVE' if live else 'DRY-RUN'} — {datetime.now():%Y-%m-%d %H:%M}")
            print("=" * 60)
            print(
                f"  Governor: {'🛑 HALTED' if decision.halted else '✅ OK'} | "
                f"equity ${decision.current_equity_cents/100:.2f} | "
                f"day P&L ${decision.daily_pnl_cents/100:+.2f} | "
                f"dd {decision.drawdown_pct:.1f}%"
            )
            for r in decision.reasons:
                print(f"   ! {r}")

            await snapshot_account(
                client, tag="daily_open",
                meta={"governor": decision.to_dict(), "live": live},
            )

            trade_live = live and not decision.halted
            if decision.halted and live:
                print("  Governor HALTED — skipping new buys (exits still allowed).")

            compounder = SafeCompounder(client=client, dry_run=not trade_live)
            results = await compounder.run()

            snap = await snapshot_account(
                client, tag="daily_close",
                meta={"results": results, "live": live, "halted": decision.halted},
            )

            print("=" * 60)
            print(
                f"  RESULT: orders={results.get('placed', 0)} "
                f"filled={results.get('filled', 0)} "
                f"deployed=${results.get('total_deployed', 0)/100:.2f} "
                f"errors={results.get('errors', 0)} | "
                f"equity ${snap['equity_cents']/100:.2f}"
            )
            print("=" * 60)
        finally:
            await client.close()

    try:
        asyncio.run(_daily())
    except KeyboardInterrupt:
        print("\nDaily run interrupted by user.")


def cmd_brief(args: argparse.Namespace) -> None:
    """Print a structured situational-awareness snapshot for the agent (JSON)."""
    import json
    from kalshi_toolbox.utils.logging_setup import setup_logging

    setup_logging(log_level="WARNING")

    async def _b() -> None:
        from kalshi_toolbox.clients.kalshi_client import KalshiClient
        from kalshi_toolbox.agent.toolbelt import account_brief

        client = KalshiClient()
        try:
            print(json.dumps(await account_brief(client), indent=2))
        finally:
            await client.close()

    asyncio.run(_b())


def cmd_trade(args: argparse.Namespace) -> None:
    """Place ONE guarded, journaled order — the agent's hands. Dry by default."""
    import json
    from kalshi_toolbox.utils.logging_setup import setup_logging

    setup_logging(log_level="WARNING")

    async def _t() -> None:
        from kalshi_toolbox.clients.kalshi_client import KalshiClient
        from kalshi_toolbox.agent.toolbelt import place_guarded_order

        client = KalshiClient()
        try:
            res = await place_guarded_order(
                client, ticker=args.ticker, side=args.side, count=args.count,
                price=args.price, type_=args.type, rationale=args.rationale or "",
                est_prob=args.est_prob, category=args.category or "",
                max_position_pct=args.max_pct, dry=not args.live,
                method=getattr(args, "method", None),
                require_flat=getattr(args, "require_flat", False),
                min_net_edge_cents=getattr(args, "min_net_edge_cents", None),
                override_policy=getattr(args, "override_policy", False),
                expiration_ts=(int(time.time()) + args.expires_min * 60) if getattr(args, "expires_min", None) else None,
            )
            print(json.dumps(res, indent=2))
        finally:
            await client.close()

    asyncio.run(_t())


def cmd_close(args: argparse.Namespace) -> None:
    """Close (sell) a single position with a marketable limit. Dry by default."""
    import json
    from kalshi_toolbox.utils.logging_setup import setup_logging

    setup_logging(log_level="WARNING")

    async def _c() -> None:
        from kalshi_toolbox.clients.kalshi_client import KalshiClient
        from kalshi_toolbox.agent.toolbelt import close_position

        client = KalshiClient()
        try:
            res = await close_position(
                client, ticker=args.ticker, count=args.count, price=args.price,
                rationale=args.rationale or "close position", dry=not args.live,
            )
            print(json.dumps(res, indent=2))
        finally:
            await client.close()

    asyncio.run(_c())


def cmd_settle(args: argparse.Namespace) -> None:
    """Record settled outcomes and report realized edge (win-rate, P&L)."""
    import json
    from kalshi_toolbox.utils.logging_setup import setup_logging

    setup_logging(log_level="WARNING")

    async def _s() -> None:
        from kalshi_toolbox.clients.kalshi_client import KalshiClient
        from kalshi_toolbox.agent.settle import (
            fetch_settlements, settlement_pnl, record_settlements,
            summarize_settlements, load_settlements,
        )

        client = KalshiClient()
        try:
            raw = await fetch_settlements(client, limit=300)
            mine = [s for s in (settlement_pnl(r) for r in raw) if s]
            new = record_settlements(mine)
            summary = summarize_settlements(load_settlements())
            print(json.dumps({"new_this_run": len(new), "new": new, "realized_edge": summary}, indent=2))
        finally:
            await client.close()

    asyncio.run(_s())


def cmd_fills(args: argparse.Namespace) -> None:
    """Reconcile the decision journal against actual order fills.

    A journal record is written at order placement, but a resting maker order
    can be cancelled unfilled (or partially filled) afterwards. This command
    reads each open order and the resting list, voids journal records whose
    orders never filled, and shrinks partially-filled counts — so calibration
    and the Edge Policy only ever learn from trades that actually executed.
    Pass --dry for a read-only preview.
    """
    import json
    from kalshi_toolbox.utils.logging_setup import setup_logging

    setup_logging(log_level="WARNING")
    dry = getattr(args, "dry", False)

    async def _f() -> None:
        from kalshi_toolbox.clients.kalshi_client import KalshiClient
        from kalshi_toolbox.agent.journal import load_journal, reconcile_fills, write_journal
        from kalshi_toolbox.agent.pending import resolve_pending, _fill, _TERMINAL
        from kalshi_toolbox.utils.account_pages import fetch_all_pages

        journal = load_journal()
        client = KalshiClient()
        skipped: list = []
        fills: list = []
        try:
            # Resolve outcome_unknown records first (read-only GETs); resolved
            # ones then flow through the normal fill reconciliation below.
            journal, pending_changes = await resolve_pending(journal, client)
            candidates = [
                r for r in journal
                if r.get("order_id") and not r.get("outcome") and not r.get("voided")
            ]
            # Every page, and raise on a bad reply. An order in this set is left alone.
            resting = await fetch_all_pages(client.get_orders, "orders", status="resting")
            resting_ids = {o.get("order_id") for o in resting if o.get("order_id")}
            # Ask the order itself. Only an order that says it ended, with a fill count
            # that fits its status, is evidence: a void is permanent, and an empty
            # list reply can't be told from a real empty result.
            for rec in candidates:
                oid = rec["order_id"]
                if oid in resting_ids:
                    continue
                try:
                    order = (await client.get_order(oid))["order"]
                    filled = _fill(order)
                    status = order["status"]
                    if order["order_id"] != oid or status not in _TERMINAL \
                            or (status == "executed" and filled == 0):
                        raise ValueError("order hasn't proved it ended")
                    fills.append({"order_id": oid, "count_fp": filled})
                except Exception:
                    # Fail safe: no evidence -> record stays untouched.
                    skipped.append({"ticker": rec.get("ticker"), "order_id": oid})
                    resting_ids.add(oid)
        finally:
            await client.close()

        updated, changes = reconcile_fills(journal, fills, resting_ids)
        changes = pending_changes + changes
        if changes and not dry:
            write_journal(updated)
        print(json.dumps({
            "dry": dry,
            "records": len(journal),
            "checked": len(candidates),
            "changes": changes,
            "skipped_no_evidence": skipped,
            "written": bool(changes and not dry),
        }, indent=2))

    asyncio.run(_f())


def cmd_learnings(args: argparse.Namespace) -> None:
    """Reconcile settled outcomes into the journal, then surface candidate learnings.

    The integrated LEARN step: pull live settlements, join them back into
    decision_journal.jsonl (filling each trade's outcome), print the calibration
    and per-category/side edge tables, run the deterministic flag-rules over those
    tables, and append any genuinely NEW candidate learnings to learnings.jsonl.

    Defaults to writing back reconciled outcomes + new learnings. Pass --dry for a
    read-only preview (no journal or learnings writes). Pass --json for machine
    output instead of the human tables.
    """
    import json
    from datetime import date as _date
    from kalshi_toolbox.utils.logging_setup import setup_logging

    setup_logging(log_level="WARNING")

    dry = getattr(args, "dry", False)
    as_json = getattr(args, "json", False)
    today = _date.today().isoformat()

    async def _l() -> None:
        from kalshi_toolbox.clients.kalshi_client import KalshiClient
        from kalshi_toolbox.agent.settle import fetch_settlements, settlement_pnl
        from kalshi_toolbox.agent.journal import load_journal, write_journal, DEFAULT_JOURNAL_PATH
        from kalshi_toolbox.agent.learnings import (
            reconcile_outcomes, calibration_table, edge_breakdown,
            flag_rules, append_learnings, load_learnings, DEFAULT_LEARNINGS_PATH,
        )

        client = KalshiClient()
        try:
            raw = await fetch_settlements(client, limit=300)
        finally:
            await client.close()

        settlements = [s for s in (settlement_pnl(r) for r in raw) if s]
        journal = load_journal()
        reconciled, newly = reconcile_outcomes(journal, settlements)
        if not dry and newly:
            write_journal(reconciled, DEFAULT_JOURNAL_PATH)

        calibration = calibration_table(reconciled)
        edges = edge_breakdown(reconciled)
        candidates = flag_rules(calibration, edges, today)
        if dry:
            existing = {(c.get("kind"), c.get("claim")) for c in load_learnings(DEFAULT_LEARNINGS_PATH)}
            new_learnings = [c for c in candidates if (c.get("kind"), c.get("claim")) not in existing]
        else:
            new_learnings = append_learnings(candidates, DEFAULT_LEARNINGS_PATH)

        if as_json:
            print(json.dumps({
                "date": today,
                "dry": dry,
                "reconciled": newly,
                "settled_total": sum(1 for r in reconciled if r.get("outcome")),
                "calibration": calibration,
                "edges": edges,
                "candidates": candidates,
                "new_learnings": new_learnings,
            }, indent=2))
            return

        print("=" * 64)
        print(f"  LEARNINGS — {today}{'  (DRY: no writes)' if dry else ''}")
        print("=" * 64)
        print(f"  Reconciled this run: {newly} new outcome(s)")
        settled_n = sum(1 for r in reconciled if r.get("outcome"))
        print(f"  Settled journal trades: {settled_n} / {len(reconciled)}")
        print()

        print("  CALIBRATION (predicted vs. actual win-rate)")
        if calibration:
            print(f"  {'bucket':<14} {'n':>4} {'pred':>7} {'actual':>7}")
            print(f"  {'-'*14} {'-'*4} {'-'*7} {'-'*7}")
            for b in calibration:
                print(f"  {b['bucket']:<14} {b['n']:>4} {b['predicted']:>6.0%} {b['actual']:>6.0%}")
        else:
            print("  (no settled trades with est_prob yet)")
        print()

        print("  EDGE BREAKDOWN")
        for dim in ("by_category", "by_side", "by_method"):
            table = edges.get(dim, {})
            if not table:
                continue
            print(f"  {dim.replace('by_', 'by ')}:")
            print(f"    {'group':<18} {'n':>4} {'WR':>6} {'P&L':>9} {'entryEdge':>9} {'realEdge':>9}")
            for label, s in sorted(table.items()):
                wr = f"{s['win_rate']:.0%}" if s['win_rate'] is not None else "n/a"
                ee = f"{s['avg_entry_edge']:+.3f}" if s['avg_entry_edge'] is not None else "n/a"
                re_ = f"{s['realized_edge']:+.3f}" if s['realized_edge'] is not None else "n/a"
                print(f"    {label[:18]:<18} {s['n']:>4} {wr:>6} ${s['pnl']:>7.2f} {ee:>9} {re_:>9}")
        print()

        print("  CANDIDATE LEARNINGS")
        if not candidates:
            print("  (none flagged — no n>=5 group is losing and no band is overconfident)")
        for c in candidates:
            is_new = c in new_learnings
            tag = "NEW" if is_new else "seen"
            print(f"  [{tag}] ({c['confidence']}/{c['kind']}) {c['claim']}")
        if not dry:
            print()
            print(f"  Appended {len(new_learnings)} new learning(s) to learnings.jsonl")
        print("=" * 64)

    asyncio.run(_l())


def _render_policy(policy: dict) -> None:
    """Human-readable view of an Edge Policy. Shared by `policy` and `improve`."""
    meta = policy.get("meta", {})
    print("=" * 64)
    print(f"  EDGE POLICY — {meta.get('generated_date', '?')}"
          f"   (derived from {meta.get('settled_n', 0)} settled trades)")
    print("=" * 64)
    if meta.get("fictional"):
        print("  Fictional example. No account data or saved policy used.")
    print("  Groups with fewer than 5 settled trades get no rule.")
    print()

    print("  BLOCKS — categories or methods with losses in this sample")
    blocks = sorted(policy.get("blocks", []), key=lambda b: b.get("pnl", 0))
    if blocks:
        for b in blocks:
            print(f"    {b['dimension']}={b['label'][:22]:<22} "
                  f"n={b['n']:>3}   pnl=${b['pnl']:>9.2f}")
    else:
        print("    (none — no n>=5 category/method is net-negative)")
    print()

    print("  SIDE WARNINGS — advisory only")
    warnings = sorted(policy.get("warnings", []), key=lambda w: w.get("pnl", 0))
    if warnings:
        for w in warnings:
            print(f"    side={w['label'][:6]:<6} n={w['n']:>3}   "
                  f"pnl=${w['pnl']:>9.2f}")
    else:
        print("    (none)")
    print()

    print("  HAIRCUTS — lower estimates to reflect observed outcomes")
    haircuts = policy.get("haircuts", [])
    if haircuts:
        for h in haircuts:
            print(f"    {h['band']:<14} n={h['n']:>3}   "
                  f"gap {100 * h['gap']:.0f} percentage points → shrink est_prob to {h['shrink_to']:.2f}")
    else:
        print("    (none — no band met the sample and gap thresholds)")
    print("=" * 64)


def cmd_demo(args: argparse.Namespace) -> None:
    """Run two bots on generated markets. No keys, no account, no real orders."""
    from kalshi_toolbox.sim.commands import run_demo

    run_demo(days=args.days, seed=args.seed, quiet=args.quiet)


def cmd_backtest(args: argparse.Namespace) -> None:
    """Run trusted strategy files on generated or captured observations."""
    from kalshi_toolbox.sim.commands import run_backtest

    sys.exit(run_backtest(
        strategy=args.strategy, corpus_dir=args.corpus, outcomes_path=args.outcomes,
        start=args.start, end=args.end, cash=args.cash, count=args.count,
        max_orders_per_day=args.max_orders_per_day, fetch=not args.no_fetch, as_json=args.json,
        demo=args.demo, seed=args.seed, compare=args.compare,
    ))


def cmd_policy(args: argparse.Namespace) -> None:
    """Show the data-driven Edge Policy your settled record earns. Read-only.

    Derives the policy LIVE from your local settled data (the authoritative
    settlements log + your decision journal) and prints it: which category/method
    groups to BLOCK, which sides to warn on, which est_prob bands to haircut. This
    is the honest gate — it never asserts a rule a thin (n<5) sample can't support.

    Pass --demo to compare three fictional decisions offline. Pass --json for
    machine output. Only `cli improve` pulls settlements and saves the policy.
    """
    import json
    from datetime import date as _date
    from kalshi_toolbox.agent.journal import load_journal, DEFAULT_JOURNAL_PATH
    from kalshi_toolbox.agent.settle import load_settlements, DEFAULT_SETTLEMENTS_PATH
    from kalshi_toolbox.agent.learnings import edge_breakdown, calibration_table
    from kalshi_toolbox.agent.policy import build_settled_records, derive_policy, load_policy
    from kalshi_toolbox.agent.policy_history import rules

    today = _date.today().isoformat()
    if getattr(args, "demo", False):
        from kalshi_toolbox.agent.policy_demo import example_decisions, sample_records
        journal, settlements = sample_records()
    else:
        settlements = load_settlements(DEFAULT_SETTLEMENTS_PATH)
        journal = load_journal(DEFAULT_JOURNAL_PATH)

    records = build_settled_records(journal, settlements)
    policy = derive_policy(edge_breakdown(records), calibration_table(records), date=today)
    if getattr(args, "demo", False):
        policy["meta"]["fictional"] = True
        policy["examples"] = example_decisions(policy)

    if getattr(args, "json", False):
        print(json.dumps(policy, indent=2))
        return

    _render_policy(policy)
    if getattr(args, "demo", False):
        print("  Each YES decision carries the same advisory warning.")
        for row in policy["examples"]:
            estimate = f"{row['est_prob']:.0%}"
            if "adjusted_est_prob" in row:
                estimate += f" → {row['adjusted_est_prob']:.0%}"
            print(f"    {row['category']:<10} {estimate:<12} {row['verdict']}")
        print("  ALLOW clears this check only. No orders are sent.")
        return
    active = load_policy()
    if active is None:
        print("  No active gate saved yet. Run `cli improve` to persist this as")
        print("  the pre-trade gate in the active runtime directory.")
    elif not isinstance(active, dict) or rules(active) != policy:
        print("  NOTE: the saved active gate differs from this fresh derivation.")
        print("  Run `cli improve` to update it.")


def cmd_improve(args: argparse.Namespace) -> None:
    """Run the self-improvement loop: settle → reconcile → re-derive → persist.

    The visible heartbeat of the learning system. It pulls Kalshi's authoritative
    settlements, reconciles them into the decision journal (filling outcomes),
    re-derives the Edge Policy from the whole settled record, diffs it against the
    currently-saved gate to show WHAT the newest settlements changed and why, then
    saves the new policy as the active pre-trade gate.

    Default writes (records settlements, reconciles the journal, saves the policy).
    Pass --dry for a full read-only preview (no writes anywhere). --json for
    machine output. Falls back to the local settlements log if the live pull fails
    (e.g. no keys), so the loop still runs offline.

    Keep a saved gate if the sample shrinks or prior evidence disappears.
    Stop on unreadable files. Preserve the old files for independent review.
    """
    import json
    from datetime import date as _date
    from kalshi_toolbox.utils.logging_setup import setup_logging

    setup_logging(log_level="WARNING")
    dry = getattr(args, "dry", False)
    as_json = getattr(args, "json", False)
    today = _date.today().isoformat()

    async def _i() -> None:
        from kalshi_toolbox.agent.settle import (
            fetch_settlements, settlement_pnl, unseen_settlements,
            load_settlements, DEFAULT_SETTLEMENTS_PATH,
        )
        from kalshi_toolbox.agent.journal import load_journal, DEFAULT_JOURNAL_PATH
        from kalshi_toolbox.agent.learnings import reconcile_outcomes, edge_breakdown, calibration_table
        from kalshi_toolbox.agent.policy import (
            merge_settlement_records, derive_policy, diff_policy,
            fictional_policy, load_policy, policy_is_well_formed, DEFAULT_POLICY_PATH,
        )
        from kalshi_toolbox.agent.policy_history import history, hold_reason, rules, save_improvement
        from kalshi_toolbox.agent.runtime import record_path
        from kalshi_toolbox.utils.usage_files import record_version

        gate_path = record_path(DEFAULT_POLICY_PATH)
        revision = record_version(gate_path)
        loaded = load_policy(gate_path)
        if fictional_policy(loaded):
            print("  Fictional policy found. Restore the verified account history before "
                  "rebuilding the gate. Nothing was written.", file=sys.stderr)
            sys.exit(1)
        if record_version(gate_path) != revision or (
            revision is not None and not policy_is_well_formed(loaded)
        ):
            print(f"  Saved gate at {gate_path} is unreadable, so trading stays refused and "
                  f"nothing was written. Preserve and verify the original before rebuilding.", file=sys.stderr)
            sys.exit(1)

        journal = load_journal(DEFAULT_JOURNAL_PATH)
        settlements = load_settlements(DEFAULT_SETTLEMENTS_PATH)
        if not journal.complete or not settlements.complete:
            print("  Incomplete local records. Preserve the originals and review damaged rows.",
                  file=sys.stderr)
            sys.exit(1)

        # 1. SETTLE — pull authoritative outcomes (fall back to local on failure).
        pulled = 0
        mine: list = []
        try:
            from kalshi_toolbox.clients.kalshi_client import KalshiClient
            client = KalshiClient()
            try:
                raw = await fetch_settlements(client, limit=300)
            finally:
                await client.close()
            mine = [s for s in (settlement_pnl(r) for r in raw) if s]
            pulled = len(mine)
        except Exception as exc:  # offline / no keys — use what we already have
            print(f"  (live settlement pull unavailable: {exc}; using local log)", file=sys.stderr)

        additions = unseen_settlements(settlements, mine)
        settlements.extend(additions)

        # 2. RECONCILE — join settlements back into the journal.
        reconciled, newly = reconcile_outcomes(journal, settlements)

        # 3. DERIVE — re-derive the policy from the whole settled record. Reuse
        # the reconciled list from step 2 (single reconciliation per run).
        records = merge_settlement_records(reconciled, settlements)
        new_policy = derive_policy(
            edge_breakdown(records), calibration_table(records), date=today)

        # 4. DIFF — what did the newest settlements change?
        old_policy = loaded or {"meta": {}, "blocks": [], "warnings": [], "haircuts": []}
        new_policy["_history"] = history(records, settlements)
        reason = hold_reason(old_policy, new_policy)
        gate_kept = reason is not None
        if gate_kept:
            if reason == "fewer_settled":
                why = (f"it came from {old_policy['meta']['settled_n']} settled trades, "
                       f"this run has {new_policy['meta']['settled_n']}")
            else:
                why = "the recorded history is missing or changed"
            print(f"  (saved gate kept: {why}. No updates saved. Review the original "
                  f"inputs for {gate_path}.)", file=sys.stderr)
            new_policy = old_policy
        delta = diff_policy(old_policy, new_policy)

        # 5. PERSIST — recheck the input snapshots and install the policy last.
        if not dry and not gate_kept:
            if record_path(DEFAULT_POLICY_PATH) != gate_path:
                raise ValueError("Runtime changed while reconciling policy.")
            save_improvement(gate_path, revision, new_policy, reconciled, settlements,
                             new_outcomes=bool(newly), new_settlements=bool(additions))

        if as_json:
            print(json.dumps({
                "date": today, "dry": dry, "settlements_pulled": pulled,
                "reconciled": newly, "gate_kept": gate_kept, "gate_reason": reason,
                "diff": delta, "policy": rules(new_policy),
            }, indent=2))
            return

        _render_policy(new_policy)
        print(f"  LOOP: pulled {pulled} settlement(s), reconciled {newly} new outcome(s)")
        print()
        print("  CHANGES since the last saved gate:")
        changed = False
        for b in delta["added_blocks"]:
            changed = True
            print(f"    + BLOCK {b['dimension']}={b['label']} (n={b['n']}, ${b['pnl']:.2f})")
        for b in delta["removed_blocks"]:
            changed = True
            print(f"    - unblock {b['dimension']}={b['label']}")
        for h in delta["changed_haircuts"]:
            changed = True
            print(f"    ~ haircut {h['band']}: shrink {h['was']} → {h['now']}")
        if not changed:
            print("    (no change — the newest settlements didn't move the gate)")
        print()
        if dry:
            print("  DRY: nothing written (no settlements recorded, journal + gate untouched).")
        elif gate_kept:
            print(f"  Kept the saved gate → {gate_path}")
        else:
            print(f"  Saved active gate → {gate_path}")
        print("=" * 64)

    try:
        asyncio.run(_i())
    except (OSError, ValueError):
        print("  Policy update unconfirmed. Check the local files for changes or damage "
              "before retrying.", file=sys.stderr)
        sys.exit(1)


def cmd_edge(args: argparse.Namespace) -> None:
    """Prove (or disprove) edge against the sharp Kalshi book — the headline metric.

    The edge-measurement harness. Pull live settlements, reconcile them into the
    decision journal (in memory — this command writes nothing), then score my
    settled trades: Brier / log-loss calibration, realized edge-vs-book
    attribution (did my fills beat the price the book charged?), the calibration
    curve, and an out-of-sample (forward-only) honesty split. Prints an honest,
    gated verdict that refuses to claim edge on thin (n<10) or non-forward data.

    Read-only: it MEASURES, it never trades or writes. Pass --json for machine
    output instead of the human table.
    """
    import json
    from datetime import date as _date
    from kalshi_toolbox.utils.logging_setup import setup_logging

    setup_logging(log_level="WARNING")

    as_json = getattr(args, "json", False)
    today = _date.today().isoformat()

    async def _e() -> None:
        from kalshi_toolbox.clients.kalshi_client import KalshiClient
        from kalshi_toolbox.agent.settle import fetch_settlements, settlement_pnl
        from kalshi_toolbox.agent.journal import load_journal
        from kalshi_toolbox.agent.learnings import reconcile_outcomes
        from kalshi_toolbox.agent.edge import edge_report

        client = KalshiClient()
        try:
            raw = await fetch_settlements(client, limit=300)
        finally:
            await client.close()

        settlements = [s for s in (settlement_pnl(r) for r in raw) if s]
        journal = load_journal()
        # Read-only: reconcile in memory only; we never persist here.
        reconciled, _ = reconcile_outcomes(journal, settlements)
        report = edge_report(reconciled, today)
        _print_edge_report(report, as_json)

    asyncio.run(_e())


def _print_edge_report(report: dict, as_json: bool) -> None:
    """Render an ``edge_report`` dict as JSON or a human table. Pure presentation."""
    import json

    if as_json:
        print(json.dumps(report, indent=2))
        return

    def _fmt_metric(m):
        return f"{m['value']:.4f} (n={m['n']})" if m else "n/a (no scorable trades)"

    print("=" * 70)
    print(f"  EDGE vs. THE BOOK — {report['date']}")
    print("=" * 70)
    print(
        f"  Settled: {report['n_settled']}  |  "
        f"forward: {report['n_forward']}  |  "
        f"suspect: {report['n_suspect']}  |  "
        f"unknown: {report['n_unknown']}"
    )
    print("  (only FORWARD-settled trades — market resolved AFTER I traded —")
    print("   count toward edge; suspect/unknown are excluded as un-confirmable.)")
    print()
    print(f"  Brier score:  {_fmt_metric(report['brier'])}   (lower better; 0.25 = coin flip)")
    print(f"  Log loss:     {_fmt_metric(report['log_loss'])}   (lower better)")
    print()

    ev = report["edge_vs_book"]
    overall = ev.get("overall")
    print("  EDGE vs. BOOK (realized win-rate − price the book charged)")
    if overall:
        print(
            f"    overall: n={overall['n']}  won={overall['realized_winrate']:.0%}  "
            f"implied={overall['mean_implied']:.0%}  "
            f"edge={overall['edge_vs_book']:+.4f}  "
            f"pnl/contract=${overall['pnl_per_contract']:+.3f}"
        )
    else:
        print("    (no forward-settled trades with a fill price yet)")

    for dim_key, dim_label in (("by_category", "by category"), ("by_side", "by side")):
        table = ev.get(dim_key, {})
        if not table:
            continue
        print(f"    {dim_label}:")
        print(f"      {'group':<18} {'n':>4} {'won':>6} {'implied':>8} {'edge':>9} {'pnl/ct':>9}")
        for label, s in sorted(table.items()):
            print(
                f"      {label[:18]:<18} {s['n']:>4} {s['realized_winrate']:>5.0%} "
                f"{s['mean_implied']:>7.0%} {s['edge_vs_book']:>+9.4f} "
                f"${s['pnl_per_contract']:>+7.3f}"
            )
    print()

    cal = report["calibration_table"]
    print("  CALIBRATION (predicted vs. actual win-rate, forward trades)")
    if cal:
        print(f"    {'bucket':<14} {'n':>4} {'pred':>7} {'actual':>7}")
        for b in cal:
            print(f"    {b['bucket']:<14} {b['n']:>4} {b['predicted']:>6.0%} {b['actual']:>6.0%}")
    else:
        print("    (no forward-settled trades with est_prob yet)")
    print()

    print(f"  VERDICT: {report['verdict']}")
    print("=" * 70)


def cmd_report(args: argparse.Namespace) -> None:
    """Render a private record report in the active runtime directory.

    Reads only what the loop already persists — the settlements corpus, the
    decision journal, and the saved Edge Policy — and renders one markdown
    report about your own account. Works fully offline; the live account
    snapshot is best-effort and the report notes its absence rather than
    failing. Pass --stdout to print instead of writing the file.
    """
    from datetime import date as _date
    from kalshi_toolbox.agent.runtime import save_report
    from kalshi_toolbox.utils.logging_setup import setup_logging

    setup_logging(log_level="WARNING")

    from kalshi_toolbox.agent.edge import edge_report
    from kalshi_toolbox.agent.journal import load_journal
    from kalshi_toolbox.agent.learnings import reconcile_outcomes
    from kalshi_toolbox.agent.policy import load_policy
    from kalshi_toolbox.agent.report import render_report
    from kalshi_toolbox.agent.settle import load_settlements, summarize_settlements

    settlements = load_settlements()
    journal = load_journal()
    # In-memory only — this command never writes journal or settlement state.
    reconciled, _ = reconcile_outcomes(journal, settlements)

    equity = None
    try:
        async def _brief() -> dict:
            from kalshi_toolbox.clients.kalshi_client import KalshiClient
            from kalshi_toolbox.agent.toolbelt import account_brief

            client = KalshiClient()
            try:
                return await account_brief(client)
            finally:
                await client.close()

        equity = asyncio.run(_brief())
    except Exception:
        pass  # offline render is a supported mode, not an error

    # A governor peak re-baseline must not hide the all-time drawdown.
    from kalshi_toolbox.risk.risk_governor import resolve_audit_path

    audit = resolve_audit_path()
    if equity and audit.exists():
        import json

        rebases = [json.loads(l) for l in audit.read_text().splitlines() if l.strip()]
        rebases = [r for r in rebases if r.get("action") == "rebase_peak"]
        if rebases:
            equity["rebase"] = {
                "date": rebases[-1]["new"]["date"],
                "prior_peak_cents": max(r["old"]["peak_equity_cents"] for r in rebases),
            }

    md = render_report(
        date=_date.today().isoformat(),
        equity=equity,
        settle_summary=summarize_settlements(settlements),
        edge=edge_report(reconciled, _date.today().isoformat()),
        policy=load_policy(),
    )
    if getattr(args, "stdout", False):
        print(md)
        return
    out = save_report(md)
    print(f"wrote {out}")


def cmd_verify(args: argparse.Namespace) -> None:
    """Adversarial-verify a single ticker: research -> skeptic -> deterministic verdict.

    Reads the LIVE orderbook to get the executable NO ask we'd fade, fetches the
    market title for context, then runs the research/skeptic/calibrator pipeline
    (``kalshi_toolbox.agent.verify.run_verify``) with the OpenRouter client injected as the
    LLM. The verdict gate is deterministic — it recomputes the edge in points and
    only says BUY_NO when the fade survives the skeptic AND clears every discipline
    rule. Never places orders or writes the journal; records AI spend in the local DB.
    Pass --json
    for machine output.
    """
    import json
    import re
    from kalshi_toolbox.utils.logging_setup import setup_logging

    setup_logging(log_level="WARNING")

    as_json = getattr(args, "json", False)
    ticker = args.ticker
    research_file = getattr(args, "research_file", None)

    async def _run() -> dict:
        from kalshi_toolbox.clients.kalshi_client import KalshiClient
        from kalshi_toolbox.agent.verify import run_verify

        client = KalshiClient()
        try:
            # 1. Live executable NO ask off the orderbook (best no_ask = 1 - best yes bid).
            ob = await client.get_orderbook(ticker, depth=10)
            o = ob.get("orderbook_fp", {}) or {}
            yes = [(float(p), float(s)) for p, s in (o.get("yes_dollars") or [])]
            yb = max((p for p, _s in yes), default=None)  # best yes bid
            no_ask = round(1 - yb, 2) if yb is not None else None
            if no_ask is None or no_ask <= 0:
                raise RuntimeError(
                    f"no executable NO ask for {ticker} (empty/one-sided book) — nothing to fade"
                )

            # 2. Human question/title — best-effort, never crash on a missing field.
            question = ticker
            try:
                m = (await client.get_market(ticker)).get("market", {}) or {}
                etitle = m.get("title") or m.get("event_title") or ""
                sub = m.get("yes_sub_title") or m.get("subtitle") or m.get("no_sub_title") or ""
                combined = (etitle + (" :: " + sub if sub else "")).strip(" :")
                if combined:
                    question = combined
            except Exception:  # noqa: BLE001
                pass

            candidate = {"ticker": ticker, "question": question, "no_ask": no_ask}

            # 3. The injected LLM: an operator research file when supplied
            #    (agent-native, no API key), else the OpenRouter adapter.
            if research_file:
                from pathlib import Path as _Path
                from kalshi_toolbox.agent.verify import make_operator_llm

                payload = json.loads(_Path(research_file).read_text(encoding="utf-8"))
                llm_call = make_operator_llm(payload)
            else:
                from kalshi_toolbox.clients.openrouter_client import OpenRouterClient
                from kalshi_toolbox.utils.database import DatabaseManager
                from json_repair import repair_json

                db_manager = DatabaseManager()
                await db_manager.initialize()
                or_client = OpenRouterClient(db_manager=db_manager)

                async def llm_call(prompt: str, schema: dict) -> dict:
                    schema_keys = ", ".join(schema.get("required", []))
                    full = (
                        prompt
                        + f"\n\nReturn ONLY a JSON object with these keys: {schema_keys}. "
                        "No markdown, no prose."
                    )
                    raw = await or_client.get_completion(
                        full, temperature=0.1, max_tokens=2000,
                        strategy="verify", query_type="verify",
                    )
                    if raw is None:
                        raise RuntimeError("LLM unavailable (daily limit hit or all models failed)")
                    # Robust JSON parse: ```json fence, then bare {...}, then repair.
                    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", raw, re.DOTALL)
                    if fence:
                        json_str = fence.group(1)
                    else:
                        bare = re.search(r"\{.*\}", raw, re.DOTALL)
                        if not bare:
                            raise RuntimeError(f"no JSON object in LLM response: {raw[:200]!r}")
                        json_str = bare.group(0)
                    try:
                        return json.loads(json_str)
                    except json.JSONDecodeError:
                        repaired = repair_json(json_str)
                        if not repaired:
                            raise RuntimeError(f"could not parse/repair LLM JSON: {json_str[:200]!r}")
                        return json.loads(repaired)

            # 4. Run the pure pipeline with the injected IO.
            verdict = await run_verify(candidate, llm_call)
            return {"candidate": candidate, "verdict": verdict}
        finally:
            await client.close()

    out = asyncio.run(_run())
    candidate = out["candidate"]
    verdict = out["verdict"]

    if as_json:
        print(json.dumps(verdict, indent=2))
        return

    no_ask = float(candidate["no_ask"])
    implied_yes = round((1.0 - no_ask) * 100.0)
    print("=" * 70)
    print(f"  ADVERSARIAL VERIFY — {verdict['ticker']}")
    if research_file:
        print(f"  (research source: operator file {research_file} — judgments supplied,")
        print("   edge still recomputed off the live book)")
    print("=" * 70)
    print(f"  {candidate['question']}")
    print(f"  NO ask: {no_ask:.2f}  (implied YES {implied_yes}%)")
    print("-" * 70)
    print(f"  recommend:  {verdict['recommend']}   (size: {verdict['size_hint']})")
    print(f"  edge:       {verdict['edge_pts']:+d} pts   survives skeptic: {verdict['survives']}")
    print(f"  true-YES:   {verdict['true_yes']:.0f}%   direction: {verdict['direction']}")
    print()
    print(f"  {verdict['note']}")
    print("=" * 70)


def cmd_status(args: argparse.Namespace) -> None:
    """Show current portfolio status: balance, positions, and P&L."""

    async def _status() -> None:
        from kalshi_toolbox.clients.kalshi_client import KalshiClient
        from kalshi_toolbox.utils.account_pages import fetch_all_pages

        client = KalshiClient()
        try:
            # Fetch balance
            balance_resp = await client.get_balance()
            balance_cents = balance_resp.get("balance", 0)
            balance_usd = balance_cents / 100.0

            # Fetch positions — Kalshi API v2 returns event_positions and market_positions
            portfolio_value_cents = balance_resp.get("portfolio_value", 0)
            portfolio_value_usd = portfolio_value_cents / 100.0

            # Every page: one page undercounts a large account and looks complete.
            event_positions = await fetch_all_pages(client.get_positions, "event_positions")
            active_positions = [
                p for p in event_positions
                if float(p.get("event_exposure_dollars", "0")) > 0
            ]

            # Display
            print("=" * 56)
            print("  PORTFOLIO STATUS")
            print("=" * 56)
            print(f"  Available Cash:     ${balance_usd:>10,.2f}")
            print(f"  Position Value:     ${portfolio_value_usd:>10,.2f}")
            print(f"  Total Portfolio:    ${balance_usd + portfolio_value_usd:>10,.2f}")
            print(f"  Active Positions:   {len(active_positions):>10}")

            total_exposure = 0.0
            total_realized_pnl = 0.0
            total_fees = 0.0

            if active_positions:
                print()
                print(f"  {'Event':<30} {'Exposure':>10} {'Cost':>10} {'P&L':>10} {'Fees':>8}")
                print(f"  {'-'*30} {'-'*10} {'-'*10} {'-'*10} {'-'*8}")

                for pos in active_positions:
                    ticker = pos.get("event_ticker", "???")
                    exposure = float(pos.get("event_exposure_dollars", "0"))
                    cost = float(pos.get("total_cost_dollars", "0"))
                    pnl = float(pos.get("realized_pnl_dollars", "0"))
                    fees = float(pos.get("fees_paid_dollars", "0"))
                    total_exposure += exposure
                    total_realized_pnl += pnl
                    total_fees += fees
                    print(
                        f"  {ticker:<30} ${exposure:>8.2f} ${cost:>8.2f} "
                        f"${pnl:>8.2f} ${fees:>6.2f}"
                    )

                print()
                print(f"  Total Exposure:     ${total_exposure:>10,.2f}")
                print(f"  Total Realized P&L: ${total_realized_pnl:>10,.2f}")
                print(f"  Total Fees Paid:    ${total_fees:>10,.2f}")

            print("=" * 56)
        finally:
            await client.close()

    try:
        asyncio.run(_status())
    except Exception as exc:
        print(f"Error fetching status: {exc}")
        sys.exit(1)


def cmd_scores(args: argparse.Namespace) -> None:
    """Show current category scores from the scoring system."""

    async def _scores():
        from kalshi_toolbox.strategies.category_scorer import CategoryScorer
        scorer = CategoryScorer()
        await scorer.initialize()
        scores = await scorer.get_all_scores()
        print(scorer.format_scores_table(scores))
        print()
        print("  Key: Score < 30 = BLOCKED | Alloc = max portfolio % allowed")
        print()

    try:
        asyncio.run(_scores())
    except Exception as exc:
        print(f"Error fetching scores: {exc}")
        sys.exit(1)


def cmd_history(args: argparse.Namespace) -> None:
    """Show trade history with category breakdown."""
    limit = getattr(args, "limit", 50)

    async def _history():
        import aiosqlite

        db_path = Path(__file__).parent.parent / "trading_system.db"
        if not db_path.exists():
            print("No trading database found.")
            return

        async with aiosqlite.connect(str(db_path)) as db:
            db.row_factory = aiosqlite.Row

            # Fresh installs lack trade_logs; don't create it, just say so.
            # blocked_trades only exists if PortfolioEnforcer has run, so it's optional.
            cur = await db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name IN ('trade_logs', 'blocked_trades')"
            )
            tables = {r[0] for r in await cur.fetchall()}
            if "trade_logs" not in tables:
                print("No trade history yet.")
                return
            cur = await db.execute("SELECT COUNT(*) FROM trade_logs")
            if not (await cur.fetchone())[0]:
                print("No trade history yet.")
                return

            # Overall stats
            cursor = await db.execute("""
                SELECT
                    COUNT(*) as total,
                    SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins,
                    SUM(pnl) as total_pnl,
                    AVG(pnl) as avg_pnl
                FROM trade_logs
            """)
            overview = await cursor.fetchone()

            print("=" * 70)
            print("  TRADE HISTORY")
            print("=" * 70)
            if overview and overview["total"]:
                total = overview["total"]
                wins = overview["wins"] or 0
                pnl = overview["total_pnl"] or 0.0
                print(f"  Total Trades:  {total}")
                print(f"  Win Rate:      {wins/total*100:.1f}%")
                print(f"  Total P&L:     ${pnl:.2f}")
                print(f"  Avg per trade: ${(pnl/total):.2f}")
            print()

            # Category breakdown
            cursor = await db.execute("""
                SELECT
                    strategy as category,
                    COUNT(*) as trades,
                    SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins,
                    SUM(pnl) as total_pnl
                FROM trade_logs
                GROUP BY strategy
                ORDER BY total_pnl DESC
            """)
            cats = await cursor.fetchall()

            if cats:
                print(f"  {'Category':<22} {'Trades':>7} {'WR':>6} {'P&L':>10}")
                print(f"  {'-'*22} {'-'*7} {'-'*6} {'-'*10}")
                for row in cats:
                    cat = row["category"] or "unknown"
                    t = row["trades"]
                    w = row["wins"] or 0
                    p = row["total_pnl"] or 0.0
                    wr = f"{w/t*100:.0f}%" if t > 0 else "n/a"
                    print(f"  {cat:<22} {t:>7} {wr:>6} ${p:>9.2f}")
                print()

            # Recent trades
            cursor = await db.execute(f"""
                SELECT market_id, side, entry_price, exit_price, quantity, pnl,
                       entry_timestamp, strategy
                FROM trade_logs
                ORDER BY entry_timestamp DESC
                LIMIT {limit}
            """)
            trades = await cursor.fetchall()

            if trades:
                print(f"  Recent {limit} trades:")
                print(f"  {'Market':<28} {'Side':>4} {'Entry':>6} {'Exit':>6} {'Qty':>4} {'P&L':>8} {'Category'}")
                print(f"  {'-'*28} {'-'*4} {'-'*6} {'-'*6} {'-'*4} {'-'*8} {'-'*12}")
                for t in trades:
                    ts = (t["entry_timestamp"] or "")[:10]
                    cat = t["strategy"] or ""
                    print(
                        f"  {t['market_id'][:28]:<28} {t['side']:>4} "
                        f"{t['entry_price']:>6.2f} {t['exit_price']:>6.2f} "
                        f"{t['quantity']:>4} ${t['pnl']:>7.2f}  {cat}"
                    )

            # Blocked trades summary
            if "blocked_trades" in tables:
                cursor2 = await db.execute("""
                    SELECT COUNT(*) FROM blocked_trades
                """)
                r2 = await cursor2.fetchone()
                if r2 and r2[0]:
                    print(f"\n  ⛔ {r2[0]} trades blocked by portfolio enforcer")

            print("=" * 70)

    try:
        asyncio.run(_history())
    except Exception as exc:
        print(f"Error fetching history: {exc}")
        sys.exit(1)


def open_positions_from_v2(rows: list[dict]) -> list[tuple[str, float]]:
    """Return (ticker, signed_position) for every non-zero Kalshi position row.

    v2 rows carry a signed string ``position_fp`` ("-40.00" = 40 NO, + = YES).
    Legacy rows carry a numeric ``position``. Zero rows are dropped. A row with no
    ticker or no usable count raises: it may be a position, so it can't count as flat.
    """
    positions = []
    for row in rows:
        ticker = row.get("ticker")
        raw = row.get("position_fp", row.get("position"))
        if not ticker or raw is None:
            raise ValueError(f"no ticker or no count: {row!r}")
        signed = float(raw)
        if not math.isfinite(signed):
            raise ValueError(f"count isn't finite: {row!r}")
        if abs(signed) > 0:
            positions.append((ticker, signed))
    return positions


def _best_bid_cents(book_resp: dict, side: str) -> int | None:
    """Best bid on ``side`` in whole cents, or None when the book shows no bid.

    v2 replies carry ``orderbook_fp`` with ``yes_dollars`` [["0.48", "100"]]. Old
    replies carry ``orderbook`` with ``yes`` [[48, 100]]. A sub-cent bid rounds down:
    a sell below the bid still crosses, a sell above it would rest. Raises on a price
    it can't read or can't send.
    """
    fp = book_resp.get("orderbook_fp")
    if isinstance(fp, dict) and fp.get(f"{side}_dollars"):
        cents = [math.floor(Decimal(str(level[0])) * 100) for level in fp[f"{side}_dollars"]]
    else:
        cents = [int(level[0]) for level in (book_resp.get("orderbook") or {}).get(side) or []]
    if not cents:
        return None
    best = max(cents)
    if not 1 <= best <= 99:
        raise ValueError(f"bid {best}¢ is outside 1-99¢")
    return best


def cmd_close_all(args: argparse.Namespace) -> None:
    """Place sell orders to close every open position on Kalshi.

    Use this AFTER stopping the bot (Ctrl-C). It queries Kalshi directly
    rather than the local DB, so it works even if local state is stale.
    Each position gets a limit sell at the current best bid for its side
    — marketable, but no guaranteed fill if the book is thin.

    Exits 1 on unreadable inventory, rejected orders or unconfirmed IOC fills.
    An accepted resting order does not prove the account is flat.
    """
    import uuid

    auto_yes = getattr(args, "yes", False)
    live_mode = getattr(args, "live", False)

    print("=" * 56)
    print("  CLOSE ALL POSITIONS")
    print("=" * 56)
    if not live_mode:
        print("  DRY RUN — no orders will be sent. Pass --live to actually sell.")
    print()
    print("  WARNING: this places sell orders at the current best bid.")
    print("  You may realize a loss on positions trading below entry.")
    print("  Includes manual positions and other bots. Check ownership before using this.")
    print("  Stop the bot first (Ctrl-C) before running this command.")
    print()

    if live_mode and not auto_yes:
        confirm = input("  Type 'CLOSE ALL' to proceed: ").strip()
        if confirm != "CLOSE ALL":
            print("  Aborted.")
            return

    async def _close() -> int:
        """Returns how many positions it could not sell or could not read."""
        from kalshi_toolbox.clients.kalshi_client import KalshiClient
        from kalshi_toolbox.jobs.execute import _order_outcome, _sellable_contracts
        from kalshi_toolbox.utils.account_pages import clean_response, fetch_all_pages, iter_account_pages
        from kalshi_toolbox.utils.order_receipts import check_resting_page, exit_acknowledgment
        client = KalshiClient()
        rows: list = []

        async def resting_page(**kw) -> dict:
            return check_resting_page(await client.get_orders(**kw))

        async def positions_page(**kw) -> dict:
            # A null list can't be told from a bad reply: never report "no positions" on one.
            resp = await client.get_positions(**kw)
            if not isinstance(resp, dict) or not isinstance(resp.get("market_positions"), list):
                raise RuntimeError("positions reply has no market_positions list")
            return resp

        try:
            placed = 0
            failed = 0
            market_positions = []
            try:
                async for batch in iter_account_pages(positions_page, "market_positions"):
                    rows.extend(batch)
            except Exception as exc:
                if not rows:
                    raise
                # Each sell is capped by a fresh read of that ticker, so a stop can
                # still sell what it did read. What it didn't read counts as failed.
                print(f"  ❌ more positions may exist, not read — {exc}")
                failed += 1
            for row in rows:
                try:
                    if not clean_response(row):
                        raise ValueError("invalid position response")
                    market_positions.extend(open_positions_from_v2([row]))
                except (AttributeError, TypeError, ValueError) as exc:
                    print(f"  ❌ unreadable position row — {exc}")
                    failed += 1

            if not market_positions and not failed:
                print("  No open positions on Kalshi.")
                return 0

            print(f"  Found {len(market_positions)} open position(s).")
            print()

            # One sell per ticker, even if a repeated page listed it twice.
            for ticker, contracts in dict(market_positions).items():   # signed: + YES, - NO
                side = "yes" if contracts > 0 else "no"
                quantity = round(abs(contracts), 2)    # v2 counts are 2-dp decimals; never truncate
                if quantity <= 0:
                    print(f"  ⚠️  {ticker}: position {contracts} rounds to 0 contracts — skipping")
                    failed += 1
                    continue

                # Net resting orders against the holding, as `close` does, so a
                # second run can't sell past the position and open the other side.
                try:
                    sellable = await _sellable_contracts(client, ticker, side)
                except Exception as exc:
                    print(f"  ❌ {ticker}: resting-orders check failed — {exc}")
                    failed += 1
                    continue
                if sellable is None:
                    print(f"  ❌ {ticker}: can't read what's held or resting — sent nothing")
                    failed += 1
                    continue
                quantity = min(quantity, math.floor(sellable * 100 + 1e-9) / 100)
                if quantity <= 0:
                    print(f"  ⚠️  {ticker}: resting orders cover the holding, so it stays open "
                          "until they fill. Cancel them on Kalshi to sell at the bid.")
                    failed += 1
                    continue

                try:
                    book_resp = await client.get_orderbook(ticker, depth=1)
                    best_bid_cents = _best_bid_cents(book_resp, side)
                    if best_bid_cents is None:
                        print(f"  ⚠️  {ticker}: no {side.upper()} bids in book — skipping")
                        failed += 1
                        continue
                except Exception as exc:
                    print(f"  ❌ {ticker}: orderbook fetch failed — {exc}")
                    failed += 1
                    continue

                if not live_mode:
                    print(
                        f"  [DRY] would sell {quantity} {side.upper()} of {ticker} "
                        f"at {best_bid_cents}¢ (~${best_bid_cents * quantity / 100:.2f})"
                    )
                    placed += 1
                    continue

                order_params = {
                    "ticker": ticker,
                    "client_order_id": str(uuid.uuid4()),
                    "side": side,
                    "action": "sell",
                    "count": quantity,
                    "type_": "limit",
                }
                if side == "yes":
                    order_params["yes_price"] = best_bid_cents
                else:
                    order_params["no_price"] = best_bid_cents

                try:
                    resp = await client.place_order(**order_params)
                except Exception:
                    print(f"  ❌ {ticker}: sell unconfirmed. Check order status before retrying.")
                    failed += 1
                    continue
                try:
                    label = exit_acknowledgment(resp, order_params)
                except ValueError as exc:
                    print(f"  ❌ {ticker}: {exc}. Reconcile fills before retrying.")
                    failed += 1
                    continue
                print(f"  ✅ {ticker}: {label} for {quantity} {side.upper()} @ {best_bid_cents}¢")
                placed += 1

            print()
            # A resting order on the held side can fill after the sell and rebuild the
            # position. close-all cancels nothing, so it only names them.
            sides = {t: "yes" if c > 0 else "no" for t, c in market_positions}
            try:
                resting = await fetch_all_pages(resting_page, "orders", status="resting")
                on_held = [o for o in resting if isinstance(o, dict) and o.get("ticker") in sides]
                add_back = sorted({o["ticker"] for o in on_held
                                   if _order_outcome(o) == sides[o["ticker"]]})
                unread = sorted({o["ticker"] for o in on_held if _order_outcome(o) is None})
                if add_back:
                    print(f"  ⚠️  Resting orders can add back to: {', '.join(add_back)}. "
                          "close-all doesn't cancel them. Cancel them on Kalshi.")
                if unread:
                    print(f"  ❌ Resting orders it can't read on: {', '.join(unread)}.")
                    failed += 1
            except Exception:
                # An unverified stop isn't a verified one: this exits 1 too.
                print("  ❌ Couldn't check for resting orders. Review outstanding exposure.")
                failed += 1

            print(f"  {'Placed' if live_mode else 'Would place'}: {placed} | Failed: {failed}")
            print()
            print("  Sell orders are limit-priced — they may rest unfilled if the book")
            print("  moves. Check Kalshi or `python cli.py status` after a minute.")
            if failed:
                print(f"  ❌ {failed} failure(s): a position may still be open. See the lines above.")
            return failed
        finally:
            await client.close()

    try:
        failed = asyncio.run(_close())
    except Exception as exc:
        print(f"  Error: {exc}")
        sys.exit(1)
    if failed:
        sys.exit(1)


def cmd_setup(args: argparse.Namespace) -> None:
    """Put the Kalshi key pair in place and check that it works."""
    from kalshi_toolbox.setup_wizard import cmd_setup as _cmd_setup

    _cmd_setup(args)


def cmd_health(args: argparse.Namespace) -> None:
    """Run health checks on configuration, API, and database."""

    checks_passed = 0
    checks_failed = 0

    def ok(label: str, detail: str = "") -> None:
        nonlocal checks_passed
        checks_passed += 1
        suffix = f" -- {detail}" if detail else ""
        print(f"  [PASS] {label}{suffix}")

    def fail(label: str, detail: str = "") -> None:
        nonlocal checks_failed
        checks_failed += 1
        suffix = f" -- {detail}" if detail else ""
        print(f"  [FAIL] {label}{suffix}")

    print("=" * 56)
    print("  HEALTH CHECK")
    print("=" * 56)
    print()

    # 1. .env file
    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        ok(".env file exists")
    else:
        fail(".env file missing", "run `kalshi-bot setup`")

    # 2. Required environment variables
    from dotenv import load_dotenv
    load_dotenv()

    for var, placeholder in (
        ("KALSHI_API_KEY", "your_kalshi_api_key_here"),
        ("OPENROUTER_API_KEY", "your_openrouter_api_key_here"),
    ):
        val = os.getenv(var, "")
        if val and val not in ("", placeholder):
            ok(f"{var} is set")
        elif var == "OPENROUTER_API_KEY":
            # Optional: a bot with no LLM strategy never reads it, so it is not a failure.
            print(f"  [ -- ] {var} is not set -- only the LLM strategy and `verify` need it")
        else:
            fail(f"{var} is missing or placeholder", "run `kalshi-bot setup`")

    # 3. Kalshi API connection
    async def _check_api() -> None:
        from kalshi_toolbox.clients.kalshi_client import KalshiClient
        client = KalshiClient()
        try:
            balance_resp = await client.get_balance()
            balance_usd = balance_resp.get("balance", 0) / 100.0
            ok("Kalshi API connection", f"balance=${balance_usd:,.2f}")
        except Exception as exc:
            msg = str(exc)
            fail("Kalshi API connection", msg)
            if "401" in msg or "authentication" in msg.lower():
                print(
                    "         A 401 from Kalshi almost always means one of:\n"
                    "           - KALSHI_API_KEY in .env doesn't match the API key ID on Kalshi\n"
                    "           - The private key file (default: kalshi_private_key.pem) is the\n"
                    "             wrong key for that API key, or its path is wrong\n"
                    "           - The API key was created on the Kalshi demo env but you're\n"
                    "             pointing at production (or vice versa)\n"
                    "         Re-download the key pair from Kalshi and verify both KALSHI_API_KEY\n"
                    "         and KALSHI_PRIVATE_KEY_PATH (if set) point to the matching pair."
                )
        finally:
            await client.close()

    try:
        asyncio.run(_check_api())
    except Exception as exc:
        fail("Kalshi API connection", str(exc))

    # 4. Database
    try:
        import aiosqlite

        async def _check_db() -> None:
            from kalshi_toolbox.utils.database import DatabaseManager
            db_manager = DatabaseManager()
            await db_manager.initialize()
            ok("Database initialization", str(db_manager.db_path))

        asyncio.run(_check_db())
    except Exception as exc:
        fail("Database initialization", str(exc))

    # 5. Python version
    if sys.version_info >= (3, 12):
        ok("Python version", f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
    else:
        fail("Python version", f"requires >=3.12, found {sys.version}")

    # Summary
    print()
    total = checks_passed + checks_failed
    print(f"  {checks_passed}/{total} checks passed")
    if checks_failed:
        print(f"  {checks_failed} issue(s) need attention")
    else:
        print("  All systems operational.")
    print("=" * 56)

    if checks_failed:
        sys.exit(1)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def _order_number(text: str) -> float:
    """Keep the supplied decimal value across the CLI's float conversion."""
    try:
        number = float(text)
        if math.isfinite(number) and Decimal(str(number)) == Decimal(text):
            return number
    except (ValueError, InvalidOperation, OverflowError):
        pass
    raise argparse.ArgumentTypeError("Use a finite decimal without rounding.")


def _order_limit(text: str) -> float:
    price = _order_number(text)
    if not 0 < price < 1 or round(price, 2) != price:
        raise argparse.ArgumentTypeError("Use a whole-cent price from 0.01 through 0.99.")
    return price


def _order_minutes(text: str) -> int:
    minutes = int(text)
    if minutes < 1:
        raise argparse.ArgumentTypeError("Order expiry must be at least one minute.")
    return minutes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kalshi-bot",
        description="Kalshi toolbox -- account, risk, order and measurement tools for Kalshi prediction markets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  python cli.py run                      Start the AI directional example strategy (default, paper)\n"
            "  python cli.py run --live               Same, with real capital\n"
            "  python cli.py run --safe-compounder    Safe Compounder: conservative, math-only\n"
            "  python cli.py run --safe-compounder --live  Safe Compounder live\n"
            "  python cli.py scores                   Show category scores\n"
            "  python cli.py history                  Show trade history + category breakdown\n"
            "  python cli.py status                   Check portfolio balance and positions\n"
            "  python cli.py health                   Verify all connections and config\n"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- run ---
    p_run = subparsers.add_parser(
        "run",
        allow_abbrev=False,
        help="Start the trading bot (lower-risk settings by default)",
        description=(
            "Launch one of the example trading strategies. Default is the AI "
            "directional strategy: a single LLM call per market via OpenRouter "
            "(fallback chain on error), with a 3% position cap, a 15% drawdown "
            "halt and quarter-Kelly sizing. Use --safe-compounder for the "
            "conservative math-only NO-side strategy. Both are starting "
            "points — fork them, tune them, replace them."
        ),
    )
    live_group = p_run.add_mutually_exclusive_group()
    live_group.add_argument(
        "--live",
        action="store_true",
        help="Enable live trading with real capital (default: paper trading)",
    )
    live_group.add_argument(
        "--paper",
        action="store_true",
        help="Run in paper-trading mode (no real orders)",
    )
    strategy_group = p_run.add_mutually_exclusive_group()
    strategy_group.add_argument(
        "--disciplined",
        action="store_true",
        default=True,
        help="Lower-risk settings: 3%% max position, 15%% max drawdown, quarter-Kelly (DEFAULT)",
    )
    strategy_group.add_argument(
        "--safe-compounder",
        action="store_true",
        dest="safe_compounder",
        help="Safe Compounder: NO-side only, edge-based, near-certain outcomes",
    )
    p_run.add_argument(
        "--loop",
        action="store_true",
        help="Re-run the strategy continuously (only honored by --safe-compounder today)",
    )
    p_run.add_argument(
        "--interval",
        type=int,
        default=300,
        help="Seconds between cycles when --loop is set (default: 300)",
    )
    p_run.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Set logging verbosity (default: INFO)",
    )
    p_run.set_defaults(func=cmd_run)

    # --- daily ---
    p_daily = subparsers.add_parser(
        "daily",
        allow_abbrev=False,
        help="Bounded once-through daily run (governor + governed trade + snapshot)",
        description=(
            "Run a single governed trading cycle and exit — the right shape for a "
            "cron/launchd schedule. The risk governor (daily-loss + drawdown kill "
            "switch) runs first; new buys are skipped if halted. Defaults to dry-run; "
            "pass --live to place real orders."
        ),
    )
    dgrp = p_daily.add_mutually_exclusive_group()
    dgrp.add_argument("--live", action="store_true",
                      help="Place real orders (default: dry-run)")
    dgrp.add_argument("--paper", action="store_true",
                      help="Dry-run (no real orders)")
    p_daily.add_argument("--log-level", type=str, default="INFO",
                         choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                         help="Logging verbosity (default: INFO)")
    p_daily.set_defaults(func=cmd_daily)

    # --- brief (agent situational awareness) ---
    p_brief = subparsers.add_parser(
        "brief",
        help="Structured situational awareness: governor, equity, positions, resting orders (JSON)",
        description="One-shot agent snapshot for /loop ticks. Read-only.",
    )
    p_brief.set_defaults(func=cmd_brief)

    # --- trade (agent's guarded order tool) ---
    p_trade = subparsers.add_parser(
        "trade",
        allow_abbrev=False,
        help="Place ONE guarded, journaled order (the agent's hands). Dry by default.",
        description=(
            "Place a single order through the full guard stack (risk governor, "
            "price sanity, position+cash caps) and journal the prediction "
            "(est-prob, edge, rationale) for calibration. Defaults to a dry-run "
            "preview; pass --live to actually place."
        ),
    )
    p_trade.add_argument("--ticker", required=True, help="Market ticker")
    p_trade.add_argument("--side", required=True, choices=["yes", "no"])
    p_trade.add_argument("--count", type=int, required=True, help="Intended contracts (auto-capped)")
    p_trade.add_argument("--price", type=_order_limit, default=None,
                         help="Limit price in dollars for the chosen side; default = current ask")
    p_trade.add_argument("--type", dest="type", default="limit", choices=["limit", "market"])
    p_trade.add_argument("--est-prob", dest="est_prob", type=_order_number, default=None,
                         help="Your estimated probability the bought side wins (drives edge + calibration)")
    p_trade.add_argument("--rationale", default="", help="Why you're making this trade (journaled)")
    p_trade.add_argument("--category", default="", help="Market category (journaled)")
    p_trade.add_argument("--method", help="Research method recorded locally for policy checks")
    p_trade.add_argument("--require-flat", action="store_true",
                         help="Refuse an existing position or resting order on this ticker")
    p_trade.add_argument("--min-net-edge-cents", type=int,
                         help="Require this margin after estimated fees, with --est-prob")
    p_trade.add_argument("--expires-min", type=_order_minutes, default=None,
                         help="Expire a resting limit after this many minutes")
    p_trade.add_argument("--max-pct", dest="max_pct", type=_order_number, default=0.10,
                         help="Max fraction of equity per position (default 0.10)")
    p_trade.add_argument("--override-policy", dest="override_policy", action="store_true",
                         help="Override an Edge Policy BLOCK or an unreadable policy file (recorded on the order). The gate "
                              "reflects your settled record — override only with a stronger reason.")
    p_trade.add_argument("--live", action="store_true",
                         help="Actually place the order (default: dry-run preview)")
    p_trade.set_defaults(func=cmd_trade)

    # --- close (agent's guarded sell/exit tool) ---
    p_close = subparsers.add_parser(
        "close",
        allow_abbrev=False,
        help="Close (sell) ONE position with a marketable limit. Dry by default.",
        description=(
            "Sell the side actually held for a ticker (capped to held count) at "
            "the current bid, and journal it. Allowed even when the governor is "
            "halted (selling reduces risk). Defaults to dry-run; pass --live."
        ),
    )
    p_close.add_argument("--ticker", required=True, help="Market ticker to close")
    p_close.add_argument("--count", type=int, default=None,
                         help="Contracts to sell (default: all held)")
    p_close.add_argument("--price", type=_order_limit, default=None,
                         help="Limit sell price in dollars (default: current bid)")
    p_close.add_argument("--rationale", default="", help="Why you're closing (journaled)")
    p_close.add_argument("--live", action="store_true",
                         help="Actually place the sell (default: dry-run preview)")
    p_close.set_defaults(func=cmd_close)

    # --- settle (record realized outcomes, measure edge) ---
    p_settle = subparsers.add_parser(
        "settle",
        help="Record settled outcomes and report realized edge (win-rate, P&L)",
        description=(
            "Pull Kalshi's authoritative settlement records for positions held, "
            "append new ones to the local settlements log, and summarize realized "
            "win-rate and P&L by side. This is the learning-loop measurement."
        ),
    )
    p_settle.set_defaults(func=cmd_settle)

    # --- learnings (reconcile outcomes -> calibration/edge -> candidate learnings) ---
    p_learn = subparsers.add_parser(
        "learnings",
        help="Reconcile settled outcomes into the journal and surface candidate learnings",
        description=(
            "The integrated LEARN step. Pull live settlements, join them back into "
            "the decision journal (filling each trade's outcome), print the "
            "calibration table and per-category/side realized edge, run the "
            "deterministic flag-rules over those tables, and append any genuinely "
            "new candidate learnings to learnings.jsonl. Defaults to writing back "
            "reconciled outcomes + new learnings; pass --dry for a read-only "
            "preview. Pass --json for machine output."
        ),
    )
    p_learn.add_argument("--dry", action="store_true",
                         help="Read-only: do not write reconciled outcomes or new learnings")
    p_learn.add_argument("--json", action="store_true",
                         help="Emit machine-readable JSON instead of the human tables")
    p_learn.set_defaults(func=cmd_learnings)

    # --- fills ---
    p_fills = subparsers.add_parser(
        "fills",
        help="Void journal records whose orders never filled (keeps calibration honest)",
        description=(
            "Reconcile the decision journal against the account's actual fills. "
            "A record is written at order placement, but a resting maker order "
            "can be cancelled unfilled (or partially filled) later — leaving a "
            "phantom prediction that would poison calibration and the Edge "
            "Policy when the market settles. This voids zero-fill records and "
            "shrinks partial fills to the executed count. Pass --dry for a "
            "read-only preview."
        ),
    )
    p_fills.add_argument("--dry", action="store_true",
                         help="Read-only: report what would change without writing the journal")
    p_fills.set_defaults(func=cmd_fills)

    # --- edge (prove edge vs. the sharp book — the headline metric) ---
    p_edge = subparsers.add_parser(
        "edge",
        help="Prove (or disprove) edge against the sharp Kalshi book (Brier/log-loss, edge-vs-book, forward-only)",
        description=(
            "The edge-measurement harness — the repo's headline feature. Pull "
            "live settlements, reconcile them into the decision journal IN "
            "MEMORY (this command writes nothing), then score the settled "
            "trades: Brier and log-loss calibration, realized edge-vs-book "
            "attribution (did my fills beat the price the book charged?), the "
            "calibration curve, and an out-of-sample (forward-only) honesty "
            "split. Prints an honest, gated verdict that refuses to claim edge "
            "on thin (n<10) or non-forward data. Read-only. Pass --json for "
            "machine output."
        ),
    )
    p_edge.add_argument("--json", action="store_true",
                        help="Emit machine-readable JSON instead of the human table")
    p_edge.set_defaults(func=cmd_edge)

    # --- report ---
    p_report = subparsers.add_parser(
        "report",
        help="Render a private report in the active runtime directory. Offline-capable.",
        description=(
            "Render one markdown report about your own account from what the "
            "loop already persists: the settlements corpus, the decision "
            "journal, and the saved Edge Policy. The report stays on your "
            "machine. The live account snapshot is best-effort; without keys "
            "the report still renders and notes the snapshot's absence. Pass "
            "--stdout to print instead of writing report.md in the runtime directory."
        ),
    )
    p_report.add_argument("--stdout", action="store_true",
                          help="Print the markdown instead of writing report.md in the runtime directory")
    p_report.set_defaults(func=cmd_report)

    # --- policy ---
    p_demo = subparsers.add_parser(
        "demo",
        help="Run two bots on generated markets. Needs no keys and places no orders.",
        description=(
            "Replay a bot with an edge, then a reckless bot, through generated markets. "
            "Both go through the real risk governor and order guards. Nothing here is "
            "Kalshi data and nothing reaches your account."
        ),
    )
    p_demo.add_argument("--days", type=int, default=30, help="Simulated days (default 30)")
    p_demo.add_argument("--seed", type=int, default=6, help="Random seed (default 6)")
    p_demo.add_argument("--quiet", action="store_true", help="Print the two reports only")
    p_demo.set_defaults(func=cmd_demo)

    p_bt = subparsers.add_parser(
        "backtest",
        help="Test or compare Python strategies on fictional or recorded markets.",
        description=(
            "Replay decide(market) from a strategy file through the snapshots under "
            "data/corpus (capture them with `python -m kalshi_toolbox.data.corpus`). "
            "Orders pass the real risk governor and guards against a simulated exchange. "
            "Use --demo for generated data or --no-fetch for cached outcomes. Strategies "
            "execute as Python code with your local permissions. Only run code you trust."
        ),
    )
    p_bt.add_argument("--strategy", required=True, help="Python file with a decide(market) function")
    p_bt.add_argument("--compare", help="Second trusted strategy file on the same snapshots")
    p_bt.add_argument("--demo", action="store_true", help="Generate fictional markets and settlements offline")
    p_bt.add_argument("--seed", type=int, help="Fictional sample for --demo (default 6)")
    p_bt.add_argument("--corpus", default="data/corpus", help="Snapshot folder (default data/corpus)")
    p_bt.add_argument("--outcomes", default=None,
                      help="Outcome cache file (default <corpus>/outcomes.jsonl)")
    p_bt.add_argument("--start", default="", help="First day, YYYYMMDD")
    p_bt.add_argument("--end", default="", help="Last day, YYYYMMDD")
    p_bt.add_argument("--cash", type=float, default=1000.0, help="Starting cash (default 1000)")
    p_bt.add_argument("--count", type=int, default=10,
                      help="Contracts per order when decide() gives none (default 10)")
    p_bt.add_argument("--max-orders-per-day", dest="max_orders_per_day", type=int, default=20,
                      help="Most fills taken in one day (default 20)")
    p_bt.add_argument("--no-fetch", dest="no_fetch", action="store_true",
                      help="Do not ask Kalshi for settlement results; use the cache only")
    p_bt.add_argument("--json", action="store_true", help="Print the summary and trades as JSON")
    p_bt.set_defaults(func=cmd_backtest)

    p_policy = subparsers.add_parser(
        "policy",
        help="Show the data-driven Edge Policy your settled record earns (blocks/warnings/haircuts). Read-only.",
        description=(
            "Derive and display the Edge Policy your OWN settled record earns: "
            "which category/method groups to BLOCK (they lose money over n>=5 "
            "settled trades), which sides to warn on, and which est_prob bands to "
            "haircut (you're overconfident there). This is the pre-trade gate that "
            "closes the self-improvement loop — it never asserts a rule a thin "
            "(n<5) sample can't support. Reads local files; needs no keys. Pass "
            "--demo to run against the shipped fixture, --json for machine output."
        ),
    )
    p_policy.add_argument("--demo", action="store_true",
                          help="Compare three fictional decisions without account data or files")
    p_policy.add_argument("--json", action="store_true",
                          help="Emit machine-readable JSON instead of the human view")
    p_policy.set_defaults(func=cmd_policy)

    # --- improve ---
    p_improve = subparsers.add_parser(
        "improve",
        help="Run the self-improvement loop: settle → reconcile → re-derive the Edge Policy → persist the gate",
        description=(
            "The visible heartbeat of the learning system. Pull Kalshi's "
            "authoritative settlements, reconcile them into the decision journal, "
            "re-derive the Edge Policy from the whole settled record, diff it "
            "against the saved gate to show WHAT the newest settlements changed, "
            "then save the new policy as the active pre-trade gate. Default writes; "
            "pass --dry for a full read-only preview. Falls back to the local "
            "settlements log when the live pull is unavailable (no keys/offline)."
        ),
    )
    p_improve.add_argument("--dry", action="store_true",
                           help="Read-only preview — record nothing, write no journal or gate")
    p_improve.add_argument("--json", action="store_true",
                           help="Emit machine-readable JSON instead of the human view")
    p_improve.set_defaults(func=cmd_improve)

    # --- verify ---
    p_verify = subparsers.add_parser(
        "verify",
        help="Adversarial-verify a single ticker (research -> skeptic -> verdict). Never places orders or writes the journal; records AI spend in the local DB.",
        description=(
            "Run the research/adversarial-verify pipeline on one market: read the "
            "LIVE orderbook for the executable NO ask we'd fade, research the "
            "catalyst and true-YES, then a SKEPTIC tries to REFUTE the fade, and "
            "a deterministic gate recomputes the edge and rules BUY_NO / PASS "
            "(BUY_NO only when the fade survives AND clears every discipline rule). "
            "Never places orders or writes the journal; records AI spend in the local DB. Pass --json "
            "for machine output."
        ),
    )
    p_verify.add_argument("--ticker", required=True, help="Kalshi market ticker to verify")
    p_verify.add_argument("--json", action="store_true", help="Emit the verdict as JSON")
    p_verify.add_argument(
        "--research-file",
        help=(
            "Path to an operator research JSON ({\"research\": {...}, \"skeptic\": "
            "{...}} matching RESEARCH_SCHEMA / SKEPTIC_SCHEMA) produced out-of-band "
            "by a human or agent. Runs the gate with no LLM API key; the edge is "
            "still recomputed off the live book. Strictly validated — a half-"
            "filled file fails, it never silently passes."
        ),
    )
    p_verify.set_defaults(func=cmd_verify)

    # --- scores ---
    p_scores = subparsers.add_parser(
        "scores",
        help="Show current category scores",
        description="Display all trading category scores, win rates, ROI, and allocation limits.",
    )
    p_scores.set_defaults(func=cmd_scores)

    # --- history ---
    p_history = subparsers.add_parser(
        "history",
        help="Show trade history with category breakdown",
        description="Display closed trade history grouped by category, win rate, and P&L.",
    )
    p_history.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Number of recent trades to show (default: 50)",
    )
    p_history.set_defaults(func=cmd_history)

    # --- status ---
    p_status = subparsers.add_parser(
        "status",
        help="Show portfolio balance, positions, and P&L",
        description="Connect to the Kalshi API and display current account balance, open positions, and estimated portfolio value.",
    )
    p_status.set_defaults(func=cmd_status)

    # --- setup ---
    p_setup = subparsers.add_parser(
        "setup",
        help="Put your Kalshi keys in place and check that they work",
        description=(
            "Ask for the Key ID, find the private key file Kalshi downloaded, copy it next "
            "to the bot, write .env and make one read-only call to Kalshi. Places no orders."
        ),
    )
    p_setup.add_argument("--key-id", default=None, help="Kalshi Key ID (asked for when omitted)")
    p_setup.add_argument("--key-file", default=None, help="Path of the private key file (asked for when omitted)")
    p_setup.add_argument("--no-check", action="store_true", help="Skip the read-only call to Kalshi")
    p_setup.add_argument("--force", action="store_true", help="Replace keys that are already set up without asking")
    p_setup.set_defaults(func=cmd_setup)

    # --- health ---
    p_health = subparsers.add_parser(
        "health",
        help="Verify API connections, database, and configuration",
        description="Run a series of diagnostic checks: .env presence, API key configuration, Kalshi API connectivity, database initialization, and Python version.",
    )
    p_health.set_defaults(func=cmd_health)

    # --- close-all ---
    p_close = subparsers.add_parser(
        "close-all",
        allow_abbrev=False,
        help="Place limit sell orders to close every open position on Kalshi",
        description=(
            "Best-effort liquidation: query Kalshi for open positions and place "
            "a limit sell at the current best bid for each. Run this AFTER stopping "
            "the bot. Defaults to dry-run; pass --live to actually send orders."
        ),
    )
    p_close.add_argument(
        "--live",
        action="store_true",
        help="Actually place sell orders (default is a dry-run preview)",
    )
    p_close.add_argument(
        "--yes",
        action="store_true",
        help="Skip the interactive 'CLOSE ALL' confirmation (dangerous)",
    )
    p_close.set_defaults(func=cmd_close_all)

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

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
from decimal import Decimal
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
    print("   Use --safe-compounder for the NO-side rule example.")

    from kalshi_toolbox.bot import TradingBot
    from kalshi_toolbox.config import settings as cfg

    # The example may tighten local limits, never relax them. Restore process
    # settings even when initialization fails or a caller interrupts the loop.
    trading = cfg.settings.trading
    bounds = [
        (trading, "min_confidence_to_trade", 0.45, max, 1),
        (trading, "max_position_size_pct", 3.0, min, 100),
        (trading, "kelly_fraction", 0.25, min, 1),
        (cfg, "max_drawdown", 0.15, min, 1),
        (cfg, "max_sector_exposure", 0.30, min, 1),
    ]
    saved = [(trading, key, getattr(trading, key)) for key in ("live_trading_enabled", "paper_trading_mode")]
    try:
        for owner, field, bound, tighten, maximum in bounds:
            value = getattr(owner, field)
            if type(value) not in (int, float) or not 0 < value <= maximum:
                raise SystemExit(f"Check the configured {field} before starting the strategy.")
            saved.append((owner, field, value))
            setattr(owner, field, tighten(value, bound))
        bot = TradingBot(live_mode=live_mode)
        asyncio.run(bot.run())
    except KeyboardInterrupt:
        print("\nTrading bot stopped by user.")
    finally:
        for owner, field, value in saved:
            setattr(owner, field, value)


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
    print("   NO-side rule example. Outcomes are uncertain.")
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
                f"order_principal=${results.get('total_deployed', 0)/100:.2f} "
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


def cmd_quote(args: argparse.Namespace) -> None:
    """Show binary payoff and the price of risk without reading an account."""
    import json

    from kalshi_toolbox.utils.fees import review_quote

    try:
        result = review_quote(args.price_cents, args.contracts, args.extra_cents)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    if args.json:
        print(json.dumps(result))
        return
    print(f"{args.contracts:,} contracts at {args.price_cents}¢ · "
          f"estimated taker fee ${result['estimated_fee_cents'] / 100:,.2f}")
    for label, scenario in [("Base", result["base"]), (f"+{args.extra_cents}¢ each", result["stressed"])]:
        print(f"  {label:<12} break-even {scenario['break_even_pct']:6.2f}%   "
              f"win ${scenario['win_pnl_cents'] / 100:+,.2f}   "
              f"loss ${scenario['loss_pnl_cents'] / 100:+,.2f}")
    print("Illustration only. One fill held to a binary payout. Check actual fees and depth.")


def cmd_tour(args: argparse.Namespace) -> None:
    """Export three offline exercises with built-in fictional inputs."""
    from kalshi_toolbox.tour import write_tour

    try:
        write_tour(args.html)
    except (ValueError, ArithmeticError, OSError, RuntimeError):
        raise SystemExit(
            "Cannot export the HTML tour. Check the installation and use a new .html file."
        ) from None
    default = "data/reports/tour.html"
    where = default if args.html == default else "your chosen HTML file"
    print(f"Open {where} in a browser for three fictional exercises. Works offline.")


def cmd_depth(args: argparse.Namespace) -> None:
    """Simulate a limited buy against one local book, including partial fills."""
    from kalshi_toolbox.depth_review import run

    run(args)


def cmd_equity(args: argparse.Namespace) -> None:
    """Check offline cash and performance arithmetic. Keep private inputs quiet."""
    import json
    from kalshi_toolbox.agent.equity import DEMO, ReviewError, review_csv, review_file

    if args.html is not None:
        if (not args.demo_ledger or args.month is not None or args.previous_file is not None
                or args.local_totals or args.json):
            raise SystemExit("Use equity --demo-ledger --html alone to export the fictional lesson.")
        from kalshi_toolbox.agent.activity_page import render_replay
        from kalshi_toolbox.utils.local_html import write_local_html

        try:
            write_local_html(args.html, render_replay())
        except (ValueError, OSError, RuntimeError):
            raise SystemExit(
                "Cannot export the HTML lesson. Check the installation and use a new .html file."
            ) from None
        default = "data/reports/account-replay.html"
        print("Open the fictional account replay in " + (
            default if args.html == default else "your chosen HTML file."
        ))
        return

    ledger = args.ledger is not None or args.demo_ledger or args.example_ledger
    fictional = args.demo or args.demo_ledger or args.example_csv or args.example_ledger
    source = "fictional" if fictional else "local"
    try:
        if source == "fictional" and (args.month is not None or args.previous_file is not None):
            raise ReviewError("month_options")
        if args.example_csv:
            print(DEMO, end="")
            return
        if ledger:
            from kalshi_toolbox.agent import activity, activity_example

            if args.example_ledger:
                print(activity_example.DEMO, end="")
                return
            if args.demo_ledger:
                metrics = activity.review_jsonl(activity_example.DEMO)
            else:
                metrics = activity.review_file(
                    args.ledger, month=args.month, previous=args.previous_file
                )
        else:
            metrics = review_csv(DEMO) if args.demo else review_file(
                args.file, month=args.month, previous=args.previous_file
            )
    except ReviewError as exc:
        if args.json:
            print(json.dumps({"source": source, "status": "review", "issue": exc.code, "row": exc.row}))
        else:
            location = f" at row {exc.row}" if exc.row else ""
            print(f"Review required{location} · {exc}")
        raise SystemExit(1) from None

    show = source == "fictional" or args.local_totals
    if args.json:
        result: dict = {"source": source, "status": "arithmetic_checked"}
        if ledger:
            result.update(status="activity_checked", coverage_verified=False)
        if args.month:
            result.update(scope="utc_month", previous_link_checked=args.previous_file is not None)
        if show:
            result["metrics"] = metrics
        print(json.dumps(result))
        return
    print("Fictional example" if source == "fictional" else "Private file")
    if ledger:
        if args.demo_ledger:
            print("Cash rose from $20 to $24.915. Net deposits were $5. The account lost 8.5 cents.")
        if show:
            print(f"{metrics['fills']} fills · {metrics['settlements']} settlements · "
                  f"{metrics['checkpoints']} checkpoints")
        print("Cash and signed holdings agree. Verify source coverage and marks independently.")
        print("This account check cannot establish ownership or strategy returns.")
    else:
        print("Cash arithmetic checks out. Verify marks, flows and coverage against independent records.")
    if args.month:
        link = "Prior ledger boundary agrees." if ledger else "Prior cash and marks agree."
        print("Full UTC month. " + (link if args.previous_file else "Prior month continuity unchecked."))
    if show:
        amounts = [
            ("Gross contract P&L", "gross_contract_pnl_usd"), ("Fees", "fees_usd"),
            ("Rebates", "rebates_usd"), ("Other activity", "other_net_usd"),
            ("Net account P&L", "net_pnl_usd"),
        ]
        if args.month:
            amounts = [
                ("Opening equity", "opening_equity_usd"), ("Deposits", "deposits_usd"),
                ("Withdrawals", "withdrawals_usd"), ("Contract cash", "contract_cash_usd"),
                ("Change in marks", "change_in_marks_usd"),
                *amounts, ("Closing equity", "closing_equity_usd"),
            ]
        for label, field in amounts:
            value = Decimal(metrics[field])
            amount = format(value.copy_abs(), ",.6f")
            while amount.endswith("0") and len(amount.split(".")[1]) > 2:
                amount = amount[:-1]
            print(f"  {label:<24} {'-' if value < 0 else ''}${amount}")
        for label, field in (("Time-weighted return", "time_weighted_return_pct"),
                             ("Max observed drawdown", "max_observed_drawdown_pct")):
            print(f"  {label:<24} {metrics[field]}%")
    else:
        print("Totals are hidden. Use --local-totals in a private terminal to display them.")


def cmd_attribution(args: argparse.Namespace) -> None:
    """Check order evidence privately. The demo deliberately contains coverage gaps."""
    import json
    from contextlib import redirect_stderr, redirect_stdout

    from kalshi_toolbox.agent.attribution import (
        MESSAGES, account_fills, example, load_rows, review_sources,
    )

    source = "fictional" if args.demo else "primary" if args.account_since is not None else "local"
    error = "input"
    destination = getattr(args, "html", None)
    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        try:
            if destination is not None and (
                not args.demo or args.journal is not None or args.manual_ids is not None
            ):
                error = "demo_only"
                raise ValueError
            if args.demo:
                if args.journal is not None or args.manual_ids is not None:
                    raise ValueError
                if destination is None:
                    report = example()
                else:
                    from kalshi_toolbox.agent.investigation import write_investigation

                    error = "html"
                    report = write_investigation(destination)
            else:
                if not args.journal:
                    error = "journal_required"
                    raise ValueError
                journal = load_rows(args.journal)
                manual = load_rows(args.manual_ids) if args.manual_ids is not None else []
                if args.account_since is not None:
                    error = "account_read"
                    fills = asyncio.run(account_fills(args.account_since))
                else:
                    fills = load_rows(args.fills)
                error = "input"
                report = review_sources(fills, journal, manual, totals=args.local_totals)
        except Exception:
            report = {"observed": [], "issues": [error], "review_required": True}

    if args.json:
        print(json.dumps({"source": source, **report}))
    else:
        print({"fictional": "Fictional example", "primary": "Primary account · read only",
               "local": "Private files"}[source])
        for code in dict.fromkeys(report["observed"] + report["issues"]):
            count = report.get("orders", {}).get(code)
            label = code if count is None else f"{code} · {count}"
            print(f"  [{label}] {MESSAGES[code]}")
        for route, number in report.get("journal_routes", {}).items():
            print(f"  Journal route · {route} · {number}")
        print("Order evidence only. Verify window coverage and ownership before using any P&L.")
        if report.get("investigation_written"):
            print(f"Open the fictional investigation offline in a browser at {destination}")
    if report["review_required"] and (not args.demo or not report["observed"]):
        raise SystemExit(1)


def cmd_checkup(args: argparse.Namespace) -> None:
    """Print only fixed diagnostics, even on a client or configuration failure."""
    import json
    from contextlib import redirect_stderr, redirect_stdout

    explain = getattr(args, "explain", False)
    if explain and getattr(args, "database", None) is None:
        print("--explain requires --database COPY. No account was read.", file=sys.stderr)
        raise SystemExit(2)
    if getattr(args, "database", None) is not None:
        from kalshi_toolbox.agent.receipt_check import REASONS, REVIEW as receipt_review, receipt_findings

        findings = receipt_findings(Path(args.database))
        issues = list(findings)
        if args.json:
            report = {"scope": "local_receipts", "coverage_verified": False,
                      "review_required": bool(issues), "issues": issues}
            if explain:
                report["reasons"] = findings
            print(json.dumps(report))
        else:
            print("Local receipts only · no account access")
            if explain and issues:
                print("First failed check per section. Never resend an uncertain order.")
            for issue, reason in findings.items():
                if explain:
                    print(f"  [{issue} / {reason}] {REASONS[reason]}")
                else:
                    print(f"  [{issue}] {receipt_review[issue]}")
            if not issues:
                print("  No receipt issues found. Ownership and account coverage remain unverified.")
        if issues:
            raise SystemExit(1)
        return

    from kalshi_toolbox.agent.checkup import REVIEW, run_checkup

    # The general client logs request errors, which may include account details.
    # This dedicated CLI runs alone and never sets up file logging.
    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        try:
            issues = asyncio.run(run_checkup())
        except Exception:
            issues = ["account_read"]
    if args.json:
        print(json.dumps({"review_required": bool(issues), "issues": issues}))
    else:
        print("Account check · read only")
        for issue in issues:
            print(f"  [{issue}] {REVIEW[issue]}")
        if not issues:
            print("  No issues detected in the checks performed. Manual review still applies.")
    if issues:
        sys.exit(1)


def cmd_brief(args: argparse.Namespace) -> None:
    """Print a structured situational-awareness snapshot for the agent (JSON)."""
    import json
    from kalshi_toolbox.utils.logging_setup import setup_logging

    setup_logging(log_level="WARNING", write_files=False)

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

    setup_logging(log_level="WARNING", write_files=False)

    async def _t() -> None:
        from kalshi_toolbox.clients.kalshi_client import KalshiClient
        from kalshi_toolbox.agent.toolbelt import place_guarded_order

        client = KalshiClient()
        try:
            res = await place_guarded_order(
                client, ticker=args.ticker, side=args.side, count=args.count,
                price=args.price, type_=args.type, rationale=args.rationale or "",
                est_prob=args.est_prob, category=args.category or "", method=getattr(args, "method", None),
                max_position_pct=args.max_pct, dry=not args.live, submission_route="cli",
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

    setup_logging(log_level="WARNING", write_files=False)

    async def _c() -> None:
        from kalshi_toolbox.clients.kalshi_client import KalshiClient
        from kalshi_toolbox.agent.toolbelt import close_position

        client = KalshiClient()
        try:
            res = await close_position(
                client, ticker=args.ticker, count=args.count, price=args.price,
                rationale=args.rationale or "close position", dry=not args.live, submission_route="cli",
            )
            print(json.dumps(res, indent=2))
        finally:
            await client.close()

    asyncio.run(_c())


def cmd_settle(args: argparse.Namespace) -> None:
    """Review a local copy offline, or fetch recent account settlements."""
    if getattr(args, "demo", False) or getattr(args, "check_file", None) is not None:
        from kalshi_toolbox.agent.settlement_check import run

        run(args)
        return
    if getattr(args, "json", False):
        raise SystemExit("Use --json with --check-file or --demo for an offline check.")
    import json
    from kalshi_toolbox.utils.logging_setup import setup_logging

    setup_logging(log_level="WARNING", write_files=False)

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
            summary = summarize_settlements(load_settlements(strict=True))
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

    setup_logging(log_level="WARNING", write_files=False)
    dry = getattr(args, "dry", False)

    async def _f() -> None:
        from kalshi_toolbox.clients.kalshi_client import KalshiClient
        from kalshi_toolbox.agent.fill_review import eligible_orders, review_orders
        from kalshi_toolbox.agent.journal import is_pending, load_journal, write_journal
        from kalshi_toolbox.agent.pending import check_resting_claims, resolve_pending
        from kalshi_toolbox.utils.pagination import fetch_all_pages

        original = load_journal(strict=True)
        client = KalshiClient()
        orders = []
        try:
            # A newly resolved request already has a terminal order receipt.
            # Preserve it rather than querying twice across different snapshots.
            journal, pending_changes = await resolve_pending(original, client)
            # A receipt cannot override a later resting order with the same
            # exchange OR request ID, even if the proposed resolution is a void.
            resting = await fetch_all_pages(client.get_orders, "orders", status="resting", allow_null=True)
            journal, pending_changes, resting_ids, skipped = check_resting_claims(
                original, journal, pending_changes, resting
            )
            # A request just recovered from a unique current/archive lookup
            # already has a terminal snapshot. Do not read it a second time.
            resting_ids.update(
                row["order_id"] for old, row in zip(original, journal, strict=True)
                if is_pending(old) and isinstance(row.get("order_id"), str)
            )
            candidates = eligible_orders(journal, resting_ids)
            for rec in candidates:
                oid = rec["order_id"]
                try:
                    order = (await client.get_order(oid))["order"]
                    if isinstance(order, dict) and order.get("order_id") == oid:
                        orders.append(order)
                except Exception:
                    # Missing evidence is reported by review_orders. Never
                    # synthesize an empty fill or expose response text.
                    continue
        finally:
            await client.close()

        updated, changes, missing = review_orders(journal, None, resting_ids, orders)
        skipped.extend(missing)
        changes = pending_changes + changes
        if changes and not dry:
            write_journal(updated, expected=original)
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

    setup_logging(log_level="WARNING", write_files=False)

    dry = getattr(args, "dry", False)
    as_json = getattr(args, "json", False)
    today = _date.today().isoformat()

    async def _l() -> None:
        from kalshi_toolbox.clients.kalshi_client import KalshiClient
        from kalshi_toolbox.agent.settle import fetch_settlements, settlement_pnl
        from kalshi_toolbox.agent.journal import load_journal, write_journal, DEFAULT_JOURNAL_PATH
        from kalshi_toolbox.agent.learnings import (
            reconcile_outcomes, calibration_table, edge_breakdown, unassigned_settlements,
            flag_rules, append_learnings, load_learnings, DEFAULT_LEARNINGS_PATH,
        )

        client = KalshiClient()
        try:
            raw = await fetch_settlements(client, limit=300)
        finally:
            await client.close()

        settlements = [s for s in (settlement_pnl(r) for r in raw) if s]
        journal = load_journal(strict=True)
        reconciled, newly = reconcile_outcomes(journal, settlements)
        if not dry and newly:
            write_journal(reconciled, DEFAULT_JOURNAL_PATH, expected=journal)

        unassigned = unassigned_settlements(reconciled, settlements)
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
                "unassigned_settlements": unassigned,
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
        if unassigned:
            print(f"  Review {unassigned} settled market(s) with unassigned buys. Check attribution.")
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


# Next to this file, so --demo works from any directory.
_DEMO_FIXTURES = Path(__file__).resolve().parent / "data" / "fixtures"


def _render_policy(policy: dict) -> None:
    """Human-readable view of an Edge Policy. Shared by `policy` and `improve`."""
    meta = policy.get("meta", {})
    print("=" * 64)
    print(f"  EDGE POLICY — {meta.get('generated_date', '?')}"
          f"   (derived from {meta.get('settled_n', 0)} settled trades)")
    print("=" * 64)
    print("  The pre-trade gate your OWN settled record earns.")
    print("  Honest gating: a group with n<5 settled trades gets no opinion.")
    print()

    print("  BLOCKS — category/method your record proves lose money (hard stop)")
    blocks = sorted(policy.get("blocks", []), key=lambda b: b.get("pnl", 0))
    if blocks:
        for b in blocks:
            print(f"    {b['dimension']}={b['label'][:22]:<22} "
                  f"n={b['n']:>3}   pnl=${b['pnl']:>9.2f}")
    else:
        print("    (none — no n>=5 category/method is net-negative)")
    print()

    print("  SIDE WARNINGS — advisory only, never disables a side wholesale")
    warnings = sorted(policy.get("warnings", []), key=lambda w: w.get("pnl", 0))
    if warnings:
        for w in warnings:
            print(f"    side={w['label'][:6]:<6} n={w['n']:>3}   "
                  f"pnl=${w['pnl']:>9.2f}")
    else:
        print("    (none)")
    print()

    print("  HAIRCUTS — est_prob bands you're overconfident in (shrink estimate)")
    haircuts = policy.get("haircuts", [])
    if haircuts:
        for h in haircuts:
            print(f"    {h['band']:<14} n={h['n']:>3}   "
                  f"overconfident by {h['gap']:.0%} → shrink est_prob to {h['shrink_to']:.2f}")
    else:
        print("    (none — every n>=5 band is well-calibrated)")
    print("=" * 64)


def cmd_demo(args: argparse.Namespace) -> None:
    """Run two bots on generated markets. No keys, no account, no real orders."""
    from kalshi_toolbox.sim.commands import run_demo

    try:
        run_demo(days=args.days, seed=args.seed, quiet=args.quiet, html=args.html)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None


def cmd_practice(args: argparse.Namespace) -> None:
    """Replay a trusted strategy against two fictional liquidity assumptions."""
    from kalshi_toolbox.sim.practice import run_practice

    sys.exit(run_practice(seed=args.seed, strategy=args.strategy, starter_path=args.starter,
                          html=args.html, as_json=args.json))


def cmd_corpus_check(args: argparse.Namespace) -> None:
    """Read local snapshot files without loading a strategy or exchange settings."""
    from kalshi_toolbox.data.quality import run_check

    sys.exit(run_check(folder=args.corpus, start=args.start, end=args.end, demo=args.demo,
                       require_depth=args.require_depth, as_json=args.json))


def cmd_backtest(args: argparse.Namespace) -> None:
    """Replay a strategy file through your captured daily snapshots."""
    from kalshi_toolbox.sim.commands import run_backtest

    sys.exit(run_backtest(
        strategy=args.strategy, corpus_dir=args.corpus, outcomes_path=args.outcomes,
        start=args.start, end=args.end, cash=args.cash, count=args.count,
        max_orders_per_day=args.max_orders_per_day, fetch=not args.no_fetch, as_json=args.json,
        html=args.html, require_depth=args.require_depth,
    ))


def cmd_policy(args: argparse.Namespace) -> None:
    """Show the data-driven Edge Policy your settled record earns. Read-only.

    Derives the policy LIVE from your local settled data (the authoritative
    settlements log + your decision journal) and prints it: which category/method
    groups to BLOCK, which sides to warn on, which est_prob bands to haircut. This
    is the honest gate — it never asserts a rule a thin (n<5) sample can't support.

    Needs no network and no keys — it reads local files. Pass --demo to run
    against the shipped fixture (great on a fresh clone), --json for machine
    output. `cli improve` is what pulls fresh settlements and persists the policy
    as the active pre-trade gate.
    """
    import json
    from datetime import date as _date
    from kalshi_toolbox.agent.journal import load_journal, DEFAULT_JOURNAL_PATH
    from kalshi_toolbox.agent.settle import load_settlements, DEFAULT_SETTLEMENTS_PATH
    from kalshi_toolbox.agent.learnings import edge_breakdown, calibration_table
    from kalshi_toolbox.agent.policy import build_settled_records, derive_policy, load_policy
    from kalshi_toolbox.agent.policy_history import matches_derivation

    today = _date.today().isoformat()
    if getattr(args, "demo", False):
        from kalshi_toolbox.data.demo_samples import policy_samples

        try:
            journal, settlements = policy_samples(_DEMO_FIXTURES)
        except (OSError, ValueError):
            print("Bundled examples unavailable. Reinstall the package.", file=sys.stderr)
            raise SystemExit(1) from None
    else:
        settlements = load_settlements(DEFAULT_SETTLEMENTS_PATH, strict=True)
        journal = load_journal(DEFAULT_JOURNAL_PATH, strict=True)

    records = build_settled_records(journal, settlements)
    policy = derive_policy(edge_breakdown(records), calibration_table(records), date=today)

    if getattr(args, "json", False):
        print(json.dumps(policy, indent=2))
        return

    _render_policy(policy)
    if getattr(args, "demo", False):
        return
    from kalshi_toolbox.utils.records import RecordError

    try:
        active = load_policy(strict=True)
    except RecordError:
        print("  Saved gate is unreadable. Preserve the original and inspect an isolated copy.")
        return
    if active is None:
        print("  No active gate saved yet. Run `cli improve` to persist this as")
        print("  the pre-trade gate (data/runtime/edge_policy.json).")
    elif not matches_derivation(active, policy):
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

    An unreadable gate stops the run before any exchange reads. Preserve
    prior files and reconcile a copy when inputs are missing or have changed.
    """
    import json
    from datetime import date as _date
    from kalshi_toolbox.utils.logging_setup import setup_logging

    setup_logging(log_level="WARNING", write_files=False)
    dry = getattr(args, "dry", False)
    as_json = getattr(args, "json", False)
    today = _date.today().isoformat()

    async def _i() -> None:
        from kalshi_toolbox.agent.settle import (
            fetch_settlements, settlement_pnl, record_settlements,
            load_settlements, unseen_settlements, DEFAULT_SETTLEMENTS_PATH,
        )
        from kalshi_toolbox.agent.journal import load_journal, write_journal, DEFAULT_JOURNAL_PATH
        from kalshi_toolbox.agent.learnings import (
            reconcile_outcomes, edge_breakdown, calibration_table, unassigned_settlements,
        )
        from kalshi_toolbox.agent.policy import (
            merge_settlement_records, derive_policy, diff_policy,
            load_policy, policy_matches, save_policy, DEFAULT_POLICY_PATH,
        )
        from kalshi_toolbox.agent.policy_history import (
            evidence_for, evidence_missing, without_evidence,
        )

        from kalshi_toolbox.risk.risk_governor import runtime_file

        from kalshi_toolbox.utils.records import RecordError, same_records, writer_lock

        gate_path = runtime_file(DEFAULT_POLICY_PATH).absolute()
        journal_path = runtime_file(DEFAULT_JOURNAL_PATH).absolute()
        settlement_path = runtime_file(DEFAULT_SETTLEMENTS_PATH).absolute()
        try:
            loaded = load_policy(str(gate_path), strict=True)
        except RecordError:
            print(f"  Saved gate at {gate_path} is unreadable. Nothing was written. "
                  "Preserve the original and reconcile an isolated copy.", file=sys.stderr)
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
            if not dry and mine:
                record_settlements(mine, str(settlement_path))
        except RecordError:
            raise  # Unusable records are not an offline run. Preserve the prior gate.
        except Exception:
            print("  Live settlement pull unavailable. Using the local log.", file=sys.stderr)

        settlements = load_settlements(str(settlement_path), strict=True)
        if dry:  # preview what a real run would see, without recording it
            settlements = settlements + unseen_settlements(settlements, mine)

        # 2. RECONCILE — join settlements back into the journal.
        journal = load_journal(str(journal_path), strict=True)
        reconciled, newly = reconcile_outcomes(journal, settlements)
        unassigned = unassigned_settlements(reconciled, settlements)
        if not dry and newly:
            write_journal(reconciled, str(journal_path), expected=journal)

        # 3. DERIVE — re-derive the policy from the whole settled record. Reuse
        # the reconciled list from step 2 (single reconciliation per run).
        records = merge_settlement_records(reconciled, settlements)
        breakdown = edge_breakdown(records)
        new_policy = derive_policy(breakdown, calibration_table(records), date=today)
        journal_n = sum(1 for r in reconciled if r.get("outcome"))
        new_policy["meta"]["journal_settled_n"] = journal_n
        evidence = evidence_for(reconciled, settlements)
        new_policy["meta"]["evidence"] = evidence

        # 4. DIFF — what did the newest settlements change?
        old_policy = loaded or {"meta": {}, "blocks": [], "warnings": [], "haircuts": []}

        # Fewer settled trades than the saved gate means records were lost.
        old_meta = old_policy.get("meta")
        old_n = old_meta.get("settled_n") if isinstance(old_meta, dict) else None
        new_n = new_policy["meta"]["settled_n"]
        # Settlement-only rows can replace missing journal rows one for one.
        # They lack the method and forecast that created the old rules.
        old_journal_n = old_meta.get("journal_settled_n") if isinstance(old_meta, dict) else None
        lost_method = any(
            b["dimension"] == "method"
            and breakdown["by_method"].get(b["label"], {}).get("n", 0)
            < (b["n"] if type(b.get("n")) is int else 1)
            for b in old_policy.get("blocks", [])
        )
        gate_kept = ((type(old_n) is int and new_n < old_n)
                     or (type(old_journal_n) is int and journal_n < old_journal_n)
                     or lost_method or evidence_missing(old_meta, evidence))
        if gate_kept:
            print(f"  (saved gate kept: it came from {old_n} settled trades, this run has {new_n}. "
                  f"Check missing or changed settlement, journal or method evidence before rebuilding "
                  f"{gate_path}.)", file=sys.stderr)
            new_policy = old_policy
        delta = diff_policy(old_policy, new_policy)

        # 5. PERSIST — save as the active gate (unless dry).
        if dry or gate_kept:
            if not policy_matches(str(gate_path), loaded):
                raise RecordError("Saved gate changed during review. Reconcile before retrying.")
        else:
            # Always acquire in this order. No network reads under a lock.
            with writer_lock(journal_path), writer_lock(settlement_path):
                current = load_journal(str(journal_path), strict=True)
                history = load_settlements(str(settlement_path), strict=True)
                if not (same_records(current, reconciled if newly else journal)
                        and same_records(history, settlements)):
                    raise RecordError("Evidence changed during the review. Reconcile before retrying.")
                save_policy(new_policy, str(gate_path), expected=loaded)

        if as_json:
            print(json.dumps({
                "date": today, "dry": dry, "settlements_pulled": pulled,
                "unassigned_settlements": unassigned,
                "reconciled": newly, "gate_kept": gate_kept, "diff": delta,
                "policy": without_evidence(new_policy),
            }, indent=2))
            return

        _render_policy(new_policy)
        print(f"  LOOP: pulled {pulled} settlement(s), reconciled {newly} new outcome(s)")
        if unassigned:
            print(f"  Review {unassigned} settled market(s) with unassigned buys. Check attribution.")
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

    asyncio.run(_i())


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
    from datetime import date as _date
    from kalshi_toolbox.utils.logging_setup import setup_logging

    setup_logging(log_level="WARNING", write_files=False)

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
        journal = load_journal(strict=True)
        # Read-only: reconcile in memory only; we never persist here.
        reconciled, _ = reconcile_outcomes(journal, settlements)
        report = edge_report(reconciled, today, settlements=settlements)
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
    if "unassigned_settlements" in report:
        print(f"  Unassigned settled markets: {report['unassigned_settlements']}  |  "
              f"older forward outcomes to verify: {report['unverified_outcomes']}")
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
    """Render a private record report (data/runtime/report.md) from persisted data.

    Reads only what the loop already persists — the settlements corpus, the
    decision journal, and the saved Edge Policy — and renders one markdown
    report about your own account. Works fully offline; the live account
    snapshot is best-effort and the report notes its absence rather than
    failing. Pass --stdout to print instead of writing the file.
    """
    from datetime import date as _date
    from kalshi_toolbox.utils.logging_setup import setup_logging

    setup_logging(log_level="WARNING", write_files=False)

    from kalshi_toolbox.agent.edge import edge_report
    from kalshi_toolbox.agent.journal import load_journal
    from kalshi_toolbox.agent.learnings import reconcile_outcomes
    from kalshi_toolbox.agent.policy import load_policy
    from kalshi_toolbox.agent.report import render_report
    from kalshi_toolbox.utils.local_html import write_account_report
    from kalshi_toolbox.agent.settle import load_settlements, summarize_settlements

    settlements = load_settlements(strict=True)
    journal = load_journal(strict=True)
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
    from kalshi_toolbox.risk.risk_governor import resolve_audit_path, runtime_file

    audit = resolve_audit_path()
    if equity and audit.exists():
        import json

        rebases = [json.loads(line) for line in audit.read_text().splitlines() if line.strip()]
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
        edge=edge_report(reconciled, _date.today().isoformat(), settlements=settlements),
        policy=load_policy(),
    )
    if getattr(args, "stdout", False):
        print(md)
        return
    out = runtime_file("report.md")
    write_account_report(out, md)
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

    setup_logging(log_level="WARNING", write_files=False)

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
            if any(not math.isfinite(p) or not math.isfinite(s) or p < 0 or s < 0
                   for p, s in yes):
                raise ValueError("invalid YES bid or depth")
            yb = max((p for p, size in yes if size > 0), default=None)
            no_ask = float(1 - Decimal(str(yb))) if yb is not None else None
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
    quote = f"{no_ask:.2f}" if no_ask == round(no_ask, 2) else f"{no_ask:.4f}"
    print(f"  NO ask: {quote}  (implied YES {implied_yes}%)")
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
        from kalshi_toolbox.utils.balances import balance_cents
        from kalshi_toolbox.utils.pagination import fetch_all_pages

        client = KalshiClient()
        try:
            # Fetch balance
            cash_cents, portfolio_value_cents = balance_cents(await client.get_balance())
            balance_usd = cash_cents / 100.0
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


def _usage_directory(value: str) -> Path:
    if not value.strip():
        raise argparse.ArgumentTypeError("Choose a nonempty private directory.")
    return Path(value)


def cmd_costs(args: argparse.Namespace) -> None:
    """Inspect overlapping local cost records. No API or model call."""
    import json

    from kalshi_toolbox.agent.costs import cost_review, display

    report = cost_review(args.directory, values=args.values)
    print(json.dumps(report, allow_nan=False) if args.json else display(report))
    if not args.demo and report["status"] != "consistent":
        raise SystemExit(1)


def cmd_history(args: argparse.Namespace) -> None:
    """Review local trade logs. The check flag omits all identifying details."""
    from kalshi_toolbox.agent.history import HistoryError, history

    limit = getattr(args, "limit", 50)
    try:
        report = history(limit, getattr(args, "database", None))
    except HistoryError as exc:
        print(exc)
        if exc.issue in ("missing", "empty"):
            return
        raise SystemExit(1) from None
    if getattr(args, "check", False):
        print("Local trade rows readable. Account coverage and ownership are unverified.")
        return

    totals = report.total
    print("=" * 70)
    print("  Local trade logs · account coverage, fees and ownership unverified")
    print(f"  Total Trades:  {totals.trades}")
    print(f"  Win Rate:      {totals.wins/totals.trades*100:.1f}%")
    print(f"  Total P&L:     ${totals.pnl:.2f}")
    print(f"  Avg per trade: ${totals.pnl/totals.trades:.2f}")
    print()
    print(f"  {'Recorded label':<22} {'Trades':>7} {'WR':>6} {'P&L':>10}")
    print(f"  {'-'*22} {'-'*7} {'-'*6} {'-'*10}")
    for label, group in sorted(report.labels.items(), key=lambda item: item[1].pnl, reverse=True):
        wr = f"{group.wins/group.trades*100:.0f}%"
        print(f"  {label:<22} {group.trades:>7} {wr:>6} ${group.pnl:>9.2f}")
    print()
    print(f"  Recent {len(report.recent)} by entry time:")
    print(f"  {'Market':<28} {'Side':>4} {'Entry':>6} {'Exit':>6} {'Qty':>4} {'P&L':>8}  Label")
    print(f"  {'-'*28} {'-'*4} {'-'*6} {'-'*6} {'-'*4} {'-'*8} {'-'*12}")
    for t in report.recent:
        print(
            f"  {t['market_id'][:28]:<28} {t['side']:>4} "
            f"{t['entry_price']:>6.2f} {t['exit_price']:>6.2f} "
            f"{t['quantity']:>4} ${t['pnl']:>7.2f}  {t['strategy'] or ''}"
        )
    if report.blocked:
        print(f"\n  {report.blocked} trades blocked by portfolio enforcer")
    print("=" * 70)


def open_positions_from_v2(rows: list[dict]) -> list[tuple[str, float]]:
    """Read every position once, preserving signed hundredths and account scope.

    Legacy integer positions are supported. Reject ambiguous even-zero rows
    and counts the client cannot represent exactly.
    """
    from kalshi_toolbox.utils.order_evidence import order_path_id, position_size

    positions = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid position")
        ticker = order_path_id(row.get("ticker"))
        if ticker in seen:
            raise ValueError("repeated position")
        seen.add(ticker)
        if "position_fp" not in row and type(row.get("position")) is int:
            row = dict(row, position_fp=str(row["position"]))
        signed = position_size(row, ticker)
        quantity = float(signed)
        if Decimal(str(quantity)) != signed or Decimal(f"{quantity:.2f}") != signed:
            raise ValueError("unrepresentable position")
        if signed:
            positions.append((ticker, quantity))
    return positions


def cmd_close_all(args: argparse.Namespace) -> None:
    """Owner-controlled preview or best-effort reduce-only IOC exits.

    Scope includes manual positions. An exact order receipt describes this
    request only. Verify residual positions and resting orders separately.
    """
    import uuid

    auto_yes = getattr(args, "yes", False)
    live_mode = getattr(args, "live", False)

    print("=" * 56)
    print("  CLOSE ALL POSITIONS")
    print("=" * 56)
    print("  Account-wide scope includes manual and unassigned holdings.")
    if not live_mode:
        print("  DRY RUN — no orders will be sent. Pass --live to actually sell.")
    print()
    print("  Each sale uses a reduce-only immediate-or-cancel limit.")
    print("  Do not use on mixed accounts. This cannot identify position ownership.")
    print("  You may realize a loss on positions trading below entry.")
    print("  Stop the bot first (Ctrl-C) before running this command.")
    print()

    if live_mode and not auto_yes:
        confirm = input("  Type 'CLOSE ALL' to proceed: ").strip()
        if confirm != "CLOSE ALL":
            print("  Aborted.")
            return

    async def _close() -> int:
        """Returns how many positions it could not sell or could not read."""
        from kalshi_toolbox.clients.kalshi_client import (
            KalshiClient, KalshiOrderBlocked, build_order_v2_payload, order_definitely_rejected,
        )
        from kalshi_toolbox.jobs.execute import _order_outcome, _sellable_contracts
        from kalshi_toolbox.utils.exit_receipts import direct_exit
        from kalshi_toolbox.utils.market_quote import fetch_exit_bid
        from kalshi_toolbox.utils.pagination import fetch_all_pages
        client = KalshiClient()

        async def positions_page(**kw) -> dict:
            from kalshi_toolbox.utils.order_evidence import require_primary

            resp = await client.get_positions(**kw)
            if (not isinstance(resp, dict) or resp.get("error") is not None
                    or not isinstance(resp.get("cursor"), str)):
                raise ValueError("unverified position page")
            require_primary(resp)
            return resp

        try:
            receipts: set[str] = set()
            placed = 0
            failed = 0
            try:
                rows = await fetch_all_pages(positions_page, "market_positions")
            except Exception:
                print("  Error: incomplete positions. No orders sent. Failed: 1")
                return 1
            try:
                market_positions = open_positions_from_v2(rows)
            except (ValueError, ArithmeticError):
                print("  Error: unreadable position row. No orders sent. Failed: 1")
                return 1

            if not market_positions:
                print("  No open positions on Kalshi.")
                return 0

            print(f"  Found {len(market_positions)} open position(s).")
            print()

            for ticker, contracts in market_positions:
                side = "yes" if contracts > 0 else "no"
                quantity = abs(contracts)

                # Net resting orders against the holding, as `close` does, so a
                # second run can't sell past the position and open the other side.
                try:
                    sellable = await _sellable_contracts(client, ticker, side)
                except Exception:
                    print(f"  ❌ {ticker}: resting-orders check failed")
                    failed += 1
                    continue
                if sellable is None:
                    print(f"  ❌ {ticker}: can't read what's held or resting — sent nothing")
                    failed += 1
                    continue
                if (type(sellable) not in (int, float) or not math.isfinite(sellable)
                        or Decimal(f"{sellable:.2f}") != Decimal(str(sellable))):
                    print("  Unverified available quantity. No sale sent.")
                    failed += 1
                    continue
                quantity = min(quantity, sellable)
                if quantity <= 0:
                    print(f"  ⚠️  {ticker}: resting orders cover the holding, so it stays open "
                          "until they fill. Check the outstanding commitments.")
                    failed += 1
                    continue

                try:
                    bid = await fetch_exit_bid(client, ticker, side)
                    best_bid_cents = bid.cents
                    at_bid = min(Decimal(str(quantity)), bid.size)
                    quantity = float(at_bid)
                    if Decimal(str(quantity)) != at_bid or Decimal(f"{quantity:.2f}") != at_bid:
                        raise ValueError("Unsupported bid size")
                except Exception:
                    print(f"  ❌ {ticker}: unverified bid. No sale sent.")
                    failed += 1
                    continue

                if not live_mode:
                    if quantity != abs(contracts):
                        print("  Only part of the listed holding is available at the bid.")
                        failed += 1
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
                    "reduce_only": True,
                }
                if side == "yes":
                    order_params["yes_price"] = best_bid_cents
                else:
                    order_params["no_price"] = best_bid_cents

                try:
                    sent = build_order_v2_payload(**order_params)
                except (ValueError, TypeError, OverflowError):
                    print("  Invalid order terms. No request sent.")
                    failed += 1
                    continue

                try:
                    resp = await client.place_order(**order_params, guarded_quote=bid.quote)
                except Exception as exc:
                    failed += 1
                    if isinstance(exc, KalshiOrderBlocked):
                        print("  Risk check blocked dispatch. Further attempts stopped.")
                        break
                    if order_definitely_rejected(exc):
                        print("  Exchange refused the order.")
                        continue
                    print("  Order outcome unverified. Further attempts stopped. Check Kalshi.")
                    break

                try:
                    receipt = direct_exit(resp, sent)
                    if receipt.order_id in receipts:
                        raise ValueError("Repeated receipt")
                except (ValueError, TypeError, ArithmeticError, KeyError):
                    print("  Order outcome unverified. Further attempts stopped. Check Kalshi.")
                    failed += 1
                    break
                receipts.add(receipt.order_id)
                if receipt.filled != Decimal(sent["count"]):
                    result = "partial fill" if receipt.filled else "no fill"
                    print(f"  IOC reported {result}. Review remaining inventory.")
                    failed += 1
                elif receipt.filled != Decimal(str(abs(contracts))):
                    print("  Only part of the listed holding was available. Review remaining inventory.")
                    failed += 1
                else:
                    print("  Full quantity reported for this request.")
                    placed += 1

            print()
            # A resting order on the held side can fill after the sell and rebuild the
            # position. close-all cancels nothing, so it only names them.
            sides = {t: "yes" if c > 0 else "no" for t, c in market_positions}
            try:
                resting = await fetch_all_pages(client.get_orders, "orders", status="resting")
                if any(not isinstance(o, dict) or not isinstance(o.get("ticker"), str)
                       or not o["ticker"].strip() for o in resting):
                    raise RuntimeError("unidentified resting order")
                on_held = [o for o in resting if o["ticker"] in sides]
                add_back = sorted({o["ticker"] for o in on_held
                                   if _order_outcome(o) == sides[o["ticker"]]})
                unread = sorted({o["ticker"] for o in on_held if _order_outcome(o) is None})
                if add_back:
                    print(f"  ⚠️  Resting orders can add back to: {', '.join(add_back)}. "
                          "Existing orders are untouched. Verify them separately.")
                if unread:
                    print(f"  ❌ Resting orders it can't read on: {', '.join(unread)}.")
                    failed += 1
            except Exception:
                # An unverified stop isn't a verified one: this exits 1 too.
                print("  ❌ Couldn't check for resting orders that add back.")
                failed += 1

            print(f"  {'Full receipts' if live_mode else 'Would place'}: {placed} | Failed: {failed}")
            print()
            print("  Verify fills, fees and remaining positions independently.")
            print("  Existing orders stay in place. A full receipt cannot prove a flat account.")
            if failed:
                print(f"  ❌ {failed} failure(s): a position may still be open. See the lines above.")
            return failed
        finally:
            await client.close()

    try:
        failed = asyncio.run(_close())
    except Exception:
        print("  Error: account review incomplete. Check the exchange before further action.")
        sys.exit(1)
    if failed:
        sys.exit(1)


def cmd_setup(args: argparse.Namespace) -> None:
    """Put the Kalshi key pair in place and check that it works."""
    from kalshi_toolbox.setup_wizard import cmd_setup as _cmd_setup

    _cmd_setup(args)


def cmd_self_test(args: argparse.Namespace) -> None:
    """Check the installation without an account, keys, disk database or network."""
    from kalshi_toolbox.self_test import run

    run(as_json=args.json)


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

    p_tour = subparsers.add_parser(
        "tour", help="Make a standalone browser tour of three fictional trading decisions",
        allow_abbrev=False,
    )
    p_tour.add_argument("--html", default="data/reports/tour.html", metavar="PATH",
                        help="Write the tour here (default data/reports/tour.html)")
    p_tour.set_defaults(func=cmd_tour)

    p_self = subparsers.add_parser(
        "self-test",
        help="Test the installation offline with fictional inputs and no credentials",
        description="Check dependencies, report templates, fee math, receipts and in-memory SQLite.",
    )
    p_self.add_argument("--json", action="store_true", help="Print a short diagnostic summary")
    p_self.set_defaults(func=cmd_self_test)

    # --- run ---
    p_run = subparsers.add_parser(
        "run",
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

    p_quote = subparsers.add_parser("quote", help="Offline binary payoff and break-even estimate")
    p_quote.add_argument("--price-cents", type=int, required=True, help="Chosen side price in whole cents")
    p_quote.add_argument("--contracts", type=int, default=1)
    p_quote.add_argument("--extra-cents", type=int, default=1, help="Stress cost per contract")
    p_quote.add_argument("--json", action="store_true")
    p_quote.set_defaults(func=cmd_quote)

    p_depth = subparsers.add_parser(
        "depth", help="Walk a fictional or saved order book offline",
        description="Estimate available size at a dollar limit, cost and break-even. No network or orders.",
    )
    depth_source = p_depth.add_mutually_exclusive_group(required=True)
    depth_source.add_argument("--demo", action="store_true", help="Use the fictional ladder")
    depth_source.add_argument("--file", metavar="FILE", help="One private orderbook_fp JSON response")
    p_depth.add_argument("--side", choices=("yes", "no"), default="yes")
    p_depth.add_argument("--contracts", default="10", help="Requested size (default 10)")
    p_depth.add_argument("--limit", default="0.4300", help="Limit in dollars, e.g. 0.4300 (default)")
    p_depth.add_argument("--multiplier", default="1", help="General taker fee multiplier (default 1)")
    p_depth.add_argument("--json", action="store_true", help="Include levels and rounding details")
    p_depth.add_argument(
        "--html", metavar="FILE", nargs="?", const="data/reports/book-lab.html",
        help="With --demo, write the fixed interactive example (default data/reports/book-lab.html)",
    )
    p_depth.set_defaults(func=cmd_depth)

    p_costs = subparsers.add_parser(
        "costs", help="Compare local AI spending counters offline", allow_abbrev=False
    )
    cost_source = p_costs.add_mutually_exclusive_group(required=True)
    cost_source.add_argument("--demo", action="store_true", help="Investigate a fictional mismatch")
    cost_source.add_argument("--directory", type=_usage_directory, help="Inactive private working directory copy")
    p_costs.add_argument("--values", action="store_true", help="Include amounts and counts locally")
    p_costs.add_argument("--json", action="store_true")
    p_costs.set_defaults(func=cmd_costs)

    p_equity = subparsers.add_parser(
        "equity", help="Check cash flows and marked equity offline", allow_abbrev=False,
    )
    source = p_equity.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Walk through a fictional account")
    source.add_argument("--example-csv", action="store_true", help="Print a fictional CSV template")
    source.add_argument("--file", type=Path, help="Private checkpoint CSV. Status only by default.")
    source.add_argument("--demo-ledger", action="store_true", help="Replay a fictional account with a hidden loss")
    source.add_argument("--example-ledger", action="store_true", help="Print the fictional activity JSONL")
    source.add_argument("--ledger", type=Path, metavar="JSONL",
                        help="Check fills, settlements, holdings and cash offline. Totals hidden by default.")
    p_equity.add_argument("--month", metavar="YYYY-MM", help="Require a complete UTC calendar month")
    p_equity.add_argument("--previous-file", type=Path, metavar="COPY",
                          help="Prior month in the same format. Replay also compares holdings and IDs.")
    p_equity.add_argument("--local-totals", action="store_true", help="Display sensitive aggregate figures")
    p_equity.add_argument("--html", nargs="?", const="data/reports/account-replay.html", metavar="PATH",
                          help="Export the interactive fictional account. Use with --demo-ledger only.")
    p_equity.add_argument("--json", action="store_true", help="Machine-readable check result")
    p_equity.set_defaults(func=cmd_equity)

    p_sources = subparsers.add_parser(
        "attribution", help="Check fill IDs or investigate a fictional account offline.",
        allow_abbrev=False,
    )
    source = p_sources.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Try fictional mixed activity offline")
    p_sources.add_argument("--html", nargs="?", const="data/reports/investigation.html",
                           metavar="FILE", help="Write an interactive fictional case with --demo only")
    source.add_argument("--fills", metavar="JSONL", help="Private primary-account fill rows")
    source.add_argument("--account-since", metavar="YYYY-MM-DD",
                        help="Read primary-account fills since 00:00 UTC, including archived fills")
    p_sources.add_argument("--journal", metavar="JSONL", help="Required decision journal except for --demo")
    p_sources.add_argument("--manual-ids", metavar="JSONL", help="Optional owner-verified order ID rows")
    p_sources.add_argument("--local-totals", action="store_true", help="Show counts of orders by source")
    p_sources.add_argument("--json", action="store_true", help="Machine-readable evidence flags")
    p_sources.set_defaults(func=cmd_attribution)

    p_checkup = subparsers.add_parser(
        "checkup", help="Read account and local risk state. Print review flags only. No orders."
    )
    p_checkup.add_argument("--json", action="store_true", help="Emit only fixed review codes")
    p_checkup.add_argument("--database", metavar="COPY", help="Only inspect receipts in an inactive SQLite copy offline")
    p_checkup.add_argument("--explain", action="store_true",
                           help="With --database, explain the first failed check in each section using fixed codes")
    p_checkup.set_defaults(func=cmd_checkup)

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
    p_trade.add_argument("--price", type=float, default=None,
                         help="Limit price in dollars for the chosen side; default = current ask")
    p_trade.add_argument("--type", dest="type", default="limit", choices=["limit", "market"])
    p_trade.add_argument("--est-prob", dest="est_prob", type=float, default=None,
                         help="Your estimated probability the bought side wins (drives edge + calibration)")
    p_trade.add_argument("--rationale", default="", help="Why you're making this trade (journaled)")
    p_trade.add_argument("--method", help="Research method for the policy gate and decision journal")
    p_trade.add_argument("--category", default="", help="Market category (journaled)")
    p_trade.add_argument("--max-pct", dest="max_pct", type=float, default=0.10,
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
        help="Preview a reduce-only immediate-or-cancel sale for ONE position.",
        description=(
            "Preview a price-limited, reduce-only IOC sale. Check ownership first. "
            "The live client rechecks whole contracts available after resting orders. "
            "A manual halt blocks dispatch. An accepted order may fill partially or "
            "remain unfilled. Review actual fills before any further action."
        ),
    )
    p_trade.add_argument(
        "--expires-min", type=int, default=None,
        help="Expire a resting limit order after N minutes (resting-bid nets must not go stale)",
    )
    p_close.add_argument("--ticker", required=True, help="Market ticker to close")
    p_close.add_argument("--count", type=int, default=None,
                         help="Whole contracts to sell (default: all available after resting orders)")
    p_close.add_argument("--price", type=float, default=None,
                         help="Limit sell price in dollars (default: current bid)")
    p_close.add_argument("--rationale", default="", help="Why you're closing (journaled)")
    p_close.add_argument("--live", action="store_true",
                         help="Actually place the sell (default: dry-run preview)")
    p_close.set_defaults(func=cmd_close)

    # --- settle ---
    p_settle = subparsers.add_parser(
        "settle",
        help="Check a local settlement file offline or record recent account payouts",
        description=(
            "Use --demo or --check-file to work offline without credentials. "
            "With no options this reads the account, appends recent settlements "
            "and prints private details. Account payouts cannot establish a strategy return."
        ),
    )
    local = p_settle.add_mutually_exclusive_group()
    local.add_argument("--check-file", metavar="COPY", help="Check a local JSONL copy without writing")
    local.add_argument("--demo", action="store_true", help="Replay a fictional cents and dollars error")
    p_settle.add_argument("--json", action="store_true", help="Machine-readable offline checks only")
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
        help="Render a private record report (data/runtime/report.md) from persisted data. Offline-capable.",
        description=(
            "Render one markdown report about your own account from what the "
            "loop already persists: the settlements corpus, the decision "
            "journal, and the saved Edge Policy. The report stays on your "
            "machine. The live account snapshot is best-effort; without keys "
            "the report still renders and notes the snapshot's absence. Pass "
            "--stdout to print instead of writing data/runtime/report.md."
        ),
    )
    p_report.add_argument("--stdout", action="store_true",
                          help="Print the markdown instead of writing data/runtime/report.md")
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
    p_demo.add_argument("--html", nargs="?", const="data/reports/demo.html", metavar="FILE",
                        help="Write an interactive offline comparison (default data/reports/demo.html)")
    p_demo.set_defaults(func=cmd_demo)

    p_practice = subparsers.add_parser(
        "practice", help="Try a strategy on fictional markets, with and without displayed size.",
        description="Run the built-in example, save a starter, or load trusted Python code. "
                    "Only run files you trust. Code can access your files and the network.",
    )
    choice = p_practice.add_mutually_exclusive_group()
    choice.add_argument("--starter", metavar="FILE.py", help="Write a new editable starter file")
    choice.add_argument("--strategy", metavar="FILE.py", help="Execute a trusted decide(market) file")
    p_practice.add_argument("--seed", type=int, default=6, help="Generated sample seed (default 6)")
    p_practice.add_argument("--html", nargs="?", const="data/reports/practice.html", metavar="FILE",
                            help="Save a private report (default data/reports/practice.html)")
    p_practice.add_argument("--json", action="store_true", help="Print aggregate results only")
    p_practice.set_defaults(func=cmd_practice)

    p_quality = subparsers.add_parser(
        "corpus-check", help="Check saved daily snapshots offline before loading a strategy."
    )
    p_quality.add_argument("--corpus", help="Snapshot folder (default data/corpus)")
    p_quality.add_argument("--demo", action="store_true", help="Try three fictional snapshots in memory")
    p_quality.add_argument("--start", default="", help="First UTC day, YYYYMMDD")
    p_quality.add_argument("--end", default="", help="Last UTC day, YYYYMMDD")
    p_quality.add_argument("--require-depth", action="store_true", help="Require both displayed sizes")
    p_quality.add_argument("--json", action="store_true", help="Print fixed codes and aggregate counts")
    p_quality.set_defaults(func=cmd_corpus_check)

    p_bt = subparsers.add_parser(
        "backtest",
        help="Replay a strategy file through your captured daily snapshots.",
        description=(
            "Replay decide(market) from a strategy file through the snapshots under "
            "data/corpus (capture them with `python -m kalshi_toolbox.data.corpus`). "
            "Orders pass the real risk governor and guards against a simulated exchange. "
            "Settlement results are fetched from Kalshi once and cached; no order is sent."
        ),
    )
    p_bt.add_argument("--strategy", required=True, help="Python file with a decide(market) function")
    p_bt.add_argument("--html", nargs="?", const="data/reports/backtest.html", metavar="FILE",
                      help="Write an aggregate private replay (default data/reports/backtest.html)")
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
    p_bt.add_argument("--require-depth", action="store_true",
                      help="Limit fills to displayed whole contracts, skipping missing sizes")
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
                          help="Run against the shipped demo fixture (works on a fresh clone)")
    p_policy.add_argument("--json", action="store_true",
                          help="Emit machine-readable JSON instead of the human view")
    p_policy.set_defaults(func=cmd_policy)

    # --- improve ---
    p_improve = subparsers.add_parser(
        "improve",
        help="Review settlement history and update the saved decision rules",
        description=(
            "Read recent primary-account settlements and reconcile the journal. "
            "Compare proposed decision rules with the saved policy. Writes by default. "
            "Use --dry for a preview. If the account read fails, the command uses "
            "the local settlement log. A change to previously used evidence can "
            "keep the existing policy in force."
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
        help="Read the working directory's local trade history",
        description="Review private local trade rows. Account coverage and labels are unverified.",
    )
    p_history.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Recent trades to show, 1 to 500 (default 50)",
    )
    p_history.add_argument("--database", help="Explicit local SQLite copy (default ./trading_system.db)")
    p_history.add_argument("--check", action="store_true", help="Omit all private rows and totals")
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
        help="Preview account-wide exits. Includes manual positions.",
        allow_abbrev=False,
        description=(
            "Preview all holdings after stopping every writer. Live requests are "
            "price-limited reduce-only immediate-or-cancel sales. Existing orders "
            "are left in place. Avoid on mixed accounts. Verify every fill independently."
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
    if args.func is cmd_improve:
        from kalshi_toolbox.utils.records import RecordError

        try:
            args.func(args)
        except (RecordError, OSError):
            parser.exit(1, "Policy update stopped. Preserve the files and reconcile a copy.\n")
        return
    args.func(args)


if __name__ == "__main__":
    main()

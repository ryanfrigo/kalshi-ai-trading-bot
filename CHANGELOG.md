# Changelog

This project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

[Try the preview and review migration steps](docs/PREVIEW.md) before using a working installation.

### Added

- [Replay drawdown](docs/STRATEGY_REVIEW.md) now includes a second calculation through known interim payouts. Snapshot drawdown remains available for comparison.
- [`checkup --database COPY --explain`](docs/EXIT_RECEIPTS.md#find-the-first-failed-check) identifies the first failed receipt check per section offline. Optional JSON reason codes omit paths, amounts and order IDs.
- [Three checks before you trust a bot](docs/TOUR.md) runs as a single offline HTML file. `kalshi-bot tour` rebuilds it. The optional [AI lab](docs/AI_LAB.md) exposes four fictional exercises over MCP.
- [`depth --demo --html`](docs/DEPTH.md) walks a fictional order book. Vary the limit and quantity to see unfilled size, cash rounding and estimated fees.
- [`self-test`](README.md#troubleshooting) checks the package, templates and basic calculations without keys. [`costs --demo`](docs/AI_COSTS.md) demonstrates why local model charge records can disagree.
- [`equity --demo-ledger --html`](docs/ACTIVITY.md) plots account value before and after transfers. A missing or conflicting record withholds the result.
- [`equity --demo-ledger`](docs/ACTIVITY.md) replays four fictional fills, two settlements and two external transfers. `--ledger COPY` compares each signed holding and cash checkpoint offline. Totals stay hidden unless explicitly requested.
- `checkup --database COPY` reviews SQLite entry and exit receipts offline. A missing or busy copy, pending sale, conflicting ID or incomplete fee needs review. Account checkup also inspects exits when an optional local database exists.
- `settle --check-file COPY` checks a private JSONL copy offline. It reports up to 12 issues by line number. `settle --demo` shows how a fictional 250-cent payout becomes $2.50 in the local log.
- `equity --file … --month YYYY-MM` checks a full UTC month. The optional `--previous-file` verifies prior cash and marks separately. [Private totals and corrections](docs/STRATEGY_REVIEW.md#check-the-month-boundary) remain local.
- [Practice](docs/PRACTICE.md) replays the same decisions on generated markets with two fill assumptions. Use `practice --starter my_strategy.py --html` for an editable example and an offline report. Loading trusted Python strategy files now reads the latest source even after rapid edits.
- `corpus-check` distinguishes unavailable prices from a quiet book, checks dates, quote units and event labels, and reports coverage gaps offline. Try `corpus-check --demo`. Backtests now skip conflicting daily files before passing their rows to the strategy.
- `attribution --demo --html` creates [Whose profit is it?](docs/INVESTIGATION.md), an offline investigation of mixed orders and a missing partial fill. Private inputs are rejected before any file or account read. The terminal demo now uses the same fictional account.
- `demo --html` and `backtest --html` generate offline reviews with a drawdown view, estimated cost sensitivity and paired forecast scores. The paper ledger now works offline and displays gross and estimated net results together.
- `backtest --require-depth` limits simulated fills to displayed whole contracts. New captures preserve optional size and event fields. Reviews show closed P&L after separately removing the best event and UTC entry day when identifiable.
- `quote` estimates a binary payoff. `checkup` reads an account and prints review flags only. The separate `kalshi-review-mcp` server exposes only those two tools.
- `equity --demo` demonstrates offline reconciliation and time-weighted return from marked checkpoints. Local CSV files show status only unless the operator asks for totals.
- `attribution --demo` illustrates order evidence on a shared account. Compare private JSONL records or explicitly request primary-account fills, with optional owner-confirmed order IDs and category-only output by default.
- The directional IOC executor records a request ID in SQLite before submission. Partial fills use the confirmed quantity and average execution price. Unresolved requests are preserved for review.
- The daily NO-side example separately saves an intent before submitting a limit order. An ambiguous result blocks further submissions on this path until reviewed. See [interrupted daily orders](docs/STRATEGY_REVIEW.md#interrupted-daily-orders).

### Changed

- [Portfolio pagination](docs/STRATEGY_REVIEW.md#portfolio-page-completeness) requires an explicit final cursor. Incomplete pages block guarded entries, reductions and request recovery. Custom adapters must preserve the actual cursor.
- The SQLite tracker now waits for open requests across the whole ledger. Unresolved entries and exits can prevent other sales. All four claim and receipt methods must confirm commits with `True`. [Upgrade notes](docs/EXIT_RECEIPTS.md).
- In the example bot, an uncertain exchange write or unconfirmed receipt stops other tasks from submitting or canceling orders. A history lookup remains available. An order ID alone cannot restore the current run.
- The [preview installer](docs/INSTALL.md) checks a separate copy of the download and reuses a verified environment. Pressing Enter skips account setup and installing uv. Git worktrees must be updated with Git.
- Single-position CLI and MCP closes and new SQLite tracker sales now request price-limited reduce-only immediate-or-cancel execution. [Check the reported quantity](docs/MCP.md#how-to-read-a-close). A partial fill leaves inventory open. The tracker [leaves existing orders alone](docs/EXIT_RECEIPTS.md) and skips another sale for the same market within one tracking pass.
- Private settlement history now needs count, side, result, dollar cost, payout, fee and net amount together. A discrepancy stops the append and policy update. New multi-order estimates keep six decimal places and distribute rounding consistently. [Review prior files before upgrading](docs/STRATEGY_REVIEW.md#when-a-settlement-can-be-linked).
- [Settlement history](docs/STRATEGY_REVIEW.md#when-a-settlement-can-be-linked) requests the primary subaccount on every page. Verify older logs before upgrading. Changed timestamps stop reconciliation. Two-sided positions retain their P&L and leave the directional score and policy sample. Per-side totals now sum unrounded amounts.
- Guarded journal entries with an `order_type` need terminal evidence before new settlement credit. Compare the preserved `requested_price` with the execution `price`. A different order limit, unsupported sale price or duplicate request requires review. Existing saved outcomes are unchanged.
- Python `reconcile_fills` preserves records unless supplied `terminal_orders`. Missing fills do not prove a cancellation. Full fills now save terminal evidence for later comparisons. See [migration notes](docs/STRATEGY_REVIEW.md#fill-reconciliation-for-python-callers).
- CLI and full MCP history now use the launch directory's `trading_system.db` like the default writer. Older reads used the installation directory. Check both locations privately. `history --check` omits all rows and metrics. CLI `--database` accepts an explicit local copy. A busy or malformed ledger withholds the summary. [Migration notes](docs/STRATEGY_REVIEW.md#find-the-local-trade-history).
- Python replays now require a fresh work directory separate from account state. Simulated requests use a small staging file and a complete run history, avoiding repeated scans of the entire journal.
- [Daily captures](docs/CORPUS.md) use public event pages without API keys. New files record the completion time and refuse missing fixed-point prices, incomplete pages and stale replies. Existing files stay in place.
- Replay now reports Brier gain per trade and with equal weight per parent event. The interval keeps entire events and UTC entry days together, including indirect links. Older captures missing event IDs keep the raw scores. Their grouped comparison is withheld.
- Guarded buys and individual closes sync a pending request before dispatch. An unresolved request blocks further guarded submissions sharing that journal. See [recovery and permission checks](docs/STRATEGY_REVIEW.md#interrupted-guarded-orders) before upgrading. Preview mode remains read-only.
- An order creation makes one submission attempt, even on connection failure or throttling. Unclear replies require a consistent current and historical lookup. Check the original request before taking any further action. Ordinary GET requests retain their retry behavior.
- The [standalone paper runner](docs/PAPER_SIGNALS.md) now requires an explicit ticker and decision source. Bare invocation prints help. Update old loop commands before use. The runner uses typed market and position objects, checks both dollar asks and displayed depth, rechecks the quote, and writes a separate paper analysis file. No exchange credentials are needed. Resolves the paper price fallback reported in [#186](https://github.com/ryanfrigo/kalshi-ai-trading-bot/issues/186#issuecomment-7662517443).
- Guarded buys and closes now store a local `submission_route`. A replay identifies itself separately. New decision records default to `strategy="unspecified"` in place of a fixed model name. Explicit strategy names and historical rows are preserved.
- The default journal, policy, settlements, learnings and account report follow the governor runtime directory. Check for older copies in other working directories before upgrading. See [operator notes](docs/STRATEGY_REVIEW.md).
- Replays freeze chronological decisions. Invalid captures are reported as gaps. Fractional payouts affect simulated dollars and stay out of binary scoring.
- The portfolio allocator sizes the selected side, respects fractional Kelly caps and uses the same ten-point gross ask check as immediate execution.
- New journal outcomes require matching order evidence, side, size and total entry cost even for a single buy. Unexplained settlements stay in account-level evidence. `learnings` and `improve` flag unsettled attribution. Earlier saved outcomes stay unchanged. [Review the rules](docs/STRATEGY_REVIEW.md#when-a-settlement-can-be-linked) before upgrading.
- The shared edge filter deducts estimated entry fees. The daily NO-side example budgets planned orders together with existing resting commitments. The AI position manager enforces its 97% utilization ceiling. Review these [changes in behavior](docs/STRATEGY_REVIEW.md#which-controls-apply) before upgrading.
- A failed AI cycle no longer attempts an alternate trading strategy. The launcher keeps stricter user limits. Missing or invalid risk settings halt new orders. The order client requires a stable ID and an explicit price in whole cents.
- Replays report coverage separately from statistical sample size. Missing endpoints, conflicting outcomes and unknown settlement dates receive explicit handling.
- Incomplete event pagination and repeated tickers stop new captures. Local snapshots use a private temporary file and a lock when replacing a completed day.
- Execution summaries distinguish plans from new entries. The legacy `TradingSystemResults.portfolio_expected_return` and `expected_annual_return` fields now return `None`. Maker profit estimates in dollars and directional forecasts over different horizons have no common return denominator.

### Fixed
- The simulator validates payout batches before changing positions. It rounds total proceeds down per lot and excludes scalar endpoints from binary scores. Older replays may differ by a cent per fractional lot or report different win rates.
- [Backtest evidence](docs/STRATEGY_REVIEW.md) rejects legacy settlement fields in snapshots and contradictory outcomes. Damaged caches block new appends.
- Conflicting contract values or legacy payout cents leave positions open and paper signals pending. [Review settlement assumptions](docs/PAPER_SIGNALS.md).
- Account integration tests require explicit selection. The order integration files refuse standalone execution. See [test safety](SECURITY.md#test-suite-safety).
- [Stream recovery](docs/STREAM_RECOVERY.md) invalidates affected books after sequence gaps and requires replacement snapshots.
- Entry and exit price checks include displayed size. Stale or conflicting quotes block guarded dispatch. [SQLite review](docs/EXIT_RECEIPTS.md) now checks the saved set of individual exit fills when available.
- The client rechecks the halt flag, runtime and baseline file after signing. Broken links and non-regular halt flags stop new orders. A local refusal before dispatch never enters exchange recovery.
- Paper and position tracking wait for a finalized, timestamped market payout. The paper runner unwraps the REST market response, handles fractional payouts and records the settlement time. Position closes and their logs now commit together. Historical rows stay unchanged.
- Concurrent readers of a tracked exit can book each new fill only once. A stale snapshot cannot clear a replacement order. A failed log insert rolls back the position update.
- Exit reconciliation keeps the original request when receipts disagree. Invalid order IDs, partition or direction mismatches, regressing counts, overfills and inconsistent prices block booking and replacement.
- Journal recovery verifies one-to-one order claims, direction, market, quantity and finality. A confirmed zero-fill cancellation clears the pending flag. Malformed costs and conflicting partial fills stay unresolved.
- A timed-out exit stays blocked when current and archived order lists are empty or disagree. The journal also preserves ambiguous submissions until a matching receipt arrives. See [account checks](docs/STRATEGY_REVIEW.md#account-checks).
- Account-facing edge reports withhold a verdict when they detect unassigned settled buys or unverified forward outcomes. The local Markdown account report uses an owner-only temporary file and refuses to replace unrelated documents and symbolic links.
- Account reads recognize fixed-point dollars and conflicting units. Cash sizing reserves an estimated fee. The agent rejects unsupported limits. Journal reconciliation checks for damaged or concurrently changed records and retains acknowledgement details on a logging error. Settlement summaries preserve fractional revenue and exclude nonbinary results from win rates.
- Ambiguous LLM percentages, incomplete position and order reads, missing order identifiers, partial halt exits, declining policy evidence and unwritable AI budget files now trigger additional checks. The full MCP server and CLI can pass a method tag to the policy gate.
- Structured prompts omit the account balance. Uncertain or weakly relevant news has less influence on the summary. The stop calculator retains explicit zero volatility and time inputs. New strategy logs request owner-only permissions.
- `brief` preserves fractional positions, reads resting orders across pages and returns null for unavailable balances. The whole-contract close helper rounds down. A conflicting order identity needs reconciliation. Unreadable or impossible fill counts remain unknown.
- The trading MCP server requires actual booleans for confirmation and policy override. Guarded orders refuse ambiguous dry-run flags and invalid cap fractions. Use the review-only server for human execution.

## [3.4.2] - 2026-12-12

### Changed
- The README has no Deploy to Render button any more (`render.yaml` stays), and the note under the top buttons is one line.

## [3.4.1] - 2026-12-12

### Changed
- The deploy buttons and an "Open a Kalshi account" button sit at the top of the README, with a note under them that says which ones pay the author. The Kalshi links that open a sign-up are referral links, and `setup` prints the same link with the same disclosure.

## [3.4.0] - 2026-12-12

### Fixed
- Ed25519 API keys work. Kalshi creates that type by default, and the REST and WebSocket clients signed with RSA-PSS only, so every request from a default key failed with "Failed to sign request". Checked against Kalshi's published signing scheme and with unit tests; not yet with a live Ed25519 key.
- `health` no longer fails for a missing `OPENROUTER_API_KEY`. Only the LLM strategy and `verify` read it.

### Added
- `install.sh`: one line installs the bot into `~/kalshi-ai-trading-bot` with its own Python environment and a `bot` launcher. No git needed. Run on macOS and Ubuntu 24.04; Windows is not covered.
- `setup` command: asks for the Key ID, finds the private key file Kalshi downloaded, copies it next to the bot, writes `.env` and makes one read-only call. It writes an absolute key path, so the bot runs from any folder.

## [3.3.1] - 2026-12-12

### Fixed
- The `Dockerfile` no longer has a `VOLUME` line. Railway refused to build it.

### Added
- A Deploy on Railway button. It carries a referral code, and the README says so.
- A Kalshi sign-up referral link in the quick start, disclosed in the same line.

## [3.3.0] - 2026-12-12

### Added
- `Dockerfile` and `deploy/docker/start.sh`: a container that runs one governed cycle a day. It is a dry run unless `KALSHI_DAILY_MODE=live`, and with no `KALSHI_API_KEY` it runs the demo and exits.
- `render.yaml` and a Deploy to Render button: a background worker in your own Render account.
- `KALSHI_PRIVATE_KEY`: the REST and WebSocket clients read the key text from this variable when there is no key file. A file at `KALSHI_PRIVATE_KEY_PATH` still wins.

## [3.2.0] - 2026-12-12

### Added
- `cli.py demo`: two bots on generated markets, behind the real risk governor and order guards. Needs no keys and places no orders.
- `cli.py backtest --strategy FILE`: replay a `decide(market)` function through the daily snapshots under `data/corpus/`. Settlement results are fetched from Kalshi once and cached in `data/corpus/outcomes.jsonl`. A damaged snapshot file is skipped and reported.
- `kalshi_toolbox/sim/`: `SimExchange` (an in-memory stand-in for `KalshiClient`) and `replay`.
- `kalshi_toolbox/data/outcomes.py`: settlement results from `/markets` and `/historical/markets`.
- `examples/07_backtest_strategy.py`: a zero-edge baseline strategy file.

## [3.1.0] - 2026-12-12

### Added
- `examples/06_custom_bot.py`: a complete custom bot in one file (loop, governor check, a `decide` rule to replace, guarded orders; dry run unless `--live`).

### Changed
- The README leads with the bot again: run a shipped strategy first, then build your own on the toolbox.

## [3.0.1] - 2026-12-12

### Fixed
- The risk governor has one pair of limits. `RiskGovernor()` now reads `max_daily_loss_pct` (5%) and `max_drawdown` (15%, was 20%) from settings, so the CLI, the MCP tools and `KalshiClient.place_order` agree. Before, the CLI and MCP checks used 10% and 15% while `place_order` used 5% and 20%; the effective limits (5% and 15%) are unchanged.

## [3.0.0] - 2026-12-12

The repo is now a toolbox. This release breaks imports and removes commands.

### Changed
- The package is `kalshi_toolbox` (was `src`). Update imports: `from src.clients...` becomes `from kalshi_toolbox.clients...`. Common entry points import from the root: `from kalshi_toolbox import KalshiClient, RiskGovernor, place_guarded_order`.
- The CLI lives in `kalshi_toolbox/cli.py`. `python cli.py ...` still works from a checkout; `kalshi-bot ...` works after install.
- The example bot runner is `kalshi_toolbox/bot.py` (`TradingBot`), the paper runner is `python -m kalshi_toolbox.paper.runner`, the market scan is `kalshi_toolbox/data/scan.py` and the corpus capture is `python -m kalshi_toolbox.data.corpus`.
- `cli.py report` writes a private report to `data/runtime/report.md`. It no longer writes a page into `docs/`.
- The category scorer ships with no starting rows, so a new database scores only the trades you record. An existing `trading_system.db` keeps the rows it already has; delete them from `category_scores` if you want a clean start.
- `KalshiWebSocket` reads the private key path from `KALSHI_PRIVATE_KEY_PATH`, as the REST client does.

### Added
- `kalshi_toolbox/utils/fees.py`: `taker_fee(count, price, rate)`, rounded up once per order.
- `KalshiClient.get_events(...)` for paging through events with nested markets.
- `examples/`: five runnable scripts (read markets, account brief, guarded order, WebSocket stream, paper strategy skeleton).

### Removed
- `cli.py run --beast`, `cli.py dashboard`, `cli.py backtest` (a placeholder) and `cli.py verify --jev`.
- The Streamlit and terminal dashboards, the LLM performance analyzers and their scripts.
- `experimental/` (multi-agent scaffolding and the quick-flip strategy).
- Market-specific research scripts and their data (`scripts/aaa_*`, `ornn_*`, `orshare_*`, `weather_*`, `jev_*`, `scalp_*`) and the matching docs.
- Published account results and status pages under `docs/`.

## [2.0.1] - 2026-06-12

### Fixed
- `pytest` is safe by default: tests that reach the real Kalshi API are marked `live` and skipped unless `RUN_LIVE_TESTS=1` is set.
- `pip install -e .` works (the build backend is `setuptools.build_meta`).
- Live orders are skipped if the account balance can't be read or doesn't cover the order.

## Before 2.0.1

No tagged releases. During 2026 the risk governor and its manual halt file, guarded order placement, the decision journal, settlement reconcile, edge measurement, the Edge Policy, the MCP server and the WebSocket client were added, and the code moved to Kalshi API v2 fields (`*_dollars`, `*_fp`) and the v2 order payload.

# Changelog

This project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Before you update from 3.4.2, read [Find existing records before upgrading](docs/ENTRY_RECEIPTS.md#find-existing-records-before-upgrading). The journal, policy and settlement files have a new default folder.

### Added
- `python3 -SB -m kalshi_toolbox.paper --demo`: an offline paper runner on the standard library. It compares two rules, holds out later events, delays settlements, freezes fills before close and scores them later. See [PAPER_STUDY.md](docs/PAPER_STUDY.md).
- `python -m kalshi_toolbox.paper.capture`: saves public order books or confirmed settlements for the paper runner, with no account.
- `backtest --demo` and `backtest --compare FILE`: run one or two strategy files on fictional markets or on your snapshots.
- `trade --require-flat`, `--min-net-edge-cents` and `--method`, with the same options on the Python helper and the MCP tool.
- `policy --demo` works from an installed package and shows three example decisions.
- Examples 08 (compare strategies), 09 (forward check) and 10 (settlement delay), and the source of the strategy builder site in `web/`.
- CI runs the suite on Python 3.12 and 3.13, the web tests and the TypeScript check.

### Changed
- The decision journal, policy, settlements, learnings, report and daily snapshots are stored beside the risk governor (`data/runtime`, or `KALSHI_RUNTIME_DIR`). If records exist in a second folder, orders stop with `runtime_conflict`. No file is moved for you.
- `run`, `daily`, `trade`, `close` and `close-all` refuse abbreviated flags such as `--liv`.
- `place_order` refuses a missing or malformed `client_order_id`, a price that is not a whole cent and a count with more than two decimals. The order and MCP tools refuse confirmations and policy overrides that are not booleans.
- A guarded buy counts estimated fees against the cash and position limits, and refuses a buy that offsets an existing position.
- A daily cycle that the governor has halted runs as a preview and sends no orders.
- `examples/06_custom_bot.py` accepts `--live` only for one market with `--once`.
- Market making is disabled by default with a 0% allocation. It never placed quotes before. The other strategies keep their allocations.
- The strategy allocations, `enable_market_making`, `min_position_size`, `max_volatility` and `max_correlation` take effect when set on `settings.trading`. Module-level settings that nothing read are gone.
- The safe compounder sizes from cash plus positions, so an all-cash account can trade. One run never plans more than the cash available after estimated fees.
- The directional bot skips an entry when the bid is missing or less than 1 cent above the stop-loss. This rules out most entries below about 15 to 20 cents.
- `edge` shows P&L per contract after fees. It says BEATING THE BOOK only when the record is profitable after fees and has less than a 5% chance of being luck at break-even prices.
- Several orders on one market share its P&L and count as one market toward the sample minimums. Sell orders get no win or loss. Saved journal rows stay as they are, and the reports recompute them when the settlement is available.
- `cryptography` 50 or newer and `python-dotenv` 1.2.2 or newer are required. The old pins had published advisories.

### Fixed
- A guarded order is recorded before it is sent, and one with an unknown outcome stays on hold until order evidence settles it. The manual halt file is checked again just before each send.
- Position, order and balance reads stop on an incomplete or malformed page. Fractional holdings are counted.
- Processes that share a working folder share the OpenRouter client's daily budget, and it refuses new calls while an earlier charge is unconfirmed.
- An order that the risk checks or Kalshi definitely refuse no longer blocks later entries, exits or guarded orders. Timeouts and unclear replies stay on hold.
- The position cap applies to a sell that would open a short, after contracts in resting sells are taken off the holding.
- `close-all` gives the reason when a sell was not sent.
- Closed markets no longer fill the bot's shortlist, and the bot no longer buys back a market after it closed a position there.
- The safe compounder no longer counts a rise in the YES bid since the last trade as edge. With the default 3 cent minimum it finds no trades in markets that close more than 72 hours away.
- The bot resumes the day after it reaches the daily AI limit, and it tries again next cycle when another process holds the AI ledger.
- The WebSocket client reconnects when a connection stops answering pings or drops during resubscribe, and replies from Kalshi no longer cause a false order book gap. Snapshot requests name their markets, as Kalshi requires.
- Trades journaled without a category count under their Kalshi series in the Edge Policy. Run `improve` to rebuild a saved policy.
- Void and scalar settlements no longer count as losses in win rates, calibration or forecast scores. Calibration covers estimates below 50%.
- Settlement commands read the full account history and stop on an incomplete download. An order resolved after its market settled no longer adds the P&L twice.
- `best_book` and `verify` keep sub-cent prices.
- News sentiment uses a listed model and working feeds in place of a retired model ID and two dead Reuters feeds. The cost that OpenRouter reports is booked even when the reply is empty. Three retired IDs in the model fallback list are replaced too.
- `setup` and the commands after it use the same `.env` and database after an install outside a checkout, and `setup` removes duplicate key lines from `.env`.
- The MCP server logs to stderr, so stdout carries only protocol messages. Its documented client config no longer depends on the working directory.
- `install.sh` stops at a folder that holds other files.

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

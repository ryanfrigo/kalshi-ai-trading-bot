# Kalshi AI trading bot

[![CI](https://github.com/ryanfrigo/kalshi-ai-trading-bot/actions/workflows/ci.yml/badge.svg)](https://github.com/ryanfrigo/kalshi-ai-trading-bot/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Test an idea on fictional Kalshi markets, measure the cost of getting filled and check what the bot actually earned. Bring your own Python strategy or work with an AI assistant.

**[Try three fictional decisions](docs/start.html)** · [How to open the tour](docs/TOUR.md) · [Install](#install) · [Try the AI lab](docs/AI_LAB.md) · [Review risk](#risk-controls)

On GitHub, open the tour link and select **Download raw file**. Open `start.html` in a browser. It works offline without Python, an account or an API key.

[![Fictional order book showing five price levels and a question about how many contracts could fill](docs/assets/toolbox-tour.png)](docs/start.html)

Pick an answer to see the math. Then separate a manual trade from a bot's record and find the loss hidden by a deposit. **Field guide** lets you save each full exercise or print all three explanations.

<p>
  <a href="https://railway.com/deploy/kalshi-ai-trading-bot?referralCode=l-p_-f&amp;utm_medium=integration&amp;utm_source=template&amp;utm_campaign=generic"><img src="https://railway.com/button.svg" alt="Deploy on Railway" height="36"></a>
  <a href="https://kalshi.com/r/2305673f-4084-4dfe-b20a-c24d8979d4f6?utm_campaign=referral&amp;utm_medium=hub_card"><img src="https://img.shields.io/badge/Open_a_Kalshi_account-28CC95?style=for-the-badge" alt="Open a Kalshi account" height="36"></a>
</p>

<sub>The Railway and Kalshi buttons are referral links.</sub>

## Install

### Try this preview

[Try one change in the order book](docs/PREVIEW.md) or [review the migration notes](docs/PREVIEW.md#coming-from-an-earlier-version) if you already have a trading database or journal.

Use a separate folder so existing settings, keys and trading records stay untouched. The following commands open a fresh checkout of the preview branch and rebuild the [tour](docs/TOUR.md) with Python 3.12 or newer.

```bash
git clone --single-branch --branch review/verified-toolkit https://github.com/ryanfrigo/kalshi-ai-trading-bot.git kalshi-toolbox-preview
cd kalshi-toolbox-preview
python3.12 -B -S cli.py tour
```

Open `data/reports/tour.html`. On Windows use `py -3.12` in place of `python3.12`. To build and test a strategy, continue with the [development install](#from-a-git-checkout) inside that folder.

### Install the default branch

The one-line installer downloads `main`. The tour, installation check and HTML reports on this preview branch require the checkout above.

On a Mac or Linux, paste one line into a terminal:

```bash
curl -fsSL https://raw.githubusercontent.com/ryanfrigo/kalshi-ai-trading-bot/main/install.sh | sh
```

Read the [installer on main](https://github.com/ryanfrigo/kalshi-ai-trading-bot/blob/main/install.sh) before running it. It puts the bot in `~/kalshi-ai-trading-bot` with its own Python environment and writes a `bot` launcher. You don't need Git or an activation step. A machine with no Python 3.12 or 3.13 gets asked before [uv](https://docs.astral.sh/uv/) is installed to fetch one.

Rerunning the installer replaces source files. Back up any local edits, keys and data first. Update a clone, linked worktree or submodule with Git. The [installer in this preview](install.sh) checks for a `.git` file or link, validates the download separately and asks for an explicit yes before starting account setup. See [safe updates and recovery](docs/INSTALL.md).

I ran it on macOS and on Ubuntu 24.04. Windows isn't covered: use WSL, the [Railway button](#run-it-on-a-server) or a [git checkout](#from-a-git-checkout).

Run the default branch's simulation without an account.

```bash
~/kalshi-ai-trading-bot/bot demo --quiet
```

## Explore the preview

### What survives higher costs?

After the [development install](#from-a-git-checkout), run `kalshi-bot demo --quiet --html`. Open `data/reports/demo.html` to [review the two bots](docs/STRATEGY_REVIEW.md).

![Synthetic strategy review showing a profit, a small drawdown, inconclusive forecast improvement and the effect of one cent of extra costs](docs/assets/strategy-review.png)

The screenshot uses generated outcomes. Switch bots, inspect the worst drawdown, then move the cost slider to see how much profit survives. No shipped strategy has a promised return.

<details>
<summary>How to interpret these fictional outcomes</summary>

The default example uses a deliberately selected seed and 30 snapshots. The signal model gets a noisy reading of each generated probability. It earns $53.41 on a simulated $1,000, yet its forecast improvement interval includes zero. A profitable month can still leave the question open.

The reckless bot asks to buy 100,000 YES contracts at a time. The guards limit size and halt new buys on 19 days. It still loses $537.67 because existing positions remain at risk. Try `--seed 2` for a very different outcome. Both paths are synthetic.

</details>

### Whose profit is it?

A fictional account earned **$10.28**. How much belongs in the trading journal? Run `kalshi-bot attribution --demo --html` and open `data/reports/investigation.html`. Inspect a manual order, match a missing receipt and see what higher costs would change. The [five-minute case](docs/INVESTIGATION.md) works offline with no keys.

### What if the whole order cannot fill?

Walk a [fictional order book](docs/DEPTH.md) with `kalshi-bot depth --demo --html`. Open `data/reports/book-lab.html`. An ask of 40.15¢ covers just 1.25 contracts. At a 43¢ limit, 6.50 of ten fit across three prices. Move the limit to 45¢ and compare the cost of filling all ten.

Run `kalshi-bot practice --starter my_strategy.py --html` from the development environment. Open `data/reports/practice.html` and switch between ample and displayed size. Change the starter's order size and [repeat the experiment](docs/PRACTICE.md). The markets, sizes and outcomes are fictional.

## What's in the box

| Part | What it does | Where |
|---|---|---|
| REST client | Signed requests, retries, v2 order payloads, pagination for markets, events, positions, fills, orders | `kalshi_toolbox/clients/kalshi_client.py` |
| WebSocket client | Ticker, trade, order book and fill channels with [gap recovery per market](docs/STREAM_RECOVERY.md) | `kalshi_toolbox/clients/kalshi_ws.py` |
| Risk governor | Daily-loss limit, drawdown limit and a manual halt file, checked inside `place_order` | `kalshi_toolbox/risk/risk_governor.py` |
| Guarded orders | Check risk limits and save a pending request before dispatch. Reconcile unclear outcomes before retrying | `kalshi_toolbox/agent/toolbelt.py` |
| Fees and prices | Estimate one-order fees and break-even probability, parse the book and v2 prices | `kalshi_toolbox/utils/fees.py`, `kalshi_toolbox/utils/market_prices.py` |
| Paper trading | Log signals to SQLite, settle them and compare gross P&L with estimated net P&L | `kalshi_toolbox/paper/` |
| Portfolio review | [Replay actual fills against signed holdings](docs/ACTIVITY.md) or check a cash and marks CSV offline | `kalshi_toolbox/agent/equity.py`, `kalshi_toolbox/agent/activity.py` |
| Edge measurement | Brier score, log loss, edge against the book, calibration, forward-only split | `kalshi_toolbox/agent/edge.py` |
| Edge Policy | Turns your settled trades into a pre-trade gate | `kalshi_toolbox/agent/policy.py` |
| Market scan and corpus | Capture active markets from public event pages and check saved files offline | [Capture guide](docs/CORPUS.md) |
| Simulated exchange and replay | Run a `decide` function through generated or captured snapshots, behind the same guards as live orders | `kalshi_toolbox/sim/` |
| Practice MCP server | [Ask an AI assistant about four fictional examples](docs/AI_LAB.md) without an exchange client | `kalshi_toolbox/lab_server.py` |
| Review MCP server | Two tools for payoff arithmetic and account review codes, with no order tools | `kalshi_toolbox/review_server.py` |
| Trading MCP server | 11 tools including two capable of sending orders | `kalshi_toolbox/mcp_server.py` |
| Agent skill | A written trading process for Claude Code | `.claude/skills/kalshi-trade/` |
| Example strategies | LLM directional, NO-side rules, experimental market-making code | `kalshi_toolbox/strategies/`, `kalshi_toolbox/bot.py` |

The offline test suite needs no credentials. See [Development](#development) for the test command.

## Connect your Kalshi account

```bash
~/kalshi-ai-trading-bot/bot setup
```

`setup` asks 3 questions. It tells you where to create an API key on Kalshi, takes the Key ID, finds the private key file Kalshi just downloaded (or you drag it into the terminal), and offers to store an OpenRouter key, which only the LLM strategy and `verify` need. It copies the key next to the bot, writes `.env`, and makes one read-only call to check the pair works. It places no orders.

No Kalshi account yet? [This is my referral link](https://kalshi.com/r/2305673f-4084-4dfe-b20a-c24d8979d4f6?utm_campaign=referral&utm_medium=hub_card). Kalshi may pay me a referral bonus if you sign up through it; go to kalshi.com directly if you'd rather it didn't.

Kalshi creates Ed25519 keys by default and the bot signs with either type. Before v3.4.0 it signed with RSA only, so a default key failed on every request; I checked the Ed25519 path against Kalshi's published scheme and with unit tests, not yet with a live Ed25519 key.

Then run the bot. Nothing here places an order:

```bash
~/kalshi-ai-trading-bot/bot run --safe-compounder    # NO-side maths-only strategy, dry run
~/kalshi-ai-trading-bot/bot run                      # LLM directional strategy, paper mode
~/kalshi-ai-trading-bot/bot checkup                  # read-only review flags, no balances or tickers
~/kalshi-ai-trading-bot/bot status                   # your balance and positions
~/kalshi-ai-trading-bot/bot health                   # checks keys, API connection and the local database
```

### From a git checkout

Start in the [preview checkout](#try-this-preview). On macOS or Linux, create a virtual environment and install the toolbox with its development dependencies.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,mcp]"
python cli.py self-test
python cli.py demo --quiet --html
```

In the activated environment, `python cli.py ...` and `kalshi-bot ...` use this checkout. Keep the preview offline while evaluating the tools.

## Build your own bot

Start from [`examples/06_custom_bot.py`](examples/06_custom_bot.py). It is a whole bot: a loop, a governor check each cycle, one `decide` function, and guarded orders.

```bash
python examples/06_custom_bot.py SOME-TICKER=0.10 --once    # one cycle, dry run
python examples/06_custom_bot.py SOME-TICKER=0.10 --live    # real orders, every 300 seconds
```

`decide` gets a ticker, the live book and your probability, and returns an order or `None`:

```python
def decide(ticker, book, my_prob_yes):
    edge = (1 - my_prob_yes) - book["no_ask"] - taker_fee(COUNT, book["no_ask"]) / COUNT
    if edge >= MIN_EDGE:
        return {"side": "no", "price": book["no_ask"], "est_prob": 1 - my_prob_yes,
                "rationale": f"net edge {edge:+.3f}"}
    return None
```

Replace that function with your model. The rest of the file already handles the parts that lose money when you forget them: the kill switch, position caps, fees, and a journal entry for every live order so `cli.py edge` can score you later.

Test a new rule on unseen dates, then log it on paper with [`examples/05_paper_strategy.py`](examples/05_paper_strategy.py). Compare its proposed price with the actual executable size and total costs. [The review checklist](docs/STRATEGY_REVIEW.md) covers the evidence to collect before considering real money.

## Use it from Python

```python
import asyncio
from kalshi_toolbox import KalshiClient, best_book, place_guarded_order, taker_fee

async def main():
    client = KalshiClient()
    try:
        book = best_book(await client.get_orderbook("SOME-TICKER", depth=10), ticker="SOME-TICKER")
        print(book["yes_ask"], book["no_ask"])
        print(taker_fee(count=10, price=0.65))     # 0.16: dollars for the whole order

        result = await place_guarded_order(
            client, ticker="SOME-TICKER", side="no", count=10, price=0.65,
            est_prob=0.70, dry=True,               # dry=False sends the order
        )
        print(result)
    finally:
        await client.close()

asyncio.run(main())
```

Seven runnable scripts live in [`examples/`](examples/):

| Script | Shows |
|---|---|
| `01_read_markets.py` | Events, one market, its live book |
| `02_account_brief.py` | Balance, positions, governor state |
| `03_guarded_order.py` | One gated limit order; dry run unless `--live` |
| `04_stream_ticker.py` | Live ticker and trade messages over WebSocket |
| `05_paper_strategy.py` | A strategy skeleton: your probability against the book, net of fees, logged on paper |
| `06_custom_bot.py` | A complete custom bot: loop, governor check, your `decide` rule, guarded orders |
| `07_backtest_strategy.py` | A strategy file for `cli.py backtest`: the follow-the-book baseline |

## Use it from the command line

`python cli.py <command>` from a checkout, or `kalshi-bot <command>` after install. Every command that can place an order is a dry run until you pass `--live`.

| Command | What it does |
|---|---|
| `tour` | [Three fictional decisions](docs/TOUR.md) with downloadable offline exercises. Run `python cli.py tour` |
| `self-test` | Check the local installation and bundled examples without keys. Use `--json` for a short diagnostic |
| `setup` | Configure local keys and test account access with a read-only request |
| `health` | Check keys, API connection, database |
| `checkup` | Read account and local risk state. Use [`--database COPY --explain`](docs/EXIT_RECEIPTS.md#check-a-database-copy-offline) to diagnose local receipts offline. Both forms omit balances, tickers and IDs. |
| `attribution` | [Check shared-account fills by order ID](docs/STRATEGY_REVIEW.md#review-a-shared-account). Try `python cli.py attribution --demo --html` offline |
| `quote` | Estimate break-even probability and payoff after fees and extra costs, offline |
| `depth` | [Explore partial fills and fee rounding](docs/DEPTH.md) offline with `python cli.py depth --demo --html` |
| `equity` | [Check aggregate cash flows](docs/STRATEGY_REVIEW.md#reconcile-a-portfolio-offline) or [find a loss hidden by transfers](docs/ACTIVITY.md). Try `python cli.py equity --demo-ledger --html` without keys |
| `status`, `brief` | Balance and positions; `brief` adds the governor verdict as JSON |
| `trade`, `close` | One guarded order, or one guarded exit |
| `close-all` | [Preview account-wide exits](docs/EXIT_RECEIPTS.md#account-wide-command). Includes manual positions. Avoid on mixed accounts |
| `settle`, `fills` | Pull recent primary-subaccount settlements and reconcile journal entries against terminal order evidence |
| `edge` | Score your settled, journaled trades against the book |
| `learnings`, `policy`, `improve` | Derive and apply the Edge Policy from your record |
| `verify` | Research-then-skeptic check on one candidate (uses an LLM) |
| `report` | Write a private markdown report to `data/runtime/report.md` |
| `scores`, `history` | Category scores and private local trade rows. [Check the right file](docs/STRATEGY_REVIEW.md#find-the-local-trade-history) with `history --check`. |
| `run`, `daily` | Run a shipped bot in a loop, or once for a scheduler |
| `demo` | Compare two bots on generated markets. Add `--html` for the interactive report |
| `practice` | Run one set of fictional decisions twice. Try `python cli.py practice --html` without credentials or saved data |
| `costs` | [Explain a model cost mismatch](docs/AI_COSTS.md) with `python cli.py costs --demo`. Private checks omit amounts by default |
| `corpus-check` | Check snapshot dates, prices, coverage and event links offline. Try `python cli.py corpus-check --demo` |
| `backtest` | Replay a strategy file through your captured snapshots. Add `--no-fetch --html` for local review |

`python cli.py demo` and `python cli.py policy --demo` work on a fresh clone with no keys.

## Use it from an agent

**Start with the [AI lab](docs/AI_LAB.md).** After the preview install, run `kalshi-lab-mcp --check`. The four practice tools cover order depth, payoff, shared accounts and cash flows. Try matching a missing receipt and ask the assistant why the journal sample changes sign. The lab uses fictional examples and accepts no account, file or order inputs.

For a read-only check of a configured account, connect **only** `kalshi-review-mcp`. It offers `quote` and `checkup`. The separate `kalshi-mcp` server can trade and can expose private account information to the client. A model can supply `confirm=true` itself. Choose the server deliberately using the [MCP setup guide](docs/MCP.md).

`.claude/skills/kalshi-trade/SKILL.md` is a step-by-step process an agent can follow: assess, scan, research, decide, execute, journal, measure.

## Risk controls

The governor reads total equity (cash plus position value) from Kalshi and compares it with a stored start-of-day value and a stored peak. New buys are refused once equity is down `max_daily_loss_pct` (5% by default) on the day or `max_drawdown` (15%) from the peak. Both live in `kalshi_toolbox/config/settings.py`. Unreadable limits require review. Deposits and withdrawals can affect both comparisons. Check cash flows independently. Dry-run previews can change before execution.

The governor, halt file, journal, settlement log, learnings, policy and private account report share one runtime directory. It defaults to `data/runtime/` in an editable checkout. For a package install, set `KALSHI_RUNTIME_DIR` to an absolute, persistent directory you control. **Upgrading from an older version?** Check for separate journals and policies from other working directories before starting anything. No files are migrated automatically.

To block new orders through this client from the checkout root, create the manual halt file in the active runtime directory.

```bash
runtime="${KALSHI_RUNTIME_DIR:-$PWD/data/runtime}"
mkdir -p "$runtime" && touch "$runtime/TRADING_HALTED"
```

The manual halt blocks new buys and sells through this client. It leaves resting orders and existing positions in place. A halt caused solely by loss limits allows a verified reduce-only immediate-or-cancel exit. Check how many contracts actually filled. Removing a manual halt should be a deliberate operator decision.

The guarded single-position `close` helper always requests a price-limited reduce-only immediate-or-cancel sale. [Read the execution status](docs/MCP.md#how-to-read-a-close) before assuming a position changed. A shared account balance cannot show who owns the inventory.

The client rechecks the halt flag and the governor's saved baseline after signing, immediately before starting the order request. A changed file or runtime can stop a pending submission. An order already sent may still execute. Check the exchange before considering another request.

`place_guarded_order` starts with a 10% per-market cap and accepts tighter limits. It counts held and resting commitments. The default AI run sets a maximum of 3% and preserves a tighter local limit. The example strategies use [different execution paths](docs/STRATEGY_REVIEW.md#which-controls-apply). A per-market limit cannot measure combined risk across related contracts.

Orders in the Kalshi app or another client can change exposure independently. Run `python cli.py checkup` to review the configured account locally. Confirm actual fills and fees with the exchange. Treat a missing order ID, interrupted submission or failed journal write as a reason to reconcile before retrying.

## Measure your own edge

If you also use the app, [review order sources](docs/STRATEGY_REVIEW.md#review-a-shared-account) first. Check the [settlement matching rules](docs/STRATEGY_REVIEW.md#when-a-settlement-can-be-linked) before interpreting journal P&L. A manual purchase or exit can change the market’s net settlement. Keep the whole account in risk checks and verify strategy results separately.

Try `kalshi-bot settle --demo` without keys. To check a copy of an older settlement log, use [the offline file check](docs/STRATEGY_REVIEW.md#check-an-older-settlement-file-offline). Running `settle` with no options reads your account, writes new records and displays private information.

Journal a probability with each order (`--est-prob`, or `est_prob=`). After markets settle:

```bash
python cli.py settle     # pull settlements for your account
python cli.py fills --dry  # preview possible voids and partial fills
python cli.py edge       # Brier, log loss, edge against the book, calibration
python cli.py improve --dry  # compare proposed policy changes without writing
```

`edge` counts only trades that settled after you placed them, and it gives no verdict on fewer than 10 of those. A group with fewer than 5 settled trades gets no Edge Policy rule. Small samples say little, so the tools say little.

## Backtest a strategy

The backtester replays your own captures. Try the [fictional feed check](docs/CORPUS.md) first, then save a daily snapshot from open public events. This command excludes multivariate events.

```bash
kalshi-bot corpus-check --demo          # offline, no keys or files
python -m kalshi_toolbox.data.corpus    # public GETs, saves a private daily snapshot
kalshi-bot corpus-check                 # inspect your local files before replay
```

A strategy is a Python file with one function. It gets one snapshot row and returns an order or `None`:

```python
def decide(market):      # keys: ticker, cat, yes_ask, yes_bid, no_ask, no_bid, vol24, oi, close, ts
    if market["no_ask"] and market["no_ask"] < 0.50:
        return {"side": "no", "est_prob": 0.55}     # est_prob: your probability that this side wins
    return None
```

```bash
python cli.py backtest --strategy examples/07_backtest_strategy.py --no-fetch --html
python cli.py backtest --strategy examples/07_backtest_strategy.py --no-fetch --require-depth --html data/reports/depth.html
python cli.py backtest --strategy my_strategy.py --start 20261101 --cash 500 --json
```

Each order goes through `place_guarded_order` and a real `RiskGovernor` against a simulated exchange, so a backtest stops buying on the same limits as a live bot: the day opens on the last close, and an overnight fall counts against the daily-loss limit. Settlement results come from Kalshi once per market and are cached in `data/corpus/outcomes.jsonl`; `--no-fetch` uses the cache only. The report gives fills, settled P&L, fees, drawdown, and your Brier score against the entry price.

The CLI freezes one decision per unique ticker in each snapshot, in chronological order, before fetching additional outcomes. Only load strategy files you trust. They run as Python code with your permissions. A strategy must use only information available at that moment.

The default simulation assumes sufficient size at the ask, estimated general taker fees and at most 20 fills per snapshot. Compare with `--require-depth` to limit orders to the displayed whole contracts. Older price-only files can yield zero supported fills. Neither mode models queue priority or delay.

The report flags gaps and unresolved positions. It compares closed P&L with and without the strongest event and entry day when the data allow. It shows how the forecast comparison changes when each parent event gets one vote. The uncertainty interval needs 30 paired binary outcomes across 10 groups linked by event or UTC entry day. [Read the methodology and limitations](docs/STRATEGY_REVIEW.md) before comparing strategies.

## The bots that ship

```bash
python cli.py run                      # LLM directional, paper mode
python cli.py run --safe-compounder    # NO-side maths-only, dry run
python cli.py run --live               # real orders: read the risk section first
python cli.py daily                    # one governed cycle, for cron or launchd
```

The LLM strategy can incur provider charges even in paper mode. Model fallbacks and separate news analysis can add requests. The directional strategy keeps one [entry preview](docs/STRATEGY_REVIEW.md#directional-previews) per market. It assumes no fill and records no profit. To inspect signals from the separate paper ledger, use `python -m kalshi_toolbox.paper.runner --stats`.

**Bring your own model.** The [standalone paper runner](docs/PAPER_SIGNALS.md) checks one decision from a local JSON file against two public quotes. It requires no exchange key. It keeps its own ledger, skips external news and contacts a model only with the explicit `--allow-provider` option. Run `python -m kalshi_toolbox.paper.runner` for help.

These are starting points. I make no claim about their returns, and a paper result says nothing certain about live fills.

## Run it on a server

The repo has a `Dockerfile`. The container runs one governed cycle a day (a price snapshot for the backtester, then `cli.py daily`) and places no orders unless you set `KALSHI_DAILY_MODE=live`.

```bash
docker build -t kalshi-bot .
docker run --rm kalshi-bot                                  # no keys: runs the demo and exits
docker run -d --name kalshi-bot -v kalshi-data:/app/data \
  -e KALSHI_API_KEY=your-key-id \
  -e KALSHI_PRIVATE_KEY="$(cat kalshi_private_key.pem)" \
  kalshi-bot                                                # dry run, once a day
```

A container host can't hand the bot a key file, so the clients also read the key text from `KALSHI_PRIVATE_KEY`. A file at `KALSHI_PRIVATE_KEY_PATH` still wins when it exists. `BOT_INTERVAL_SECONDS` changes the cycle (default 86400). Mount a volume at `/app/data`: the governor's peak and day-start equity live there, and a container that forgets them forgets its drawdown.

[![Deploy on Railway](https://railway.com/button.svg)](https://railway.com/deploy/kalshi-ai-trading-bot?referralCode=l-p_-f&utm_medium=integration&utm_source=template&utm_campaign=generic)

The button builds this repo's `Dockerfile` in your own Railway account, with a volume at `/app/data`, and asks you for the two secrets; they go to Railway and nowhere else. Leave the secrets empty and the first deploy runs the demo, so you can read the logs before you add a key. Railway bills you, not me. The button carries my referral code, and Railway pays me a share of what a deploy from it spends. I don't run a hosted version and won't: a hosted bot would have to hold your Kalshi keys.

The image also runs on Fly.io or any host that builds a Dockerfile; set the same variables. For Render there is a `render.yaml` in the repo.

## Project layout

```
kalshi_toolbox/
  clients/      Kalshi REST + WebSocket, OpenRouter
  risk/         risk governor
  agent/        guarded orders, journal, settlements, edge, policy, verify, report
  data/         market scan, corpus capture, settlement outcomes, account snapshots
  sim/          simulated exchange, replay engine, demo data
  paper/        paper-trading tracker and runner
  strategies/   example strategies
  jobs/         ingest, decide, execute, track (used by the example bot)
  utils/        fees, prices, sizing, database, logging
  cli.py        command-line interface
  mcp_server.py MCP server
  review_server.py  review-only MCP server
  lab_server.py     fictional exercises over MCP
examples/       runnable scripts
scripts/        account utilities (positions, sync, risk report, exit preview)
deploy/         launchd job, container entry script
tests/          the suite
```

## Development

```bash
python -m pytest -q -m "not live"
```

Use a clean checkout without keys or account data. Some tests marked `live` can place real orders. The command above excludes them. Read [test safety](SECURITY.md#test-suite-safety) and [contributor setup](CONTRIBUTING.md) before changing exchange code.

## Troubleshooting

Start with `kalshi-bot self-test` or `python cli.py self-test`. It checks Python, required module discovery, the bundled HTML templates, a fictional quote, partial fills and a SQLite rollback in memory. It skips credentials, account state and the network. A pass says nothing about your account or live readiness. If the command is missing, check that you installed the branch you are reading.

For installation questions, run `self-test --json` with the same launcher. Review this short summary before sharing it. [Contributor diagnostics](CONTRIBUTING.md#bugs-and-questions) explains failure codes and safe reports. Keep health output, logs, screenshots and account details private.

For account issues, `python cli.py health` reads your configuration, contacts Kalshi and checks the database. A 401 can mean a mismatched key pair or the wrong environment.

`get_markets` also returns multi-leg combo tickers (`KXMVE...`). To list single markets, page through `get_events(with_nested_markets=True)`.

`best_book` preserves sub-cent prices from the [fixed-point book](https://docs.kalshi.com/api-reference/market/get-market-orderbook). It requires both bid arrays in ascending price order. Each price and positive quantity must be a fixed-point string. An empty side supplies no opposite ask, even on a successful request. A missing side, mixed formats, duplicate levels, locked or crossed book or contradictory ticker raises `ValueError`. The optional `ticker` checks any supplied identifiers. An anonymous response cannot prove market identity. Depth counts price levels. Verify size, market status and freshness separately. The guarded order example still requires whole-cent limits.

## Disclaimer

This is software, not financial advice. Trading event contracts can lose all the money you put in. You run this on your own account, with your own keys, at your own risk; nothing here promises a profit.

## License

MIT. See [LICENSE](LICENSE).

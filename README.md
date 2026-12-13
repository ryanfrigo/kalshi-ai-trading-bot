# Kalshi AI trading bot

[![CI](https://github.com/ryanfrigo/kalshi-ai-trading-bot/actions/workflows/ci.yml/badge.svg)](https://github.com/ryanfrigo/kalshi-ai-trading-bot/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A trading bot for [Kalshi](https://kalshi.com/r/2305673f-4084-4dfe-b20a-c24d8979d4f6?utm_campaign=referral&utm_medium=hub_card) that runs out of the box, and the tools to build your own.

<p>
  <a href="https://railway.com/deploy/kalshi-ai-trading-bot?referralCode=l-p_-f&amp;utm_medium=integration&amp;utm_source=template&amp;utm_campaign=generic"><img src="https://railway.com/button.svg" alt="Deploy on Railway" height="36"></a>
  <a href="https://render.com/deploy?repo=https://github.com/ryanfrigo/kalshi-ai-trading-bot"><img src="https://render.com/images/deploy-to-render-button.svg" alt="Deploy to Render" height="36"></a>
  <a href="https://kalshi.com/r/2305673f-4084-4dfe-b20a-c24d8979d4f6?utm_campaign=referral&amp;utm_medium=hub_card"><img src="https://img.shields.io/badge/Open_a_Kalshi_account-28CC95?style=for-the-badge" alt="Open a Kalshi account" height="36"></a>
</p>

<sub>Two of these pay me. The Railway button carries my referral code, and Railway pays me a share of what a deploy from it spends. Every Kalshi link on this page that opens a sign-up is my referral link, and Kalshi may pay me a referral bonus if you join through it; go to kalshi.com directly if you'd rather it didn't. The Render button pays me nothing. More on the deploy buttons [below](#run-it-on-a-server).</sub>

The bot ships with 2 run modes, an LLM directional strategy and a maths-only NO-side strategy, and both start in paper or dry-run mode. Underneath it is a toolbox: an async API client, a WebSocket stream, a risk governor with a kill switch, guarded order placement, paper trading, edge measurement, a CLI and an MCP server. A custom bot is one file on top of those parts; [`examples/06_custom_bot.py`](examples/06_custom_bot.py) is 105 lines.

I don't claim any shipped strategy makes money. Run them to see a full bot work, then put your own rule in.

## Install

On a Mac or Linux, paste one line into a terminal:

```bash
curl -fsSL https://raw.githubusercontent.com/ryanfrigo/kalshi-ai-trading-bot/main/install.sh | sh
```

It puts the bot in `~/kalshi-ai-trading-bot` with its own Python environment and writes a `bot` launcher; you don't need git, and there is no environment to activate. A machine with no Python 3.12 or 3.13 gets asked before [uv](https://docs.astral.sh/uv/) is installed to fetch one. Run the same line again to update (your keys and data stay). [`install.sh`](install.sh) is 132 lines; read it first if you don't pipe scripts into a shell.

I ran it on macOS and on Ubuntu 24.04. Windows isn't covered: use WSL, the [Railway button](#run-it-on-a-server) or a [git checkout](#from-a-git-checkout).

Then see it work, with no account:

```bash
~/kalshi-ai-trading-bot/bot demo
```

`demo` replays two bots through 30 days of generated markets (none of it is Kalshi data) against a simulated exchange. Every order passes the real risk governor and order guards. The first bot has a model that is better than the price and ends up $53.41 ahead on $1,000. The second buys YES on everything at 100,000 contracts an order: the guards cut each order to 10% of equity and block new buys on 19 of the 30 days, and it still loses $537.67, because the governor stops new buying and does not sell what a bot already holds.

Seed 6 is the default because it shows both halves. Across seeds 1 to 40 the good bot made money in 31 runs and the reckless one lost in 28; try `--seed 2` to watch the reckless bot get lucky.

## What's in the box

| Part | What it does | Where |
|---|---|---|
| REST client | Signed requests, retries, v2 order payloads, pagination for markets, events, positions, fills, orders | `kalshi_toolbox/clients/kalshi_client.py` |
| WebSocket client | Ticker, trade, order book and fill channels; reconnects; order book gap recovery | `kalshi_toolbox/clients/kalshi_ws.py` |
| Risk governor | Daily-loss limit, drawdown limit and a manual halt file, checked inside `place_order` | `kalshi_toolbox/risk/risk_governor.py` |
| Guarded orders | One call that runs governor, Edge Policy, price sanity and position/cash caps, then journals the order | `kalshi_toolbox/agent/toolbelt.py` |
| Fees and prices | Order-level fee maths, book parsing, v2 price fields | `kalshi_toolbox/utils/fees.py`, `utils/market_prices.py` |
| Paper trading | Log signals to SQLite, settle them against real outcomes | `kalshi_toolbox/paper/` |
| Edge measurement | Brier score, log loss, edge against the book, calibration, forward-only split | `kalshi_toolbox/agent/edge.py` |
| Edge Policy | Turns your settled trades into a pre-trade gate | `kalshi_toolbox/agent/policy.py` |
| Market scan and corpus | Walk every open market; save a daily price snapshot for backtests | `kalshi_toolbox/data/scan.py`, `data/corpus.py` |
| Simulated exchange and replay | Run a `decide` function through generated or captured snapshots, behind the same guards as live orders | `kalshi_toolbox/sim/` |
| MCP server | 11 tools for Claude or any MCP client; the 2 that trade are dry-run until confirmed | `kalshi_toolbox/mcp_server.py` |
| Agent skill | A written trading process for Claude Code | `.claude/skills/kalshi-trade/` |
| Shipped bot | LLM directional, NO-side "safe compounder", market making | `kalshi_toolbox/strategies/`, `kalshi_toolbox/bot.py` |

The test suite has about 3,700 tests and runs in under a minute with no credentials.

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
~/kalshi-ai-trading-bot/bot status                   # your balance and positions
~/kalshi-ai-trading-bot/bot health                   # checks keys, API connection and the local database
```

### From a git checkout

To change the code, clone it instead. The commands are the same with `python cli.py` in place of the launcher:

```bash
git clone https://github.com/ryanfrigo/kalshi-ai-trading-bot.git
cd kalshi-ai-trading-bot
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,mcp]"
python cli.py setup
```

The rest of this page writes commands as `python cli.py ...`; with the installer, type `~/kalshi-ai-trading-bot/bot ...`.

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

Three steps I'd take with a new rule: log it on paper first (`examples/05_paper_strategy.py`), run the bot dry for a few days, then go live at 1 contract.

## Use it from Python

```python
import asyncio
from kalshi_toolbox import KalshiClient, best_book, place_guarded_order, taker_fee

async def main():
    client = KalshiClient()
    try:
        book = best_book(await client.get_orderbook("SOME-TICKER", depth=10))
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
| `health` | Check keys, API connection, database |
| `status`, `brief` | Balance and positions; `brief` adds the governor verdict as JSON |
| `trade`, `close` | One guarded order, or one guarded exit |
| `close-all` | Limit-sell every open position at the best bid |
| `settle`, `fills` | Pull settlements; void journal entries whose orders never filled |
| `edge` | Score your settled, journaled trades against the book |
| `learnings`, `policy`, `improve` | Derive and apply the Edge Policy from your record |
| `verify` | Research-then-skeptic check on one candidate (uses an LLM) |
| `report` | Write a private markdown report to `data/runtime/report.md` |
| `scores`, `history` | Category scores and closed trades from the local database |
| `run`, `daily` | Run a shipped bot in a loop, or once for a scheduler |
| `demo` | Two bots on generated markets; no keys, no orders |
| `backtest` | Replay a strategy file through your captured snapshots |

`python cli.py demo` and `python cli.py policy --demo` work on a fresh clone with no keys.

## Use it from an agent

The MCP server exposes the same tools to Claude Desktop, Claude Code or any other MCP client. It runs on your machine with your key; `trade` and `close` return a preview unless the call passes `confirm=true`, and a confirmed order still goes through the governor and the caps. Setup is in [docs/MCP.md](docs/MCP.md).

`.claude/skills/kalshi-trade/SKILL.md` is a step-by-step process an agent can follow: assess, scan, research, decide, execute, journal, measure.

## Risk controls

The governor reads total equity (cash plus position value) from Kalshi and compares it with a stored start-of-day value and a stored peak. New orders are refused once equity is down `max_daily_loss_pct` (5% by default) on the day or `max_drawdown` (15%) from the peak. Both live in `kalshi_toolbox/config/settings.py`, and every caller reads them from there: `KalshiClient.place_order`, the CLI commands and the MCP tools. A dry run reports the same halt a live order would hit.

The governor keeps its state and looks for the halt file under `data/runtime/` in the checkout. That only holds for a clone installed with `pip install -e .`; if you install the package any other way, set `KALSHI_RUNTIME_DIR` to a folder you control.

To stop everything by hand:

```bash
mkdir -p data/runtime && echo "manual stop" > data/runtime/TRADING_HALTED
```

Delete the file to resume. A halt blocks buys and any sell that could open a short; a sell that only reduces a position is still allowed under a loss-limit halt.

`place_guarded_order` caps one position at 10% of equity. You can pass a smaller cap, never a larger one.

One limit matters here. The governor only sees orders sent through this client. Orders you place in the Kalshi app or from other code are outside it.

## Measure your own edge

Journal a probability with each order (`--est-prob`, or `est_prob=`). After markets settle:

```bash
python cli.py settle     # pull settlements for your account
python cli.py fills      # drop journal entries that never filled
python cli.py edge       # Brier, log loss, edge against the book, calibration
python cli.py improve    # re-derive the Edge Policy from the settled record
```

`edge` counts only trades that settled after you placed them, and it gives no verdict on fewer than 10 of those. A group with fewer than 5 settled trades gets no Edge Policy rule. Small samples say little, so the tools say little.

## Backtest a strategy

The backtester replays your own captured data; the repo ships none. Capture one snapshot of every open market a day (the daily job in `scripts/run_daily.sh` does it):

```bash
python -m kalshi_toolbox.data.corpus     # writes data/corpus/markets_YYYYMMDD.jsonl.gz
```

A strategy is a Python file with one function. It gets one snapshot row and returns an order or `None`:

```python
def decide(market):      # keys: ticker, cat, yes_ask, yes_bid, no_ask, no_bid, vol24, oi, close, ts
    if market["no_ask"] and market["no_ask"] < 0.50:
        return {"side": "no", "est_prob": 0.55}     # est_prob: your probability that this side wins
    return None
```

```bash
python cli.py backtest --strategy examples/07_backtest_strategy.py
python cli.py backtest --strategy my_strategy.py --start 20261101 --cash 500 --json
```

Each order goes through `place_guarded_order` and a real `RiskGovernor` against a simulated exchange, so a backtest stops buying on the same limits as a live bot: the day opens on the last close, and an overnight fall counts against the daily-loss limit. Settlement results come from Kalshi once per market and are cached in `data/corpus/outcomes.jsonl`; `--no-fetch` uses the cache only. The report gives fills, settled P&L, fees, drawdown, and your Brier score against the entry price.

Read the result with these limits in mind. There is one price per market per day, a buy fills in full at that day's ask, nothing rests, and there is no book depth, so real fills will be worse. At most 20 fills are taken a day, in file order. `decide` has to depend only on the row it gets: the backtester calls it more than once per row and out of order, so a function that remembers earlier calls would see the future. Under 30 settled trades the report says the sample is too small. `examples/07_backtest_strategy.py` buys favorites and claims the price is right; it has no edge by construction, and a strategy that can't beat it hasn't found anything.

## The bots that ship

```bash
python cli.py run                      # LLM directional, paper mode
python cli.py run --safe-compounder    # NO-side maths-only, dry run
python cli.py run --live               # real orders: read the risk section first
python cli.py daily                    # one governed cycle, for cron or launchd
```

The LLM strategy makes one OpenRouter call per decision, with a fallback model if the call fails. Paper signals can also be logged without the bot: `python -m kalshi_toolbox.paper.runner --stats`.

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

[![Deploy on Railway](https://railway.com/button.svg)](https://railway.com/deploy/kalshi-ai-trading-bot?referralCode=l-p_-f&utm_medium=integration&utm_source=template&utm_campaign=generic) [![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/ryanfrigo/kalshi-ai-trading-bot)

Either button builds this repo's `Dockerfile` in your own account, with a volume at `/app/data`, and asks you for the two secrets; they go to that host and nowhere else. Leave the secrets empty on Railway and the first deploy runs the demo, so you can read the logs before you add a key. The host bills you, not me. The Railway button carries my referral code, and Railway pays me a share of what a deploy from it spends; the Render button pays me nothing. I don't run a hosted version and won't: a hosted bot would have to hold your Kalshi keys.

The image also runs on Fly.io or any host that builds a Dockerfile; set the same variables.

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
examples/       runnable scripts
scripts/        account utilities (positions, sync, risk report, exit preview)
deploy/         launchd job, container entry script
tests/          the suite
```

## Development

```bash
pytest -q                          # no credentials needed; live tests are skipped
black kalshi_toolbox tests
```

Tests marked `live` talk to the real API and stay skipped unless you set `RUN_LIVE_TESTS=1` and pass `-m live`. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Troubleshooting

A 401 from Kalshi usually means the key ID and the private key file don't match, or the key was made in the demo environment. Run `python cli.py health` first; it names the failing check.

`get_markets` also returns multi-leg combo tickers (`KXMVE...`). To list single markets, page through `get_events(with_nested_markets=True)`.

Snapshot prices on market objects can be stale. Price off the order book (`best_book`) before you act.

## Disclaimer

This is software, not financial advice. Trading event contracts can lose all the money you put in. You run this on your own account, with your own keys, at your own risk; nothing here promises a profit.

## License

MIT. See [LICENSE](LICENSE).

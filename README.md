# Kalshi AI trading bot

[![CI](https://github.com/ryanfrigo/kalshi-ai-trading-bot/actions/workflows/ci.yml/badge.svg)](https://github.com/ryanfrigo/kalshi-ai-trading-bot/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Build a [Kalshi](https://kalshi.com/r/2305673f-4084-4dfe-b20a-c24d8979d4f6?utm_campaign=referral&utm_medium=hub_card) strategy in Python. Compare it with a baseline, inspect fills and fees, then paper trade it. AI is optional.

**[Try the strategy builder](https://kalshi-community.vercel.app/)** · [Compare rules locally](docs/PAPER_STUDY.md) · [Ask a question](https://github.com/ryanfrigo/kalshi-ai-trading-bot/discussions)

<p>
  <a href="https://railway.com/deploy/kalshi-ai-trading-bot?referralCode=l-p_-f&amp;utm_medium=integration&amp;utm_source=template&amp;utm_campaign=generic"><img src="https://railway.com/button.svg" alt="Deploy on Railway" height="36"></a>
  <a href="https://kalshi.com/r/2305673f-4084-4dfe-b20a-c24d8979d4f6?utm_campaign=referral&amp;utm_medium=hub_card"><img src="https://img.shields.io/badge/Open_a_Kalshi_account-28CC95?style=for-the-badge" alt="Open a Kalshi account" height="36"></a>
</p>

<sub>The Railway and Kalshi buttons are referral links.</sub>

**Start without an account.** From a checkout with Python 3.12 or newer, run `python3 -SB -m kalshi_toolbox.paper --demo`. It uses fictional prices and the standard library. No account, model or package install is needed.

To edit a rule in Python, [run the custom bot offline](#build-your-own-bot). The offline examples use invented data and cannot establish profitability.

[![Kalshi strategy builder showing fictional trades before and after fees](docs/assets/strategy-builder.png)](https://kalshi-community.vercel.app/)

## Install

On a Mac or Linux, paste one line into a terminal:

```bash
curl -fsSL https://raw.githubusercontent.com/ryanfrigo/kalshi-ai-trading-bot/main/install.sh | sh
```

It puts the bot in `~/kalshi-ai-trading-bot` with its own Python environment and writes a `bot` launcher; you don't need git, and there is no environment to activate. A machine with no Python 3.12 or 3.13 gets asked before [uv](https://docs.astral.sh/uv/) is installed to fetch one. Run the same line again to update (your keys and data stay). [`install.sh`](install.sh) is 136 lines; read it first if you don't pipe scripts into a shell.

I ran it on macOS and on Ubuntu 24.04. Windows isn't covered: use WSL, the [Railway button](#run-it-on-a-server) or a [git checkout](#from-a-git-checkout).

Then see it work, with no account:

```bash
~/kalshi-ai-trading-bot/bot demo
```

`demo` runs two bots on 30 days of fictional markets with $1,000 each. The first uses a synthetic forecast and gains $53.41. The second requests 100,000 YES contracts on every market and loses $485.69. Each order is capped at 10% of equity including estimated fees. The risk governor blocks new buys on 19 days, but existing positions can still lose money. Try a different seed to see how the result changes.

Seed 6 is the default because it shows both halves. Across seeds 1 to 40 the good bot made money in 31 runs and the reckless one lost in 30; try `--seed 2` to watch the reckless bot get lucky.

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
| Shipped bot | LLM directional, NO-side "safe compounder". Market making is disabled and places no quotes. | `kalshi_toolbox/strategies/`, `kalshi_toolbox/bot.py` |

The [offline test suite](#development) runs without credentials.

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

**Try one rule.** Run these from a checkout with Python 3.12 or 3.13. Both commands work offline without credentials or installed packages.

```bash
python3 -SB -m examples.06_custom_bot --demo 1
python3 -SB -m examples.08_compare_strategies
```

1. Edit `decide` in [the custom bot](examples/06_custom_bot.py). It receives a ticker, both asks and their available sizes, and a YES probability. Return a proposal at an ask or `None`. The example estimates the fee for one contract because an order can fill only in part.
2. Run the first command again. The original rule loses 146¢ on sample 1 after 110¢ in estimated trading fees and 48¢ in forecast costs. Try `--demo 6` as well. The original loses $12.55 there. All six samples are fictional.
3. The second command compares [two decision functions](examples/08_compare_strategies.py) on the last quarter of events. Change the price-only control or the forecast rule. Check how much of the difference depends on one winner. [Use the same function in the daily backtest](docs/STRATEGY_TESTING.md#use-one-function-in-two-replays).

**Preview a current book.** After [setup](#connect-your-kalshi-account), replace the placeholder with a market ticker and your own YES probability.

```bash
python -m examples.06_custom_bot SOME-TICKER=0.52 --once
```

This calls the same custom rule on a current book and checks the configured account. The example skips busy tickers, reported read failures and unsupported quotes. The guard can reduce the size again. Repeated previews reuse the probability you typed.

Real orders can lose money. This example accepts `--live` only with `--once`, one market and no interval. It allows one immediate-or-cancel attempt with a price limit. [Check the receipt](docs/ENTRY_RECEIPTS.md#read-a-python-or-mcp-receipt) before any further action. A preview cannot establish actual fills or ownership. Keep automated execution off on a shared account. In particular, `close-all` can include manual holdings.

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

The [examples](examples/) include ten runnable scripts.

| Script | Shows |
|---|---|
| `01_read_markets.py` | Events, one market, its live book |
| `02_account_brief.py` | Balance, positions, governor state |
| `03_guarded_order.py` | One gated limit order; dry run unless `--live` |
| `04_stream_ticker.py` | Live ticker and trade messages over WebSocket |
| `05_paper_strategy.py` | A strategy skeleton: your probability against the book, net of fees, logged on paper |
| `06_custom_bot.py` | Replay a rule offline, then preview it against a current order book |
| `07_backtest_strategy.py` | A strategy file for `cli.py backtest`: the follow-the-book baseline |
| `08_compare_strategies.py` | Test two rules on later events and at worse prices, offline |
| [`09_forward_check.py`](examples/09_forward_check.py) | [Record decisions before close](docs/PAPER_STUDY.md#record-decisions-before-settlement), then score the same fills without rerunning a strategy or model |
| [`10_settlement_delay.py`](examples/10_settlement_delay.py) | [Test whether delayed payouts block later entries](docs/PAPER_STUDY.md), offline |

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

`edge` counts only trades that settled after you placed them, and it gives no verdict on fewer than 10 distinct markets. Several orders on one market count as one market. A group with fewer than 5 settled markets gets no Edge Policy rule. Small samples say little, so the tools say little.

## Backtest a strategy

Run your rule against 30 days of fictional markets with the project dependencies installed. There is no API call by the simulator in demo mode. A strategy file runs with your Python permissions. Only run code you trust.

```bash
python cli.py backtest --demo --strategy examples/07_backtest_strategy.py
```

Save your own file outside the repository. Compare both rules on the same prices and settlements by adding `--compare /path/to/your_rule.py`. Use `--seed 4` to change both samples together, or `--json` to inspect individual trades. For a [local order book replay](docs/PAPER_STUDY.md), you can also use data-only JSON rules without executing a Python strategy.

For recorded daily data, capture one snapshot per day with permission to use the data. The repository includes no recorded market dataset.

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

The backtester calls each rule once per eligible market observation, oldest snapshot first. It saves proposals before applying positions, the daily cap and the risk governor. Updating settlements reuses those proposals. A rule can still see a future price if your own features include it. Keep outcomes separate. Archive model forecasts at their actual response time.

Settlement requests can send market tickers to Kalshi. Use `--no-fetch` for a local replay with the existing cache. The simulator counts fees and assumes fills at the displayed ask with no depth or queue model. A missing file or gradual market drift can distort the result. If a snapshot cannot be read or a position is still open, the paired difference is withheld. [Read the testing guide](docs/STRATEGY_TESTING.md) for costs and interpretation.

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
examples/       runnable scripts
scripts/        account utilities (positions, sync, risk report, exit preview)
deploy/         launchd job, container entry script
tests/          the suite
```

## Development

```bash
pytest -q                          # no credentials needed; live tests are skipped
black <files you changed>          # leave unrelated reformatting out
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

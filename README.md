# Kalshi AI trading bot

[![CI](https://github.com/ryanfrigo/kalshi-ai-trading-bot/actions/workflows/ci.yml/badge.svg)](https://github.com/ryanfrigo/kalshi-ai-trading-bot/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A trading bot for [Kalshi](https://kalshi.com) that runs out of the box, and the tools to build your own.

The bot ships with 2 run modes, an LLM directional strategy and a maths-only NO-side strategy, and both start in paper or dry-run mode. Underneath it is a toolbox: an async API client, a WebSocket stream, a risk governor with a kill switch, guarded order placement, paper trading, edge measurement, a CLI and an MCP server. A custom bot is one file on top of those parts; [`examples/06_custom_bot.py`](examples/06_custom_bot.py) is 105 lines.

I don't claim any shipped strategy makes money. Run them to see a full bot work, then put your own rule in.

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
| Market scan and corpus | Walk every open market; save a daily price snapshot for later backtests | `kalshi_toolbox/data/scan.py`, `data/corpus.py` |
| MCP server | 11 tools for Claude or any MCP client; the 2 that trade are dry-run until confirmed | `kalshi_toolbox/mcp_server.py` |
| Agent skill | A written trading process for Claude Code | `.claude/skills/kalshi-trade/` |
| Shipped bot | LLM directional, NO-side "safe compounder", market making | `kalshi_toolbox/strategies/`, `kalshi_toolbox/bot.py` |

The test suite has about 3,700 tests and runs in under a minute with no credentials.

## Quick start

```bash
git clone https://github.com/ryanfrigo/kalshi-ai-trading-bot.git
cd kalshi-ai-trading-bot
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,mcp]"

cp env.template .env        # then add KALSHI_API_KEY; save your private key as kalshi_private_key.pem
python cli.py health        # checks keys, API connection and the local database
```

Get the API key and private key from [Kalshi account settings](https://kalshi.com/account/settings). `OPENROUTER_API_KEY` is only needed for the LLM example strategy and `cli.py verify`.

Then run the bot. Nothing here places an order:

```bash
python cli.py run                      # LLM directional strategy, paper mode
python cli.py run --safe-compounder    # NO-side maths-only strategy, dry run
python examples/02_account_brief.py    # your balance, positions and governor state
```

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

Six runnable scripts live in [`examples/`](examples/):

| Script | Shows |
|---|---|
| `01_read_markets.py` | Events, one market, its live book |
| `02_account_brief.py` | Balance, positions, governor state |
| `03_guarded_order.py` | One gated limit order; dry run unless `--live` |
| `04_stream_ticker.py` | Live ticker and trade messages over WebSocket |
| `05_paper_strategy.py` | A strategy skeleton: your probability against the book, net of fees, logged on paper |
| `06_custom_bot.py` | A complete custom bot: loop, governor check, your `decide` rule, guarded orders |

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

`python cli.py policy --demo` works on a fresh clone with no keys.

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

There is no backtester yet. `python -m kalshi_toolbox.data.corpus` saves one price snapshot of every open market per day under `data/corpus/`, which is the data a backtest would need.

## The bots that ship

```bash
python cli.py run                      # LLM directional, paper mode
python cli.py run --safe-compounder    # NO-side maths-only, dry run
python cli.py run --live               # real orders: read the risk section first
python cli.py daily                    # one governed cycle, for cron or launchd
```

The LLM strategy makes one OpenRouter call per decision, with a fallback model if the call fails. Paper signals can also be logged without the bot: `python -m kalshi_toolbox.paper.runner --stats`.

These are starting points. I make no claim about their returns, and a paper result says nothing certain about live fills.

## Project layout

```
kalshi_toolbox/
  clients/      Kalshi REST + WebSocket, OpenRouter
  risk/         risk governor
  agent/        guarded orders, journal, settlements, edge, policy, verify, report
  data/         market scan, corpus capture, account snapshots
  paper/        paper-trading tracker and runner
  strategies/   example strategies
  jobs/         ingest, decide, execute, track (used by the example bot)
  utils/        fees, prices, sizing, database, logging
  cli.py        command-line interface
  mcp_server.py MCP server
examples/       runnable scripts
scripts/        account utilities (positions, sync, risk report, exit preview)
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

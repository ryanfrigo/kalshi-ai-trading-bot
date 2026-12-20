# Kalshi MCP servers

This package offers three local [Model Context Protocol](https://modelcontextprotocol.io) servers. Start with one server in a dedicated workspace. The tools available to your assistant depend on which server you connect.

## Choose the server before connecting

| Server | Useful for | Exchange access |
| --- | --- | --- |
| [`kalshi-lab-mcp`](AI_LAB.md) | Learn with four fictional examples and test an assistant's answers | None |
| [`kalshi-review-mcp`](#review-server) | Calculate a payoff or check for issues on a configured account | Reads and local evidence |
| [`kalshi-mcp`](#trading-server-trust-model) | Inspect markets and operate a trading account | Can submit live orders |

The [AI lab guide](AI_LAB.md) includes a client configuration and expected answers. Running `kalshi-lab-mcp --check` needs no credentials or model. If you see `trade`, `close` or `checkup` in an exercise session, check what else is connected.

## Review server

**For manual execution with account checks, connect only the review server.** It registers exactly two tools. Neither accepts a ticker or a confirmation flag. The model cannot ask this server to place or cancel an order.

| Tool | What the client can see | Connection |
|---|---|---|
| `quote` | Price, quantity, estimated fee, break-even percentage and two binary payoff scenarios | Offline |
| `checkup` | A review boolean and [fixed issue codes](STRATEGY_REVIEW.md#account-checks) | Account GETs and local file reads |

Install the optional SDK with `pip install -e '.[mcp]'`. Use the Python interpreter inside that environment. Point the process at an existing private runtime directory if using an account. The review server has no trading tool registry, independent of any prompt.

```json
{
  "mcpServers": {
    "kalshi-review": {
      "command": "/path/to/checkout/.venv/bin/python",
      "args": ["-m", "kalshi_toolbox.review_server"],
      "cwd": "/path/to/checkout",
      "env": { "KALSHI_RUNTIME_DIR": "/absolute/private/runtime" }
    }
  }
}
```

The console entry point is `kalshi-review-mcp`. Try asking what probability would break even on ten hypothetical contracts at 40 cents with an extra cent of cost. You can use `quote` without any key. A failed account read yields a review code.

Treat tool inputs and replies as visible to your MCP client and potentially its model provider. Keep private trade ideas, keys and raw account reports out of prompts. Use the local CLI for sensitive inputs. Restrict other tools, filesystem access and credentials separately. Review mode applies only to this server.

## Trading server trust model

- **Runs locally, on your own key.** The server is launched on your machine and talks to
  Kalshi using *your* `KALSHI_API_KEY` plus your private-key file, read from the
  environment exactly as the CLI does.
- **Signing is local.** The client sends the key ID, timestamp and signature with authenticated requests. Keep the private signing file outside the model’s accessible directories.
- **The trading server can place orders.** Its two order tools default to preview. They require JSON booleans for `confirm` and `override_policy`. Strings such as `"yes"` and numeric flags are rejected. A JSON `true` can come from a model. Use the separate review server whenever execution belongs to a human.
- **Preview has limits.** Recheck prices, fills, commitments and risk just before acting. A close preview skips the final order client gate. Only the exchange can establish execution.

### How to read a close

The Python, CLI and MCP single-position `close` helpers now request [reduce-only, immediate-or-cancel sales](https://docs.kalshi.com/api-reference/orders/create-order-v2) in ordinary operation as well as under a loss-only halt. Any unsold portion of this request expires immediately. Older resting orders can still exist. The helper leaves them alone. A manual stop blocks submission.

For example, a fictional holding of 8.50 YES with an earlier order able to consume 3 YES leaves 5 whole contracts available. A reported fill of 2 leaves 6.50 YES if nothing else changed. Verify that remainder on the exchange. An account total cannot establish which contracts belong to a particular person or agent.

| `execution_status` | Meaning |
| --- | --- |
| `preview` | No order sent. The proposed amount can change. |
| `unverified` | No reliable execution count. Check the original request before doing anything else. |
| `unfilled` | The acknowledgement reported zero execution. |
| `partial` | The acknowledgement reported fewer contracts than requested. |
| `filled` | The acknowledgement reported the entire submitted quantity. Holdings may remain. |

Always inspect `ok`, `dry`, `journaled`, warnings and `fill_count`. Even with `ok=true`, a live request can leave every contract open. The journal records `reduce_only_ioc` with the request **before** dispatch. Adapters must forward `reduce_only=True` and confirm those submitted terms with `reduce_only_ioc=true` on the outer reply. A conflicting response keeps the request pending. Preserve the journal and reconcile actual [orders](https://docs.kalshi.com/api-reference/orders/get-order) and [fills](https://docs.kalshi.com/api-reference/portfolio/get-fills) by exact IDs. Never retry automatically.

### If an order times out

Pause submissions. A timeout can hide a fill. Never resend to find out. Reconcile the original request and order IDs with open orders, fills and manual activity in the exchange.

New guarded account requests use two local files, `decision_journal.jsonl` and `decision_journal.jsonl.requests.jsonl` by default. Make both accessible only to their owner. Pause writers and back up the whole runtime together. Preserve the originals on any mismatch. Deleting or recreating the index can hide evidence.

Practice without keys or an account. This terminal command uses temporary fictional files and returns `pending` with exit code 1.

```sh
python -B -m kalshi_toolbox.agent.journal_check --example timeout
```

Try `accepted` for an acknowledgement without a final receipt, `partial` for a matching partial fill, or `lost` for a missing journal. To check an inactive backup, replace `--example timeout` with the path to the journal copy and keep its index alongside it. The [offline checker](../kalshi_toolbox/agent/journal_check.py) reports fixed messages and leaves the copies untouched.

A check exits with 1 for review or 0 when the local evidence agrees. It cannot establish ownership, verify exchange activity or detect both files restored to the same older state. Records written before indexing require separate review. Keep files and private output out of issues.

### When a market check refuses

The CLI and MCP `trade` and `close` helpers require a matching [market response](https://docs.kalshi.com/api-reference/market/get-market) even with an explicit limit. A missing ticker, an inactive or expired contract, an inconsistent book or a conflicting legacy field can return `market_not_tradeable`. Check that the requested side has a visible bid for a sale or an ask for a purchase. The helpers accept whole-cent limits only. They never round a sub-cent price into a different order.

For an adapter, use [fixed-point strings](https://docs.kalshi.com/getting_started/fixed_point_migration) for all four dollar prices and both YES sizes. Include the event, active status, binary contract type, $1 notional and timezone-aware close and expiration. The [test market](../tests/market_fixtures.py) shows the expected shape. Keep legacy cent fields out unless they agree exactly.

A 60-second local time budget includes waiting for market data, checking risk and saving the journal. A supplied quote timestamp must also be within that window. The standard client rechecks the quote after signing. A local `MARKET_STALE` veto sends no order. If the journal still shows a pending request, review it before trying again. Market metadata alone cannot establish the age of every order. Visible size can disappear and a position can include manual trades. These checks establish neither ownership nor sufficient depth for a full fill.

Custom clients used with the Python helpers need to accept the keyword-only `guarded_quote` argument, compare its ticker with the request and check `current()` just before dispatch. Keep it local. Never serialize it in an exchange request, receipt or log.

Historical replays use the [in-memory exchange](../kalshi_toolbox/sim/exchange.py) and the time of each snapshot. The guarded helper refuses a simulation label on any other client. Use the replay commands for historical trials.

## Install

The `mcp` SDK is an **optional** dependency. Install it into your environment:

```bash
pip install -e '.[mcp]'
# or, from this repo:  pip install -e '.[mcp]'
```

## Tools

| Tool        | Kind        | What it does                                                                 |
|-------------|-------------|------------------------------------------------------------------------------|
| `brief`     | read-only   | Preview the governor, equity, positions and resting orders without updating the baseline. |
| `status`    | read-only   | Balance, portfolio value, active event positions                             |
| `settle`    | local write | Read primary-account settlements, append new rows to the local log and summarize it. Mixed positions add dollars only. |
| `learnings` | local write | Preview reconciled outcomes by default. With `dry=false`, this can replace journal entries and append learnings. |
| `edge`      | read-only   | **The headline:** Brier / log-loss / edge-vs-book + a gated verdict          |
| `policy`    | read-only   | The Edge Policy your settled record earns (blocks / warnings / haircuts) — the pre-trade gate |
| `scores`    | read-only   | Read saved category scores and blocks from an inactive `./trading_system.db`. An empty list means no scores were found. |
| `history`   | read-only   | Private trade rows and totals from `./trading_system.db` in the server's working directory. The client can see them. Use [CLI status only](STRATEGY_REVIEW.md#find-the-local-trade-history) for private checks. |
| `hunt`      | read-only   | Broad live-book scan for edge candidates (research material, not a buy list) |
| `trade`     | **mutating**| Place ONE guarded order — **dry-run unless `confirm=true`**                   |
| `close`     | **mutating**| Sell (close) a position — **dry-run unless `confirm=true`**                  |

Read-only tools can still send private records to the client. Use an inactive database copy for `scores` and `history`. In `brief`, null balances or any `read_errors` mean the snapshot is incomplete. The whole-contract `close` helper leaves fractional remainders.

Seven tools carry `readOnlyHint=true`. Both local writers set it to `false`, even when a preview is the default. `learnings`, `trade` and `close` also set `destructiveHint=true`. These hints help clients display warnings. They cannot enforce authorization.

## Trading server configuration

The examples below enable tools with access to private account data and live execution. A model can supply `confirm=true`. That parameter alone does not establish that a human approved the order. Leave this server disconnected in a review-only workflow. If using the trading server, `trade` accepts an optional `method` tag for the policy check and journal.

Add this to your MCP client's `mcpServers` config (e.g. Claude Desktop's
`claude_desktop_config.json`, or a Claude Code `.mcp.json`). Point `cwd` at your clone so
the server finds your `.env` / private key, and set `KALSHI_API_KEY` (and
`KALSHI_PRIVATE_KEY_PATH` if your key file isn't the default `kalshi_private_key.pem`).

```json
{
  "mcpServers": {
    "kalshi": {
      "command": "/path/to/kalshi-ai-trading-bot/.venv/bin/python",
      "args": ["-m", "kalshi_toolbox.mcp_server"],
      "cwd": "/path/to/kalshi-ai-trading-bot",
      "env": {
        "KALSHI_API_KEY": "your_kalshi_api_key_id",
        "KALSHI_PRIVATE_KEY_PATH": "kalshi_private_key.pem"
      }
    }
  }
}
```

Once the console script is installed (`pip install -e '.[mcp]'`), you can instead use:

```json
{
  "mcpServers": {
    "kalshi": {
      "command": "kalshi-mcp",
      "cwd": "/path/to/kalshi-ai-trading-bot",
      "env": { "KALSHI_API_KEY": "your_kalshi_api_key_id" }
    }
  }
}
```

## Safety reminders

- A `trade` or `close` call with `confirm` unset (or `false`) **never places an order**.
  It previews the guarded entry size or the available whole-contract exit.
- The governor halt, manual kill switch (`data/runtime/TRADING_HALTED`, or `$KALSHI_RUNTIME_DIR/TRADING_HALTED` if KALSHI_RUNTIME_DIR is set), and 10% cap are
  authoritative for live orders. The MCP layer cannot and does not bypass them.
- This server uses real money when you confirm a trade. Treat `confirm=true` like the
  CLI's `--live`.

# Reviewing a strategy

Start with a generated example. A forecast can beat the entry price on one sample, make money and still leave too much uncertainty to draw a conclusion. The report shows all three questions together.

## A five-minute walkthrough

From an installed checkout, run the commands below. No keys, model calls or market requests are needed.

```bash
python cli.py demo --quiet --html
python cli.py quote --price-cents 40 --contracts 10 --extra-cents 1
python cli.py equity --demo
python cli.py demo --quiet --seed 2 --html data/reports/another-seed.html
```

1. Open `data/reports/demo.html`. Move the pointer or use the arrow keys over the chart to inspect a snapshot.
2. Select **Drawdown** and **Reckless bot**. Watch how losses can continue after the governor stops new buys.
3. Switch back to **Signal model**. A positive Brier gain means the forecast had smaller squared error than the entry price. If the interval crosses zero, the sign of the improvement is uncertain.
4. Raise the cost slider. Compare the new closed P&L with the original. It holds fills fixed, so it cannot model opportunities disappearing as spreads widen.
5. Compare the second file. The default seed was selected for teaching. Neither run measures a real account.

For a check against cherry-picking, the same 30-step demo across seeds 1 through 40 produced positive closed P&L on 31 runs for the signal model and 12 runs for the reckless bot. Seed 2 actually gives the reckless bot a much larger profit. The generator gives the signal model information about its own fictional probabilities. Success here says nothing about access to similar information on an exchange.

The quote example considers ten contracts at 40¢ on the chosen side. It estimates 17¢ in fees, a $4.17 loss if that side loses and a $5.83 profit if it wins. Break-even rises from 41.70% to 42.70% with an extra cent of cost per contract. The command uses whole cents and whole contracts, assumes one fill and a binary $1 or $0 payout, and rounds the break-even percentage up to the next hundredth of a point. A value above 100% means even a win would lose money under those assumptions.

## Save a report safely

Choose a private local directory you control. Keep fictional examples, custom replays and account reports at separate paths. The HTML and Markdown exporters check the generated header, reject symlinks and hard links, and stage a complete owner-only file before replacing an earlier report of the same kind. A rerun can replace edits below the header. Keep notes in a separate document.

An empty sibling such as `review.html.lock` coordinates toolkit writers across refreshes. Leave it in place. These locks cannot control other applications or untrusted parent directories. A new destination requires a filesystem that supports hard links. If saving fails, preserve any existing files and retry with a new name on local storage. On shared devices also restrict the directory's permissions.

## What each result measures

| View | Inputs and interpretation | Privacy |
|---|---|---|
| `demo --html` | Generated prices, outcomes and model signals. The seed controls the sample. | Suitable for a local tutorial. |
| `practice --html` | Two fill assumptions on identical fictional decisions. The starter forecasts exactly the ask. | Keep reports from custom scripts private. Only execute trusted code. |
| `corpus-check --json` | Offline inspection of daily snapshots. `--demo` uses fictional inputs. | Aggregate file and row counts with diagnostic codes. |
| `backtest --no-fetch --html` | Local daily captures and cached outcomes with simulated fills. | Private. Aggregated simulated performance can still reveal a strategy. |
| `python -m kalshi_toolbox.paper.runner --dashboard` | Signals from the local paper database, with one hypothetical contract each. Returns are ordered by settlement. | Private. Includes market names, strategies and notes. |
| `checkup --json` | Read-only account and runtime checks. No dollar amounts or market identifiers. | Keep even these status codes within a trusted workflow. |
| `equity --file …` | Offline cash reconciliation of independently prepared checkpoints. | Shows status by default. `--local-totals` reveals private figures. |
| `report`, `status`, `brief`, `health`, backtest JSON | May include detailed records, identifiers, balances or exceptions. | Local operator use only. |

Use `data/reports/` for HTML output. The demo and backtest default to different files, have no external resources, and request owner-only file permissions. A report can refresh a previous file of its own type. It refuses unrelated files and final-path symlinks. The paper dashboard also recognizes its older generated header. Choose a private parent directory outside cloud sync and web roots. The paper database location can be set with `PAPER_TRADING_DB`. It does not follow the governor's runtime override.

Use a dedicated paper database. New signal files and their separate `.analysis.db` companions request owner-only permissions. The tracker refuses links, files with multiple hard links and databases belonging to other tools. Existing paper rows, including repeated observations, stay intact. Check permissions on older files. In Python, `log_signal(..., once_per_market=True)` returns `None` if a writer already recorded that market, even after settlement. This check and the insert share a SQLite transaction.

## Find the local trade history

Use `kalshi-bot history --check` in the folder where the example ran. It prints only a status. To check an existing copy in another folder, use the local CLI.

```bash
kalshi-bot history --check --database /private/copy/trading_system.db
```

| Evidence | Where to look | Limits |
| --- | --- | --- |
| Locally recorded trades | The default writer, CLI and full MCP history use `./trading_system.db` in their own working directories. | A different launch directory can mean a different database. Older paper simulations can appear as holdings here. A partial exit can produce its own row. |
| Requests, acknowledgments and settlement links | The journal and settlements log under the active runtime directory | Other software and manual orders may be absent. Reconcile actual fills separately. |
| Paper forecasts | The paper tracker and `PAPER_TRADING_DB` | Simulation only. Keep this file separate from the other two. |

Older history commands looked beside the installed code. Check both locations privately before upgrading. Nothing moves automatically. A missing file or empty table says only that there are no rows to show at that location. Never merge files or treat an empty history as an empty account.

Read an inactive database or a consistent backup. Leave SQLite journal, WAL and shared memory files alone. The reader refuses links, sidecars and detectable changes during the read. SQLite [immutable mode](https://sqlite.org/uri.html#uriimmutable) skips locking, so this check cannot guarantee consistency under an active writer. It creates no tables. Unreadable rows block the whole summary, even outside the recent window.

Omit `--check` only in a private terminal to see market identifiers, recorded labels and totals. The recent limit is 1–500 by entry time. Totals cover every stored row and use the recorded P&L as-is. Win rate counts positive rows over all rows. Check fees, exposure, repeated exits, external flows, account boundaries and order attribution before drawing any conclusions. The full MCP server returns these private rows to its client and accepts no arbitrary database path. The review server has no history tool.

## Run a local backtest

Start with the [capture and migration guide](CORPUS.md). New daily snapshots use the time the final page became available. Older files recorded the start of pagination.

The repository includes [the comparison strategy](../examples/07_backtest_strategy.py). Bring your own captures and outcome cache. The simulator accepts a plain Python file defining `decide(market)`. Only run code you trust. The flag `--no-fetch` disables the simulator's outcome requests. It cannot sandbox imports or prevent a strategy from making its own requests.

```bash
python cli.py backtest --strategy examples/07_backtest_strategy.py --no-fetch --html
python cli.py backtest --strategy examples/07_backtest_strategy.py --no-fetch --require-depth --html data/reports/depth.html
```

For a local comparison, give the candidate and control the same date range, corpus, settlement cache, initial cash, count, order cap and risk configuration. Save outputs separately. A snapshot is a gzipped JSONL file named `markets_YYYYMMDD.jsonl.gz` with one shared UTC capture timestamp. A daily read can span multiple API pages, so a timestamp alone cannot guarantee simultaneous executable quotes.

The Python `replay(..., workdir=...)` interface requires a fresh directory outside account runtime paths. A simulation-only halt file or policy may already exist there. Give each run its own directory. The default uses temporary storage. The simulator stages one request at a time and appends each receipt to the run journal. Conflicting or ambiguous receipts invalidate the run. If interrupted, preserve the folder for diagnosis and start any new simulation separately. Real order paths continue to use the shared pending-request checks.

Direct Python calls also validate and copy the outcomes before invoking a strategy. A settlement must follow the purchase. The simulator checks every held receipt in the batch before changing cash or inventory, then credits the held side in settlement order. As a conservative simulation assumption, it rounds each lot's total proceeds down to cents once. For example, four contracts paying $0.0075 each return $0.03 together. Two paying $0.019999 each return $0.03 together. Actual settlement accounting requires exchange receipts. Explicit scalar outcomes count toward P&L, even at zero or one dollar, and stay outside binary win rates and forecast scores.

- **Timing.** The CLI evaluates one copy per ticker per snapshot, in chronological order. Identical duplicates are collapsed. A contradictory duplicate or a known outcome field in the input makes the snapshot unusable. The CLI freezes decisions before requesting additional outcomes. A later settlement only frees cash when its time has arrived. Missing or invalid close times prevent entry. Strategies can still leak future information through external data or tuning.
- **Settlement evidence.** Keep `outcomes.jsonl` separate from daily snapshots. Each row needs a ticker, timezone-aware `settled_ts` and `yes_value` from 0 to 1 in dollars with at most six decimal places. A label of `yes` or `no` must agree. A scalar or legacy unlabeled receipt needs an explicit value. Voids, unknown results, duplicate JSON fields and contradictory amounts cannot supply a payout. The CLI counts invalid rows as a coverage gap and refuses to append to damaged files. Conflicting valid payouts or times for one ticker stop the replay. Preserve the original and reconcile a private copy.
- **Fills.** The guarded order helper refuses limits outside 1–99 whole cents, including an implicit limit taken from a fractional ask. On a crossing whole-cent order the simulator rounds fractional asks up and bids down. It assumes sufficient depth by default and can reduce size for available cash including the estimated fee. The default limit is 20 fills per snapshot in file order. Record how the universe was selected. A different ordering can change results.
- **Displayed size.** New captures keep optional event IDs and quote sizes from [nested markets](https://docs.kalshi.com/api-reference/events/get-events). `--require-depth` uses `yes_ask_size_fp` to buy YES and `yes_bid_size_fp` to buy NO, following [complementary bids and asks](https://docs.kalshi.com/getting_started/orderbook_responses). An order for ten contracts against 3.99 shown fills at most three. The unused order quantity expires. The simulator consumes the same displayed level for an equivalent sale and replenishes it on the next snapshot. It never substitutes volume or open interest. It does not model deeper levels, queue priority or latency. Marks still use price alone.
- **Reading depth checks.** `depth_checked` counts marketable orders reaching the size check. `depth_limited` counts those clipped by available size, including zero. `depth_missing` counts those skipped for missing or inconsistent data, including older price-only captures. These are order attempts. The same market may be checked on several dates. Zero fills because of missing sizes says nothing about actual exchange liquidity. A stricter run can change cash and later decisions. It is a separate replay.
- **Fees.** The model rounds the general taker estimate `0.07 × contracts × price × (1 − price)` up to whole cents per order. The [exchange schedule](https://kalshi.com/docs/kalshi-fee-schedule.pdf) specifies series exceptions, maker charges and rounding rules. Reconcile actual charged fees, credits and partial fills separately. Model, data and operating costs are excluded here. Paper mode retains historical gross dollars and estimates one general fee on each non-void settled signal, including losses and pushes.
- **Equity.** Start, snapshots and final settlement are equally spaced. Observed positions use their latest bid, with zero for an absent bid on an observed market. Missing markets carry their prior mark. The final point pays all known outcomes, including those after the capture window. Closed P&L excludes unresolved positions. Equity includes their marks.
- **Drawdown.** `max_drawdown_pct` keeps the original snapshot series. `max_drawdown_with_settlements_pct` also measures the path through known interim payouts. Each payout replaces the held lot’s last mark. Other positions keep their previous marks until a new quote arrives. Equal times are grouped. A coincident snapshot or the final point already includes that payout. `interim_settlements` counts the extra observations. This second measure never changes simulated decisions or triggers a new risk check. Both curves can miss intraday losses. Avoid annualizing them.
- **Inspect the difference.** In an HTML report, select **Drawdown**. Switch on **Interim payouts** when extra observations exist. The chart jumps to the first payout. Labels such as **P1** identify payout points and **#1** identifies a snapshot. Use the arrow keys on the chart to step through the series. The payout switch resets when changing strategies.
- **Coverage.** Unreadable captures are skipped and counted. Missing dates count toward gaps from the inclusive `--start` to `--end` dates in YYYYMMDD format. An unspecified endpoint uses the first or last readable date. An unreadable file may also be a missing day. Unknown outcomes stay open. Invalid outcome rows anywhere in the cache produce a warning. Conflicting cached settlement amounts or times stop the review. A partial window can bias the result.
- **Concentration.** Sum closed P&L by recorded parent event and separately by UTC entry date. Subtract the largest contribution in each grouping independently, even if every group lost money. Keep all other trades and original fees fixed. There must be two groups for each test. If any closed trade lacks a usable event ID, the event result is unavailable. The demo gives each fictional market its own outcome. Actual parent events can share drivers.
- **Scoring.** For binary settlements with a forecast, compare the squared error of the model with the squared error of the paid price on the same outcome (1 or 0). Brier gain equals the price error minus the model error. Positive favors the model. Each simulated entry counts once, independent of quantity. Fractional payouts affect money only.
- **Event weighting.** `brier_gain` averages the paired differences by trade. `brier_gain_per_event` first averages within each parent event, then gives each event one vote. This second measure checks whether a busy event drives the comparison. Consider five winning contracts for one fictional ferry event and one losing contract for a train event. At a model probability of 0.70 and price of 0.50 each, every win adds 0.16 and the loss subtracts 0.24. The average gain is +0.09333 per trade and −0.04000 per event. The stronger forecast changes. Cash accounting still includes every fill.
- **Dependence.** Keep paired trades together whenever they share a UTC entry day or parent event, including indirect links. For example, an event spanning Monday and Tuesday joins both days into one group, along with the other events on those days. At 30 pairs in at least 10 groups, the report draws the same number of whole groups with replacement 2,000 times using a fixed seed. It displays the central 95% of the resulting trade-weighted gains. The count threshold controls display only. Other dependencies, selection effects and repeated searches can still overstate certainty.

Older captures with missing or malformed parent IDs keep per-trade scores. Even one unlinked pair suppresses the event-weighted gain and interval. The JSON fields `paired_events`, `paired_groups` and `largest_group_n` describe only the scored pairs and become null in that case. `unlinked_pairs` counts affected pairs. The field `interval_available` requires both the sample thresholds and the event links. Inspect `coverage_flags` separately. The legacy field `enough_to_judge` requires the interval and no detected gaps. Even a complete set of captures can miss a market or use the wrong rules. None of these fields establishes profitability.

### Evidence before using capital

Write down the hypothesis, risk budget, cost stress, comparison strategy and rejection criteria **before** inspecting a holdout. Save the strategy revision, decisions, source timestamps, quotes, executable size, data version and settlement rules privately. Include rejected and skipped opportunities. Separate related markets by underlying event and keep training labels that resolved after the split out of training. Compare chronological windows, a market-price forecast, a do-nothing baseline and a simple rule with the same constraints.

Track calibration, Brier and log loss alongside net return, drawdown, turnover, capital tied up, missing outcomes and sensitivity to adverse execution. Inspect results with the largest event and best period removed. Then paper-trade forward without retuning. A model that loses its advantage after costs, depends on one event or has incomplete records needs more work.

## Reconcile a portfolio offline

Have individual fills and signed holdings? [Replay them against independent checkpoints](ACTIVITY.md) with `equity --ledger COPY`. The CSV check below works with aggregate cash flows and total marks. It cannot catch a swap of two equally valued positions.

An account can start and end at $100 and still lose money. Try the built-in fictional ledger.

```bash
python cli.py equity --demo
python cli.py equity --example-csv
```

The first period earns $10 on $100. A $90 deposit then brings equity to $200. A $20 loss leaves $180 before an $80 withdrawal. The final period is flat. The ending equity is $100. Net deposits were $10, so net P&L is **−$10**. The time-weighted return is **−1%** from `1.10 × 0.90 × 1.00 − 1`. The worst observed peak-to-trough loss on that linked index is **10%**.

For a private check, build the CSV outside the repository. Follow the header from `--example-csv` exactly, with one account scope and currency per file. Use a fixed mark policy throughout the period. Back up the source statements separately. The CLI reads the file once, makes no network request and writes no report.

Use an inactive copy. The check rejects linked files and looks for changes to the open file and its path before returning any figures. During a monthly comparison the current file stays open while the earlier one is checked. This can catch a concurrent correction. It cannot certify what happened before the copy was made.

```bash
python cli.py equity --file /private/path/month.equity.csv
python cli.py equity --file /private/path/month.equity.csv --local-totals
```

| Field | What to supply |
|---|---|
| `timestamp_utc` | Increasing UTC seconds such as `2026-01-02T12:00:00Z`. Include a checkpoint before **every** external flow and at least every 24 hours. |
| `cash` | Reconciled cash at the checkpoint before the external flow. Include restricted cash once. Do not treat funds reserved for an open order as a trading loss. |
| `marked_positions` | Total value of held contracts under the declared mark policy. Use supported exit depth, account for stale data and avoid double-counting settlement payouts. |
| `flow_after` | Deposit positive, withdrawal negative, immediately after this checkpoint. Net transfers within the account boundary to zero. Start and finish the file with zero flow. |
| `contract_cash` | Signed cash from sales and settlements less purchases since the previous checkpoint. Include manual trading. Exclude fees, rebates and external transfers. |
| `fees`, `rebates` | Nonnegative actual charges and separate credits over that interval. Do not deduct the same fee twice. |
| `other_net` | Signed separately documented non-trade activity inside the account. Never use this field to plug a discrepancy. |
| `verified` | Enter `yes` only after checking the inputs against independent records. This is the operator's assertion. The program cannot verify it. |

Use UTF-8, at most 8 MiB, plain USD amounts up to six decimal places and explicit zeroes. Start with positive equity and no interval activity. Each cash value must equal prior cash plus prior flow plus contract cash less fees plus rebates and other activity. Net account P&L also has to equal the change in marked equity less external flows. A total loss must end the series. A new deposit starts a separate measurement window.

Time-weighted return compounds each pre-flow ending equity divided by the previous post-flow equity. See the [CFA Institute handbook on valuation and return calculation](https://www.gipsstandards.org/wp-content/uploads/2021/04/gips-standards-handbook-firms.pdf#page=109). This tool makes no claim of compliance with reporting standards. Observed drawdown can miss intraday losses. Expenses paid outside the account, including model and infrastructure bills, need a separate business-cost reconciliation.

Exit 1 means an input needs review. Correct a copy using the original records. Missing flows, bad marks and offsetting errors can still produce consistent arithmetic. `--json` follows the same privacy defaults. Only the demo and explicit `--local-totals` include metrics. The review MCP server has no file-reading tool for this ledger.

### Check the month boundary

A partial series can balance. Add `--month YYYY-MM` to require the first day at 00:00:00 UTC through the exact start of the following month. Add `--previous-file` to check the preceding calendar month and match its last cash and marked holdings to the new opening. The command compares those numbers separately, so an offsetting difference cannot disappear into total equity.

```bash
kalshi-bot equity --file /private/november.csv --month 2030-11 --previous-file /private/october.csv --json
```

Substitute your local paths and dates. Data files must be regular files without links. The default output discloses no dates, account values or identifiers. Add `--local-totals` only in private for the opening and closing bridge, gross deposits and withdrawals, contract cash and the change in marks. Net P&L is closing equity less opening equity and deposits plus withdrawals. A cash increase can coexist with a loss. Drawdown starts at the opening checkpoint of the requested month, even when the preceding month is checked.

For a correction, preserve both versions and record the cause and evidence privately. Recheck the corrected close, then recheck every affected later month with the corrected prior file. Compare source statements, charges, payments and executable marks independently. An arithmetic check cannot establish who initiated an order or how much belongs to a strategy. Exclude mixed ownership from strategy results and reconcile costs paid outside the account separately.

## Review a shared account

Start with [Whose profit is it?](INVESTIGATION.md) to trace three fictional settlements and repair a missing receipt. Run `kalshi-bot attribution --demo --html`. The HTML option accepts only the built-in case. It never reads private records. Use the commands below for a private review.

An app, an AI session and scheduled jobs can all use the same balance. Check executions by **exchange order ID** before drawing conclusions about a strategy. The [fills API](https://docs.kalshi.com/api-reference/portfolio/get-fills) identifies an execution and its order. It does not identify who clicked a button. A journal strategy label, research method, timestamp or matching ticker cannot prove authorship.

```sh
python cli.py attribution --demo
# Local only. Supply one primary account and one JSON object per line in each file.
python cli.py attribution --fills "$HOME/private/fills.jsonl" \
  --journal "$HOME/private/decision_journal.jsonl" --manual-ids "$HOME/private/manual.jsonl"
# Alternative with authenticated GET requests. Choose a start date that covers the orders.
python cli.py attribution --account-since 2026-06-01 \
  --journal "$HOME/private/decision_journal.jsonl" --json
```

Keep originals and copies on a private filesystem outside the checkout. The fills file contains individual exchange rows with `fill_id`, `order_id`, `ticker` (or `market_ticker`), `count_fp` and [order direction](https://docs.kalshi.com/getting_started/order_direction). Supply primary-account rows from one environment only. When a local row omits account scope, the tool relies on your export selection. The optional manual file contains only order IDs that you have verified personally, one object like `{"order_id":"fictional-manual-order"}` per line. Leave uncertain IDs out. Never put actual identifiers in chat, commit history or public examples.

| Evidence | Interpretation |
|---|---|
| `journal_linked` | One journal order matches market and direction, and observed fills fit its size. This establishes a link only. |
| `manual_confirmed` | The owner listed this order, and no journal entry claims it. |
| `unassigned` | Neither source identifies this order. Missing journal activity can also come from another tool or lost history. |
| `conflict` | Check competing claims, duplicate decisions, voided or pending orders, exchange partitions, sides and quantities. |
| `mixed` | A market has multiple evidence classes. Reconcile its individual fills and exits before assigning any cash or risk to a strategy. |

The account option reads the primary account across exchange partitions from UTC midnight through the last complete second at start. It checks the [archive cutoff](https://docs.kalshi.com/api-reference/historical/get-historical-cutoff-timestamps), follows [historical](https://docs.kalshi.com/api-reference/historical/get-historical-fills) and recent pages, and rejects incomplete reads. Repeated fill IDs with identical attribution fields count once. Partial fills of the same order count as one order. Current direction fields take precedence over deprecated ones. A missing journal ID or unmatched manual ID is a reason to check scope. A journaled order with no fills in the window could still be open, outside the period or unfilled.

Real inputs show only categories by default. `--local-totals` adds order counts and a breakdown of linked orders by local submission route. Exit code 1 means review is needed. The fictional demo intentionally includes gaps and exits successfully. No files are updated. A clean sample cannot establish completeness, ownership of outstanding contracts or profitability. This check does not gate execution, alter policy or rewrite past outcomes.

New guarded buys and closes keep `submission_route` beside the request ID in the private journal, including cases with an uncertain exchange response. The CLI records `cli`, the trading MCP server records `mcp`, and direct library calls default to `python`. A replay records `simulation`. Older entries appear as `unrecorded`. Other order paths can have their own receipts, and an app order does not automatically enter this journal. A route describes the software path and can be supplied by a library caller. Anyone able to run the CLI can generate the same label. Never use it as authority to manage a position.

Keep cash, open positions and resting commitments **account-wide** for risk limits. Treat mixed and unassigned contracts as owner-managed. A net position cannot reveal which lots a sale would offset. Avoid account-wide `close-all` or autonomous exits on a shared account. Check the app again before approving any proposed order.

## Account checks

**After a timeout, keep the request on hold.** The journal resolver and the position exit reconciler look for the exact client request ID across current and archived orders. Even two complete, empty lists cannot prove that a delayed submission failed. An empty search, a page error or conflicting receipts leaves the request open for review. Preserve the original ID and reserve the full possible exposure. Never submit a replacement based on an empty search. A later run can reconcile a matching exchange receipt without submitting another order.

Use `kalshi-bot fills --dry` to preview journal corrections in private. Recheck the account and evidence before writing. Recovery checks the default account partition, market, [direction](https://docs.kalshi.com/getting_started/order_direction), quantity and order identity. A terminal cancellation with zero fills keeps its exchange ID and clears its pending flag. Conflicting IDs, a resting order or a partial fill that disagrees with an earlier receipt require review. Pending buys need valid execution costs. A sale needs explicit evidence of its average execution price. An [order lookup](https://docs.kalshi.com/api-reference/orders/get-order) may omit that evidence. A limit alone cannot prove proceeds. Preserve the original journal while comparing private fill receipts. Older records with incomplete evidence may stay unresolved after upgrading.

For a configured account, run `python cli.py checkup` or add `--json`. The command reads [balance](https://docs.kalshi.com/api-reference/portfolio/get-balance), [positions](https://docs.kalshi.com/api-reference/portfolio/get-positions) and [resting orders](https://docs.kalshi.com/api-reference/orders/get-orders). It does not create a baseline, change the journal, contact an LLM, submit an order or cancel one. Exit 1 means review is required. Exit 0 only means these checks found no issue. The calls are sequential and do not lock the account.

| Codes | What to review |
|---|---|
| `account_read`, `balance`, `positions`, `orders`, `basis` | Credentials, environment, API response shape, missing pages, repeated identities and valid fixed-point amounts. |
| `gross_size`, `held_size`, `cash` | Gross exposure counts $1 per absolute held contract and remaining order contract, including possible exits. It can overstate cash commitments. Held size uses remaining cost excluding fees. Neither indicates a realized loss. Compare current holdings, resting limits and related events manually. |
| `halt`, `baseline`, `runtime` | Manual stop, daily and peak limits, absolute paths, broken links, file permissions, deposits and withdrawals. A missing, future or more than one day old baseline needs review. |
| `policy`, `journal`, `pending`, `history` | Saved policy shape and age, malformed or duplicate records, unknown acknowledgements, missing history or mismatched signed quantities. The seven-day policy check is an advisory default. A partially filled resting order or a manual trade can explain a difference. |
| `database`, `entries`, `exits` | Inspect the optional working-directory `trading_system.db` and [check a copy offline](EXIT_RECEIPTS.md#check-a-database-copy-offline). Look for an earlier schema, busy write-ahead log, interrupted submissions, outstanding sales, conflicting IDs and missing prices, fees or counts. |
| `daily` | The daily example’s private `daily_orders.jsonl` is unreadable, changed during the check or contains an incomplete submission. |

Use one absolute, persistent `KALSHI_RUNTIME_DIR` per account and environment. Back up prior state before upgrading. Look for `data/runtime` directories under earlier launch locations. Reconcile the correct governor baseline, manual halt, decision journal, settlements, learnings and policy. Keep the original copies. No automatic merge or baseline reset occurs on upgrade. The simulator has its own temporary governor and journal. The general AI budget trackers use local log files and do not provide a shared multi-process billing limit.

The risk checks use fixed-point dollar amounts where available, floor each component to cents and reject inconsistent representations. The [settlements API](https://docs.kalshi.com/api-reference/portfolio/get-settlements) has a more precise `revenue_dollars` field than the older cent amount and excludes archived history. The local settlement report counts only binary outcomes in its win rate. Net settlement proceeds exclude unrelated cash flows and do not establish whole-account returns.

Keep the runtime on a local filesystem. The journal and settlement log use sibling `.lock` files to coordinate cooperating writers. A damaged line, changed settlement or journal edit during reconciliation needs review. Preserve the original, compare with exchange records and correct a copy. Duplicate JSON fields and linked files fail validation. On POSIX the guarded order tools require an owner-only journal. Verify the owner and permissions on an existing file before upgrading.

#### Fill reconciliation for Python callers

Guarded entries carry `order_type` and a stable request ID. For these entries an acknowledgment alone cannot earn a new settlement outcome. Recovery checks the original size, remaining quantity, limit, expiry if requested and any returned order conditions. A better execution can change the recorded `price`. The original limit stays under `requested_price`. A changed order limit or a conflicting average needs review. A sale cannot use a purchase cost as its execution price. Check fees separately, even after a match.

For a purchase of three contracts costing $1.10, the unit price repeats forever. The reviewer checks the exact cost divided by the filled count against the limit. The displayed price is an approximation. Use the original cost and quantity in the terminal receipt for reconciliation. Review older receipts if their amounts were rounded by an embedding application. A correct forecast can still lose money after fees.

The stored receipt binds the request and order IDs to the market and terms. New outcomes recheck those fields and decline duplicate requests across markets. This can detect contradictory records. It cannot authenticate a forged file. Existing saved outcomes stay in place. Older rows without an order type still use the legacy position quantity and cost checks. Audit them independently before making claims.

The old three-argument `reconcile_fills(records, fills, resting_order_ids)` now leaves the journal unchanged. An empty page proves neither cancellation nor a final quantity. Pass a list of individual orders as `terminal_orders=orders`. The checks cover the requested exposure, IDs, account partition, terminal state, quantity and prior evidence. A confirmed full fill also saves a normalized terminal receipt. A match on a later pass is a no-op. A conflict preserves the earlier receipt for review.

Use `fills=None` for an order-only check like the CLI. If supplying a separate [fills export](https://docs.kalshi.com/api-reference/portfolio/get-fills), include the complete history for each reviewed order, including archived fills. Each part needs its fill and order IDs, ticker, direction and fixed-point quantity. Identical repeats count once. An incomplete export, including an explicit empty list against a positive fill, cannot authorize a correction. This check compares quantities. It cannot verify who owned a trade or reconstruct fees from a missing source.

#### Interrupted guarded orders

The guarded buy and single-position close save a pending request in the decision journal **before** dispatch. They compare the journal with the copy read before the account checks, under the writer lock. A new decision during those checks invalidates the preview. A dry run does not reserve anything.

| Result | What to do |
| --- | --- |
| `pending_order`, `journal_changed`, `journal_conflict`, `journal_not_private` or `journal_unavailable` | This attempt stopped before dispatch. Inspect the original ledger and outstanding requests. A storage failure can leave a pending row even before dispatch. |
| `outcome_unknown` or a process interruption | Treat the full requested exposure as possible. Use `kalshi-bot fills --dry` privately to review current and archived evidence. A missing match never proves a rejection. Never resend on a timeout. |
| `order_rejected` or a local `KalshiOrderBlocked` exception | A definite refusal is recorded as void. No order ID or fill is attributed. A local risk veto still interrupts the caller. |
| Acknowledged with `journaled: false` | Keep the returned IDs private. The pending row may still need reconciliation. Never resubmit to fix a logging error. |
| Acknowledged with `journaled: true` | The exchange ID has been saved. Review actual fills, fees and remaining exposure separately. |

The hold applies across both guarded actions sharing the same file. It cannot reserve exchange funds, detect activity on a phone, protect a different ledger or establish exclusive control of a position. Bulk commands and legacy jobs use other paths. A clean journal alone cannot authorize live trading.

Direct [V2 acknowledgements](https://docs.kalshi.com/api-reference/orders/create-order-v2) are checked against the wire request. The client, guarded journal and SQLite entry path reject conflicting identities, quantities, limits, [book direction](https://docs.kalshi.com/getting_started/order_direction) and order conditions. If two count fields disagree, the request stays unresolved. An ID alone cannot prove a fill. An immediate-or-cancel response with contracts still resting needs review. A reported average may improve on the limit, but cannot cross it. The average fee is per contract. Missing fees remain unknown.

Each client call attempts to create an order at most once, including after a connection failure or rate limit. An empty response, timeout, duplicate ID, unreadable acknowledgement or server failure triggers a read-only search. A recovered record must match both identifiers, market, default partition, book side, price and quantity across complete [current](https://docs.kalshi.com/api-reference/orders/get-orders) and [historical](https://docs.kalshi.com/api-reference/historical/get-historical-orders) order pages. A recovered GET carries `recovered_by_client_order_id`. It establishes identity only. It is insufficient evidence of execution price, proceeds or fees.

For an unresolved order, look up the original exchange and client identifiers before considering a retry. Review filled quantities and fees. An accepted order may remain entirely unfilled. Preview changes with `fills --dry` and `improve --dry`.

When a pending request resolves, the journal retains a `terminal_receipt` with the final status and available normalized amounts, including full fills. If a later response differs, or a subsequent resting list claims either ID, the correction is withheld. A conflicting observation can require manual review even if an earlier response appeared complete. Historical records without this field have no retroactive verification.

The legacy position database has its own exit tracker. A timed-out exit keeps its request marker until the search and order details agree. Both the request ID and the exchange order ID must be unique across current and archived orders. A fill can advance only within the earlier quantity bounds. A disappearing order needs a complete archive lookup. A price change or failed read during replacement, including the final read after cancellation, stops the replacement. Verify actual fills and fees separately. Legacy trade logs can still use limit prices and cannot substantiate realized account performance.

When reconciling a tracked exit, the position update and fill log share one SQLite transaction. A changed entry price, timestamp, quantity, order, fill baseline or failure count invalidates the snapshot. The next pass needs a fresh read. This protects local accounting only. It cannot coordinate submissions across different databases or establish ownership of a shared account. A market payout alone leaves the legacy settlement log's strategy unassigned. Its position label cannot prove a strategy earned that amount.

### Check an older settlement file offline

Run the fictional example first. For a private review, use a separate, stable copy of the toolkit's normalized settlement log.

```bash
kalshi-bot settle --demo
kalshi-bot settle --check-file /path/to/copy.jsonl
kalshi-bot settle --check-file /path/to/copy.jsonl --json
```

These options use no account, configuration, keys or network and write nothing. With **no options**, `settle` reads an account, appends to the local log and displays private details. Use a regular UTF-8 JSONL file of at most 8 MiB for the offline check. Make a copy outside any repository. Links, empty files and changes during the check require review.

The checker reports up to 12 issues by physical line number. Exit code 1 means review is required. A repeated identical record counts once. Different versions of one market identify both lines. Keep the original and compare the copies to the exchange statement, including fees and corrections. For a format error, look for a torn line, repeated JSON field, invalid encoding or an amount that changes during parsing. Use the account scope and cash checks below for other errors.

Even a clean result cannot verify completeness, origin, ownership, timestamps or account returns. Missing scope fields on an older log still need an independent check. Keep the source file and line references private.

### When a settlement can be linked

Each [settlement request](https://docs.kalshi.com/api-reference/portfolio/get-settlements) specifies primary subaccount 0. An omitted filter can include other subaccounts. Explicitly different subaccounts or exchange partitions stop this journal workflow. Positions, orders and whole-account risk still need separate review. An empty recent response says nothing about archived periods.

Review older logs against original receipts before upgrading. The original normalized format omitted scope. A row with no partition field cannot independently prove where it came from. Keep environments and account sources separate. A changed record for a previously observed market, including a revised settlement time, stops the append for reconciliation. Preserve both versions outside the working log until reviewed. Never silently replace the earlier result.

**Before upgrading a settlement log**, check that each saved entry has `ticker`, `count`, `held_side`, `result`, `cost`, `revenue`, `fee` and `pnl`. These four amounts in the local log use dollars. On the wire, the older `revenue` field uses cents. For a fictional win on 2.50 contracts in a [simple $1 binary market](https://help.kalshi.com/en/articles/13823844-portfolio-balances-and-positions), a wire payout of `250` cents becomes `2.50` in the log. Check the contract rules for other payouts.

Strict reads, new appends and summaries require payout minus cost minus fees to equal net P&L. Single-side binary rows must also match the expected $1 or $0 payout per contract. Mixed, void and scalar rows have no forecast score. A cash movement with no settled position, a missing amount or an unsupported payout stops the review. Keep the original statement and verify an isolated copy. Never fill a missing amount with zero to pass a check. The Python loader's non-strict mode is for recovery only.

When both sides have positive counts, the summary retains the dollars under `mixed`. The larger leg is descriptive only. These rows contribute no directional win, calibration or policy record. Some older rows have a win label based on the larger leg. Compare their original statement before resolving a disagreement. The summary separately excludes those legacy labels whenever `mixed_sides` is present.

For an individual [REST market](https://docs.kalshi.com/api-reference/market/get-market), the paper ledger and position tracker wait for `finalized`. A [determination may still be disputed](https://docs.kalshi.com/getting_started/market_lifecycle). The ticker must match, the settlement time must be after entry and no later than the observation, and a binary result must agree with any reported payout. A scalar result needs an explicit dollar payout. The NO side receives the complement. An explicit void without a payout can mark a paper refund. Verify a real refund against account records separately.

**Upgrade check.** Previously recorded results are preserved. Review older closes against the exchange, particularly those logged during determination or amendment. Paper timestamps use an explicit offset. Older SQLite positions use the machine’s local wall clock. Verify time zones after moving a database. An unchanged or missing row after an incomplete read is still unresolved.

The journal compares every new claim, including a single buy, with the settled position. It requires distinct order IDs, resolved buys on the held side, matching contract quantities and matching total entry cost. The comparison allows a billionth of a dollar for floating-point noise in historical averages. An extra purchase, partial close, price improvement missing from the journal, pending request, conflicting sale or two-sided settlement can prevent allocation. Check the original receipts. Keep a copy of the journal before any repair.

- `position_match` means one buy accounts for the position by those checks. A matching total alone cannot prove who traded. Review all fills, including earlier sales and replacement orders, before making strategy claims.
- `allocated_settlement` estimates each buy’s proceeds by quantity after subtracting that buy's entry cost. Multiple rows for the same event are correlated.
- `unassigned_settlements` in `learnings` and `improve` counts binary markets with journal buys still awaiting attribution. The policy can retain an unassigned settlement once as account evidence without the strategy forecast or method. A hypothetical hold on the opposite side cannot count as realized strategy P&L.

**How rounding works.** For new outcomes, the reviewer checks the binary payout, cost, fees and net amount together. It uses exact receipt costs for guarded buys. Each order's estimate rounds down to a millionth of a dollar, including for losses. Leftover millionths go to the largest fractional remainders, with ascending order ID breaking ties. This keeps every order's estimate stable when the file is reordered. In a fictional $1.26 net settlement, two entries may now receive $0.686667 and $0.573333. Those are estimates of the split. The statement establishes only the total.

Earlier versions rounded estimates to four places and assigned the accumulated difference to the final row. Existing outcomes are preserved. Review prior allocations separately before comparing periods. See the [permutation, small-loss and randomized checks](../tests/test_settlement_allocation.py).

Existing saved outcomes remain in historical summaries. Recheck them separately, especially those from earlier versions. Identical aggregate costs and quantities can hide offsetting trades. The order-source check is a separate diagnostic and never changes the journal or grants permission to execute.

The account-facing `edge` command, trading MCP edge tool and private `report` withhold a verdict when the supplied settlements reveal unresolved journal buys or a forward outcome lacks a recognized settlement source. Metrics remain visible for the scored sample. The exchange-facing score checks at most 300 recent settlements. The offline comparison uses the saved corpus. Neither can detect every missing trade, timestamp error or same-size replacement. A favorable sample cannot establish profitability or prove authorship.

Treat `report` as sensitive. It can read an account snapshot and include financial details. It writes a private Markdown file with owner-only permissions on POSIX, refuses unrelated files and symbolic links, and only replaces an earlier generated account report. The `--stdout` option sends the full report to the terminal. Keep those outputs out of chat, Git and public demos.

The account check does not reconstruct fills, verify the full cash ledger or enforce event-level limits. The app and other clients can change exposure independently. For any proposed order, a human should verify the contract rules, timestamp, side, quantity, limit, depth, total costs, break-even, worst loss, correlated exposure and expiry of the proposal directly on the exchange. Skip the order when evidence is missing.

The separate `brief` command exposes private data and can persist governor state. It pages through positions and resting orders, preserves fractional holdings and reports failed reads. Balance fields are null after an incomplete balance read. Treat all totals as incomplete when `read_errors` is nonempty. The agent’s whole-contract close helper rounds holdings down and can leave a fractional remainder. Verify residuals and actual fills directly.

### Portfolio page completeness

Adapters for paged positions, orders, fills and settlements must preserve the [response cursor](https://docs.kalshi.com/getting_started/pagination). An empty string marks the final page. Pass the next cursor unchanged even when the current page contains no rows. Missing, null, repeated or whitespace-containing cursors, and pages with an error field, require review. A match on an earlier page cannot establish that an order ID is unique. Reads limited to a recent window still cannot establish full account coverage.

Guarded purchases and single-position reductions can now stop on previously accepted replies. Update [custom adapters and fixtures](../CONTRIBUTING.md#simulating-portfolio-pages) to preserve the marker returned by the source. Never fill in a missing cursor on a real reply. Reconcile incomplete reads before acting.

### Interrupted daily orders

The daily example writes a private `intent` to `daily_orders.jsonl` in the governor runtime before calling the client. It saves the request ID, ticker, contract count and NO limit in cents. A confirmed refusal adds a `rejected` record. A usable exchange ID and initial fill count produce an `acknowledged` record. Acknowledgement alone does not establish final execution. The dry run does not write this file.

An interruption, an unclear response or a failed record write stops the batch. A later run refuses an incomplete log. If another cooperating daily worker changes the log during account checks, the older plan stops. This provides no protection across independent directories, other order paths or manual changes. A missing file is indistinguishable from a first run. Keep a private backup.

1. Stop the workers and preserve the source file. Inspect the most recent intent privately. Search all order history by `client_order_id`, including archived records. Verify the ticker, side, quantity, price, fills, fee, open remainder and current position. A missing resting order or one empty page cannot establish a rejection.
2. Only when the outcome is confirmed, restore the matching result on an offline copy. Each result has the same `client_order_id` and a timezone-aware ISO `at` timestamp. Use `state` of `acknowledged` with the actual `order_id` and fixed-point string `fill_count` as of review, or `rejected` with neither field for a proven refusal. Retain the evidence and review timestamp separately. Keep unresolved records pending.
3. Compare the corrected copy against the original and exchange, preserve the backup, then put the verified copy in the intended runtime with owner-only permissions. Rerun the read-only check. Never delete the log or switch runtimes to clear the flag.

### Which controls apply

Amounts in the account and sizing checks keep their exchange precision until a specific rounding decision. Cash and portfolio marks round down to cents separately. A held fraction cannot increase the number of whole contracts available to sell. The position cap rounds down and existing commitments round up after summing. Percentage limits compare exact ratios, including the boundary. Changing Python's decimal precision in another library should leave those decisions unchanged. See the [arithmetic checks](../tests/test_amount_precision.py).

- **Client.** The standard order client checks the governor and the cost of each buy. It requires a stable client ID, one whole-cent price on the chosen side and a supported quantity. See the [fixed-point field guide](https://docs.kalshi.com/getting_started/fixed_point_migration). The client alone cannot bound cumulative exposure from several orders or protect a different client. An ordinary sell can open opposite exposure. A loss-only halt permits a verified reduce-only IOC exit. A manual halt blocks both directions through this client.
- **Guarded orders.** The agent adds checks on existing holdings, resting commitments, available cash, price and the saved policy. Simulations use an isolated runtime. A live journal write can still fail after the exchange accepts a request.
- **Single-position closes.** [Read the execution status](MCP.md#how-to-read-a-close). Guarded closes record a price-limited reduce-only IOC before submission. The client rechecks net inventory after the risk decision. Resting commitments need unique IDs and consistent terms. A competing fill can still change the account. The exchange cap applies to the position, with no knowledge of individual owners. Keep mixed holdings under owner control.
- **AI example.** The launcher can tighten a configured cap to 3% and a Kelly multiplier to one quarter. The position manager limits projected use to 97%. Portfolio entries require a ten-point gross difference at the refreshed ask. The shared edge filter also requires the strongest configured or tier threshold after an estimated general fee, eight points by default. When size is unknown it uses the fee on one contract. Missing exchange marks in some legacy sizing helpers still trigger a cost-based estimate or $0.50 per contract. Never use these estimates as account marks.
- **Model input.** The structured decision prompt omits account size. News summaries discount low confidence and low relevance with a heuristic, preserving raw diagnostic means. Third-party models can still see questions, rules and other context. A heuristic forecast has no demonstrated calibration. Category scores are informational. Older manual exclusions that were indistinguishable from automatic exclusions may need to be confirmed again.
- **Entry prices.** For SQLite entries, the active one-dollar binary [market](https://docs.kalshi.com/api-reference/market/get-market) and [order book](https://docs.kalshi.com/api-reference/market/get-market-orderbook) must agree on the whole-cent ask and its full displayed quantity. The opposite bid supplies that ask. A smaller amount than requested, a higher price than evaluated or a change in displayed size skips the entry. The 60-second local window starts before the quote request and includes the balance read, SQLite claim and signing. Matching snapshots cannot guarantee a fill. Keep the actual partial fill and reconcile its fees.
- **Directional entries.** The SQLite path in `jobs/execute.py` saves an intent before submitting an IOC entry and stores [V2 execution details](https://docs.kalshi.com/api-reference/orders/create-order-v2) after submission. Check `entry_receipts` privately against the actual order and fill history. A pending or review receipt blocks new directional entries on either side of that market in the same database. Two workers cannot reserve opposing entries. The claim compares the original position, strategy and exit settings under the SQLite writer lock. A changed claim or a reused exchange ID can leave a receipt pending after submission. Reconcile it before retrying. Separate databases and manual orders remain outside the lock. Older paper runs also set `positions.live`. Neither that flag nor a strategy's planned allocation proves a trade occurred. The job does not launch another strategy on failure.
- **SQLite exits.** [Review interrupted requests](EXIT_RECEIPTS.md) before running an older tracker or changing a position. New sales save the reduce-only IOC request before dispatch. The tracker leaves older resting orders alone. Verified exits commit the receipt, remaining quantity and trade log together. Logged P&L is gross. A request ID does not confer ownership of a market.
- **Daily NO-side example.** Its separate three-point gross screen and heuristic probability cap remain experimental. It budgets the full face of existing resting orders and principal plus an estimated taker fee for each candidate, including in a dry run. Sizing uses position value alone, so an all-cash account can generate zero size. The SQLite IOC receipt path does not cover these bids, agent orders or outside orders. Review all order history separately.

The working-directory database, application logs, paper ledger and model budget trackers are separate from `KALSHI_RUNTIME_DIR`. A missing SQLite file is allowed for journal-only workflows. Check each actual launch directory. Keep logs private. They can include activity, prompts, filenames and exception messages. Use separate directories and databases for paper and live activity.

## Conflicting account evidence

An unreadable portfolio row can block a sale, an entry or reconciliation. A quantity in the current fixed-point field and a legacy count must agree when both are supplied. Check the market identifier, account partition, pricing units and [order direction](https://docs.kalshi.com/getting_started/order_direction) before resolving the discrepancy. The guarded entry cap can still use older single-count records. A resting order with no price is charged at full face value. A sale needs a verified holding and direction.

## Diagnostic privacy

REST reads require an HTTP 200 response with a JSON object. Duplicate fields, non-finite numbers, more than 64 nested containers, empty bodies or partial success responses stop the read. Reconcile the source before starting a fresh review. An incomplete snapshot cannot establish that holdings or orders are absent. When retrying a temporary outage, the client signs each authenticated read again.

The client automatically retries only reads. For an uncertain order creation it can look up the existing request ID. For another unconfirmed write, including cancellation, reconcile current and historical exchange records before deciding what to do next. A local refusal returns a reason code, for example `RISK_GATE_UNAVAILABLE`, `RISK_HALT: MANUAL_HALT` or `POSITION_CAP`. Inspect the private risk state for details. Error messages omit the operator's note, equity, position value and provider exception text.

In a fresh CLI process, short account and review commands send diagnostics to standard error. They leave `logs/latest.log` and the longer-running bot's log files alone. The bot's configured handlers keep UTC time, severity, a package source location when available, a limited set of fixed messages and common error types. Other messages show “Details withheld”. For a bug report, record the installed version, the source location and a minimal fictional reproduction.

WebSocket diagnostics omit raw frames, market names, close reasons, callback tracebacks and exception messages. Malformed JSON and duplicate fields are dropped before callbacks. A quiet stream cannot prove the account is flat. Reconcile holdings and fills independently after a disconnect.

Explicit command results, terminal output, prior logs, local ledgers and an embedding application's own handlers can still contain sensitive data. Check them privately. Never upload raw logs, credentials or trading evidence to an issue.

### Experimental quote monitor

The example market maker's optional monitor is read-only. A changed price or unverifiable reading flags an order for review. It never requests cancellation or changes the recorded order status. A later price cannot clear the flag. The comparison uses the last trade on the selected side and says nothing about available liquidity.

`active_orders` counts local `placed` records only, which can include simulations. `review_required_orders` counts flagged records. These are in-memory diagnostics. They cannot establish exchange exposure, ownership or pending commitments. Always reconcile all open orders, unresolved requests and fills independently. The example's market-discovery path remains experimental.

## Saved decision rules

The guarded buy path reads the local `edge_policy.json` before its risk check and verifies it again when reserving the intent in the decision journal. If the gate appears, disappears or changes in between, review the decision again. A damaged or linked file is unreadable. The legacy explicit override bypasses rules and can bypass an unreadable file. Keep it off. Independent clients, other journals and manual activity are outside this check. Changes after reservation cannot recall a submission.

Back up a consistent private copy of the runtime directory before an upgrade. `improve --dry` can read the account. It writes no trading records. `policy --demo` uses bundled fixtures only. `improve` uses a private temporary file, a cooperating writer lock named `edge_policy.json.lock` and an atomic replacement. A conflicting update stops the save. Earlier settlement or journal writes may already have succeeded. Inspect those files before rerunning. Keep lock files in place while any writer may be active.

New policies saved by `improve` retain a private fingerprint for each settled decision and each normalized settlement. This lets the next run distinguish added evidence from an edited, missing or substituted record even when the totals agree. Reordering intact records and editing free-form rationale are allowed. New evidence can lift an old block. A corrected payout, changed forecast or missing record needs a separate reconciliation. Inspect a copy and compare both versions against independent records. Preserve losses and explain corrections.

The stored fingerprints stay out of the command output. Keep the entire policy private. They detect changes to the local inputs and cannot verify who traded, establish complete historical coverage, authenticate a modified policy file or serve as a financial risk limit. Older gates lack this history and retain their count and method checks until their first successful update. Review the original records before that update. The comparison includes whole-account settlements that can affect category rules. Only decisions with recorded estimates inform calibration.

## Directional previews

The legacy bot pins the paired mode flags for its run, including child tasks. A paper run blocks exchange writes. If a mode check sees a conflict, the run stays blocked even after the flags change back. A task that outlives its run also loses write access. Keep separate environments and processes for different modes. This in-process check does not stop another program, certify an account allocation or recover an order already sent.

In the AI directional example, the immediate and portfolio paths now save only the first paper proposal per market to `entry_previews` in the working directory's `trading_system.db`. It contains the market, side, intended count, price in dollars and UTC recording time. Competing previews of either side share one slot. A preview cannot reserve a position, block a later real intent, claim a fill or generate a return. A non-void position suppresses a new preview. A new recording increments `previews_recorded` in the allocation summary. Execution and capital counters exclude previews.

Use an isolated private working directory for each environment. Preserve a consistent backup and stop old writers before upgrading. Initialization adds the table without reclassifying older rows. Do not delete, relabel or sell historical holdings based on their flag. Reconcile exact request, order and fill evidence and keep mixed inventory owner-managed. Paper mode still permits account reads and model charges. Use the [standalone paper runner](PAPER_SIGNALS.md) for a separate forecast ledger, second-quote checks and simulated costs.

## Sharing boundary

Keep simulated, paper and live results separate. Use generated examples for public walkthroughs. The [Kalshi Developer Agreement, section 3](https://kalshi-public-docs.s3.amazonaws.com/Kalshi-Developer-Agreement.pdf) limits API use and restricts sharing data or content obtained through it. Obtain written clearance for the intended use before sharing protected information. An aggregate chart or a delayed post alone does not establish permission. The tools here do not publish anything.

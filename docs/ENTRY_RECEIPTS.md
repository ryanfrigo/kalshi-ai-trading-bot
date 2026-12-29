# Directional entry receipts

Start with the [offline study](PAPER_STUDY.md). It needs no account. The portfolio bot is a separate application and can spend money.

## CLI confirmations

Spell out long options on `run`, `daily`, `trade`, `close` and `close-all`. The parser rejects abbreviated confirmations, policy overrides and strategy flags before opening a client. Update any local scripts that used prefixes. The [custom example](../examples/06_custom_bot.py) permits repeated previews only. Run its fictional mode with `python3 -SB -m examples.06_custom_bot --demo 1` from the checkout.

### Read the account summary

CLI and MCP `status` share the same [balance](https://docs.kalshi.com/api-reference/portfolio/get-balance) and [positions](https://docs.kalshi.com/api-reference/portfolio/get-positions) checks. They use the account scope of those requests. Neither tool identifies manual positions. Keep the output private.

The table covers **events with positive exposure**. It excludes events with zero exposure, including any gains or fees on those rows. One event can include several markets. An absent cost, fee or realized result appears as `unavailable` in the CLI and `null` in MCP. A missing fee on one row withholds the fee subtotal. Malformed amounts, duplicate events and incomplete pages stop the summary.

The display preserves supported fractional dollars when the corresponding whole cents agree. For example, $1.0010 in position value can appear alongside a 100¢ governor reading. These tools still require whole cents in the balance reply. Account requests are separate observations and may span changes.

### Distinguish a preview from a submission

The daily summary and its opening and closing records distinguish `requested_live` from the cycle's actual `live` mode. If the governor halts a requested live run, the cycle is a preview. A later stop can also prevent a live cycle from sending anything. Neither flag proves that any order filled.

The legacy `SafeCompounder` starts in preview unless explicitly constructed for submission. The constructor accepts only a boolean for `dry_run`. In `run()`, omitting the argument or passing `None` uses the configured mode. A submission override on a preview instance lasts one scan, even after an exception. A preview override switches the instance back to preview for future scans. Concurrent scans on one instance raise an error. Separate instances and processes still need coordination. A preview reads account data, so use the [fictional study](PAPER_STUDY.md) for offline work.

In the legacy compounder, `dry_run` identifies a preview. For compatibility, `placed` counts one plan per eligible ticker in a preview, and `total_deployed` is the total face cost at the requested limits before fees. A resting order can fill partially or never fill. The legacy `filled` counter counts whole contracts per response and can miss fractions. Reconcile by order ID before calculating spend, exposure or profit. Do not use the preview as an allocation check.

### Keep daily observations private

Opening and closing records now use `snapshots.jsonl` beside the risk governor. Set the same absolute `KALSHI_RUNTIME_DIR` for all readers and writers in a single environment. The former working-directory file `data/backtest/snapshots.jsonl` remains untouched. Keep that history separate until you have verified the account, timestamps and any duplicate runs. A library caller can still supply an explicit private path.

The collector reads the balance and every page of positions before writing. The `*_cents` fields match the governor. The accompanying dollar amounts preserve supported fractions of a cent. Each position keeps its signed side and positive quantity in contracts. A missing supplemental dollar amount is null. A missing end cursor, a new destination or a conflicting holding prevents a write.

New files are owner-only on POSIX. Writers lock a sibling file and reject links, shared file permissions, a missing final newline or a changed record. This checks the end of the file and the current observation. It cannot audit old lines, make exchange reads simultaneous or establish ownership. Back up both files with writers stopped. If the closing write fails, an order could still have been sent. Reconcile independently before repeating a run.

Run `python -m pytest -q tests/test_data_collector.py tests/test_snapshot_history.py` for the fictional examples.

## Python and MCP previews

The Python helpers `place_guarded_order` and `close_position` default to `dry=True`. The MCP tools `trade` and `close` default to `confirm=false`. Use literal booleans for confirmation, preview and policy flags. Strings such as `"false"`, numbers and null are invalid. Use JSON integers for contract counts and numbers for limit prices in dollars. A malformed request can raise an MCP validation error or return `ok=false`. Stop on either result.

### See what a policy changes

With Python 3.12 or 3.13, run `python3 -SB -m kalshi_toolbox.cli policy --demo` from the checkout. With the current source installed, run `kalshi-bot policy --demo`. No keys or saved records are needed. Add `--json` to inspect the inputs and reasons under `examples`.

The demo generates 26 fictional records. All three decisions have a YES warning. Only the category block stops the first. For the second, six forecasts averaged 92% and three won. The calibration rule lowers 92% to 50%. The third estimate falls outside that band and clears this one check. None of the three decisions sends an order.

Keep the example separate from account files. Its JSON includes `meta.fictional`. Guarded buys refuse a saved demo with `fictional_policy`, even with a policy override, and `improve` stops before fetching settlements. This marker cannot authenticate the origin or completeness of any other file.

### Find existing records before upgrading

The default decision journal, saved policy, settlements, learnings and private report now share the governor's runtime directory. Changing the terminal folder no longer starts a fresh journal. From a source checkout, the default directory is `data/runtime` at the package's project root. A wheel can resolve this under the Python installation. Set the same absolute `KALSHI_RUNTIME_DIR` for the CLI, Python and MCP. Keep that directory private and outside shared or tracked folders.

1. Stop writers. Back up the existing records, governor state, halt flag and audit file together. Check every previous launch directory, environment and installation.
2. Compare timestamps and reconcile pending requests, fills and policy history before choosing a directory. Never switch to an empty directory to clear a hold. The software does not move or merge any files.
3. With the intended configuration, inspect the active directory locally with `python -c "from kalshi_toolbox.agent.runtime import runtime_dir; print(runtime_dir())"`. Keep the path private.
4. If another set of records is visible under the launch folder or installation, the default helpers stop. A confirmed order can return `runtime_conflict`. A policy override cannot resolve a directory conflict. Preserve the originals and review them before resuming.

This check cannot discover an old folder elsewhere on disk. Custom library paths stay separate. The directional bot's database, provider cost ledger and exchange account each need their own checks. A shared local folder alone cannot isolate manual positions.

### Check the loss boundary

The governor uses cash plus position value in [the balance response](https://docs.kalshi.com/api-reference/portfolio/get-balance). A deposit, withdrawal, manual trade or new mark can move that number. It cannot measure a single strategy's return.

Both limits are inclusive. In a fictional account with a 300¢ baseline and a 33% daily limit, a 99¢ loss triggers a stop. The client checks the loss in integer cents against the exact decimal percentage. A display rounded to one decimal place can look the same on either side of a boundary.

The governor expects percentages greater than zero through 100. In settings, `max_daily_loss_pct` is a percentage and `max_drawdown` is a fraction greater than zero through one. A present invalid value triggers `LIMIT_INVALID`. Pass numbers, including for overrides. Strings, booleans and non-finite numbers are refused. An invalid equity reading cannot update either baseline. Default limits remain available for missing settings. Treat configuration and account scope as independent prerequisites for trading.

Run `python -m pytest -q tests/test_risk_governor.py tests/test_risk_gate_wiring.py` for the boundary examples. They use synthetic amounts and temporary state.

### Preserve baselines when restarting

Back up `risk_governor_state.json` and its sibling `risk_governor_state.json.lock` together, with writers stopped. The empty lock file stays after a normal run. The operating system releases the lock when the writer closes it. Keep all callers on the same version and private local filesystem. Writers that ignore this protocol can still interfere.

On first use a valid older state file without a lock is accepted. A **missing state file beside an existing lock** blocks the next update. A failed first save can leave this combination too. Preserve both files, stop writers and independently reconcile the original day opening, rolling peak and current equity before recovering. Never delete a lock to clear a halt. If the whole directory disappears, a local check cannot distinguish that from first use.

The saved object must contain only `date` in YYYY-MM-DD format and integer `sod_equity_cents` and `peak_equity_cents`. A date after the governor's current day, a peak below the opening balance, unknown fields, duplicate keys and amounts stored as text all stop the update. A legacy zero opening can adopt the first usable reading. A normal new UTC day updates the opening and carries the highest observed peak forward.

| Reason | What to inspect |
| --- | --- |
| `STATE_CORRUPT` | Missing or malformed prior data, date or machine clock |
| `STATE_UNAVAILABLE` | Another writer, a link, a changed file, permissions or a failed save |
| `STATE_CHANGED` | A governor balance request spanned a day or runtime directory change |

Without usable baselines and a positive current reading, `GovernorDecision.to_dict()` returns null for daily P&L, daily loss and drawdown. Check the halt reasons first. An account report omits those rows when the state cannot be verified. These safeguards do not reserve capital, verify the exchange clock or isolate a bot from manual activity. Run `python -m pytest -q tests/test_governor_storage.py` to rehearse the failures on temporary files.

### What a manual stop covers

The [client](../kalshi_toolbox/clients/kalshi_client.py) checks for `TRADING_HALTED` in the active runtime during the order checks and again after the delay before each submission. A file, even an empty one, stops both buys and sells. An unreadable marker, a dangling link, a changed runtime setting or a replaced runtime directory also blocks the request. Use a short, non-sensitive note. The governor may include it in local errors.

- Before the first attempt a refusal is `KalshiOrderNotSent`.
- Before a retry the outcome stays uncertain. Preserve the reservation and reconcile the previous attempt. Read-only lookups remain available.
- The legacy compounder stops its remaining batch on a manual stop, a client risk refusal or an unknown order outcome. Its error count includes the skipped remainder. It checks the flag even with a custom client. A custom client must still check its own delays.

The file check and network send are separate operations. A flag can arrive after the last check or appear and disappear between checks. The marker cannot withdraw an in-flight request or cancel resting orders. Stop workers and reconcile all existing activity before resuming. A new process or a changed installation can see a different folder.

### Check a proposed policy update

`kalshi-bot improve --dry --json` previews the update. It can request account settlements when configured. Keep the output private. A saved update records fingerprints of the settled decisions and the underlying settlement rows. It uses the decision fields that affect attribution or the rules, excluding free-text notes. These checks are local. They cannot establish order ownership, reconstruct a missing trade or authenticate a restored file.

| Preview field | Interpretation |
| --- | --- |
| `gate_kept=true`, `gate_reason=fewer_settled` | The sample shrank. Check for missing pages, journals and backups. |
| `gate_kept=true`, `gate_reason=history_changed` | An earlier input changed or disappeared. New rows cannot make up for it. |
| `gate_kept=false` | The history check did not find a loss. Review the proposed changes and unresolved orders separately. |

For example, five account settlements can survive the loss of the five journal entries that identified their research method. The sample still has five rows. The missing method evidence now prevents the update. Reordering intact rows or adding notes does not trigger a hold. Additional outcomes can still justify a change. A held run leaves the three files untouched. Per-row fingerprints stay out of the CLI's JSON output.

**Upgrade limit.** Older gates have no fingerprints. A valid saved count protects against a smaller sample only. Verify the original journal and settlement history independently before the first update. Preserve backups when correcting an old record. Never clear a hold by removing the policy file.

The update checks for concurrent edits and writes the policy last. Each file replacement is atomic. A crash can leave new settlements or journal outcomes with the previous policy. Inspect all three files, keep the originals and repeat the preview before resuming. A damaged record or a conflicting writer can stop the command with a nonzero exit.

### Carry a research method through a preview

Use `method` in Python or MCP and `--method` in `kalshi-bot trade`. This is a local research label such as `manual` or `workflow`. Keep its spelling consistent when grouping observations. It never goes in the exchange order and cannot establish ownership.

When the saved policy has any method block, the entry guard requires a label even for previews and overrides. An absent label returns `method_required`. A matching label returns `blocked_by_policy` unless explicitly overridden. Block checks ignore capitalization. Empty labels, surrounding whitespace and control characters are invalid. The guard checks the local policy file again when reserving a confirmed entry. If it changed during the account reads, `policy_changed` means the entry was withheld. Review the new gate and preview again.

### Set optional entry conditions

Python `place_guarded_order`, MCP `trade` and the CLI support these inputs. They can only restrict a request. The corresponding CLI switches are `--require-flat` and `--min-net-edge-cents`, with `--est-prob` for the latter.

CLI order limits must represent whole cents before conversion. Both `0.49` and `0.4900` are valid. A value such as `0.489999999999999999` no longer rounds up silently. Omit `--expires-min` for the default lifetime or supply a positive whole number of minutes.

- Set `require_flat=True` (JSON `true`) to skip the ticker if the guard sees **any** open position or resting quantity, including a fraction on the same side. A prior account preview can go stale. The guard reads the ticker again before sizing. The reads cannot lock out another trader. Use a separate allocation and reconcile independently.
- Supply `est_prob` for the chosen side, then use `min_net_edge_cents` to require a margin at the limit. This takes a whole number from 0 to 99. Zero means break even under the estimate. Omitting the condition leaves the previous behavior intact. A policy reduction can lower the probability. A calibration target above the submitted probability cannot raise it.

For example, assume a 50¢ limit and the general taker fee estimate. The estimated fee for one whole contract is 2¢. A five-cent margin therefore requires at least 57% for that side. A 56.8% estimate would cover the same margin on a single five-contract fill with a 9¢ fee. The guard uses the one-contract estimate even on the larger request, since sizing or execution may leave just one contract. It checks the submitted probability before any display rounding.

This check omits forecast costs and uses an estimated fee. Fractional or split fills and different series schedules can change the actual debit. Check [the applicable fees](https://kalshi.com/fee-schedule) and reconcile fills. None of these settings determines whether an account is suitable for automated trading.

### Prices and commitments

A buy at 0.29 keeps its 29¢ limit. A limit of 0.295 is refused. If you omit the price, the helper needs a whole-cent ask for a buy or a whole-cent bid for a sale. A limit may rest without filling. A holding of 2.75 supports at most two whole contracts before subtracting resting orders. An incomplete inventory read or a market response for a different ticker blocks the close.

The buy helper limits its estimate of the total debit to available cash and the remaining position budget. It uses the lower of the governor's equity and the subsequent balance reading. Disagreement between whole-cent account fields and the corresponding dollar fields at whole-cent precision blocks sizing.

A new buy reserves $1 of the position budget for each existing contract held or resting on the same ticker, including fractional amounts. This deliberately conservative reserve can exceed the original purchase price. A lower bid cannot reduce it. A holding or resting order on the opposite side blocks a buy with `opposite_exposure`. Missing end cursors, duplicate rows, inconsistent quantities and unidentified resting orders return `exposure_unreadable`. Review the account before trying again.

These checks operate on successive observations. A manual transaction or a second process can change the account between reads. The checks cannot assign existing contracts to an owner or prevent another writer from using the same budget. Keep shared accounts out of automated execution.

Look for `estimated_fee_cents` and `estimated_debit_cents` on a successful preview. With $20 cash and a larger position budget, 38 contracts at 50¢ cost $19 plus a 67¢ estimate. A 39th would exceed $20. The helper applies the [general taker formula](https://kalshi.com/docs/kalshi-fee-schedule.pdf) with a multiplier of one and reserves up to the next whole cent. Market-specific rates, maker fees, partial fills and [exchange rounding](https://docs.kalshi.com/getting_started/fee_rounding) can change the actual debit. Reconcile fills before using any cost in a performance statement.

These previews can read an authenticated account. Confirming a request can send an order. A boolean cannot establish user consent, prove who owns a position or enforce a dedicated allocation. Keep tools that can place orders disconnected from untrusted inputs. For experiments without credentials, use the [paper study](PAPER_STUDY.md).

### Read a Python or MCP receipt

A successful submission can leave an order resting. Check `order_state`, `fill_count` and `remaining_count` together. The returned `count` is the requested size after caps. The direct average price is on the strategy’s side in dollars. The fee field is the average per filled contract and can be missing.

| `order_state` | Interpretation | Journal action |
| --- | --- | --- |
| `not_sent` | This call could not reserve a request | Inspect `reason` for a prior pending order or a journal error |
| `resting` or `partial_resting` | A remainder is still working | Keep pending with its exchange ID and any confirmed partial fill |
| `filled` or `partial` | A final quantity is known | Record only that quantity at its acknowledged average |
| `unfilled` | Immediate order ended with zero fills | Void the entry |
| `review` | Missing or contradictory evidence, a recovered reply or an uncertain submission | Keep pending and reconcile the request ID |

A resting limit requires the filled and remaining quantities to add up to the request. Immediate-or-cancel orders require zero remaining. For new records the [read-only lookup](https://docs.kalshi.com/api-reference/orders/get-orders) checks terminal order terms, quantities, directions and reported fill costs. It preserves a pending record on a conflict, including a mismatch with a previous partial fill. Aggregate order costs only give a price estimate. For accounting, reconcile the individual fills, fees and any corrections separately.

New entries from these helpers use `unassigned` because the interface cannot identify the strategy or operator. Older entries retain their original labels.

### Recover a Python or MCP request

Confirmed calls using these helpers now write the client request ID, terms and a pending status **before** calling the order client. The default file is `data/runtime/decision_journal.jsonl`. A preview never creates a reservation. A pending entry means a request might have been sent. An interrupted process can also leave an entry for a request that never reached the exchange.

1. Stop writers. Keep the original directory private. Preserve any IDs returned by the caller, even if `journaled` is false. A later write can fail after the exchange has acknowledged the request.
2. For the default journal, an authorized operator can preview account reconciliation with `kalshi-bot fills --dry`. This command uses authenticated reads. Inspect the proposed changes privately. A local submission record alone proves neither a fill nor ownership.
3. Match the request against recent and historical orders, fills and fees. The read-only resolver requires matching terminal evidence. A missing order, failed lookup or contradictory quantity leaves the record pending. Do not infer rejection from elapsed time, retry an uncertain order or switch journals to clear a hold.
4. After verification, `kalshi-bot fills` can apply supported corrections to the default local journal. Reload and repeat the preview if another writer changed it. Preserve unresolved cases for independent review. No timeout clears the hold.

**Compatibility.** While an order is pending, including a resting limit, further confirmed calls using that journal stop with `pending_order` if they reach the submission check. Use one private, local journal for the controlled process. This lock cannot coordinate other order paths, other journals or a phone. It cannot reserve account funds.

The journal uses a sibling writer lock and atomic replacement. `load_journal` keeps readable rows for diagnosis. Writers refuse an incomplete or stale snapshot, linked files and storage failures. When using the library, pass the snapshot through the supplied reconciliation functions to `write_journal`. A plain list can initialize a missing journal only. These changes cover the Python helpers and MCP tools. The directional bot below has a separate database.

## Which records count

The immediate and allocated directional buy paths treat a proposed price as a ceiling. A paper run records a preview in `entry_previews`. An exchange attempt records its request ID and terms in `entry_receipts` before sending. The new tables are created on initialization. A row in either table is insufficient to claim a fill.

| Receipt state | Evidence | Local inventory |
| --- | --- | --- |
| `pending` | A request was reserved. The process may have stopped before or after dispatch. | Await reconciliation |
| `review` | Missing, malformed, recovered or contradictory evidence | Await reconciliation |
| `unfilled` | Explicit zero filled and zero remaining | Reservation voided |
| `rejected` | A local check refused the request before dispatch, or the exchange answered 400, 401, 403, 404 or 422. No order exists. | Reservation voided |
| `partial` | Positive fill smaller than requested, zero remaining and a valid average price | Only the filled quantity |
| `filled` | Requested quantity filled, zero remaining and a valid average price | Filled quantity at its average price |

The bot checks the [Kalshi V2 order response](https://docs.kalshi.com/api-reference/orders/create-order-v2). A direct result must identify the request, order, matching time, filled count and remaining count. A positive fill also needs the volume-weighted price. Both directions use the YES book. For example, a NO buy filled at a YES price of 0.59 carries a NO basis of 0.41 per contract. If an average fee is present, it is stored separately. A missing fee is unknown.

The estimate used in the balance check follows the general fee calculation in this repository. Rates vary by market. Verify actual fees from account records before reporting performance. This check alone cannot enforce a financial allocation.

## How the example bot sizes a cycle

The portfolio planner takes a YES forecast and a YES midpoint. A negative difference selects NO, so both the forecast and the price change sides together. For the selected side let `p` be the forecast and `q` the midpoint. The [binary Kelly calculation](https://theory.stanford.edu/~blynn/pr/kelly.html) gives `max(0, (p - q) / (1 - q))` before fees. A 45% estimate against 40¢ and its mirrored NO example have the same raw fraction. A forecast can be below 50% and still exceed the price.

**Fictional sizing example.** At 56% against 50¢, the raw fraction is 12%. With 50% confidence, a quarter multiplier, 30 days remaining and the normal regime, the ceiling is 1.5%. A 3% position cap leaves it at 1.5%. An average absolute correlation of 0.6 reduces it to 1.05%. One market has no correlation discount. The solver can spend less or nothing. A failed solver can still rank eligible markets within those limits. Invalid constraint inputs stop the plan.

**Upgrade impact.** The 5% minimum total is gone. Both paths honor the adjusted ceiling, the configured position cap, the planner's 30% single-market and 80% total caps, and the minimum dollar size after clipping. A duplicate market ID stops the batch. The reported aggregate Kelly metric now weights the raw fractions by the final allocations. Heuristic correlations and midpoint estimates can be wrong. Compare plans on fixtures before adopting a change. Check the current [executable quote](https://docs.kalshi.com/getting_started/orderbook_responses), available depth and costs separately.

The [balance snapshot](https://docs.kalshi.com/api-reference/portfolio/get-balance) has two different roles. The summary uses cash plus marked holdings for valuation. Only available **cash** is split between strategies, rounded down to cents. Fractions may leave money unassigned and cannot sum above 100%. The legacy bot currently requires integer cents for cash and portfolio value. Present dollar fields must agree at whole-cent precision. An unreadable balance or incomplete positions page stops sizing.

The recorded strategy limit and available cash both constrain immediate buys. The default opportunity helper has no immediate budget. To evaluate without making an entry attempt, omit the database argument.

### Recheck a planned entry at the ask

The example bot now requires the same **10 percentage points before fees** at the executable ask for immediate and planned entries. Previously the planned path accepted any positive difference. This change applies to the directional example only. The agent's optional net margin and a custom strategy's own admission rules remain separate.

Try a fixed forecast in an installed checkout. This call only reads the supplied fictional quote.

```python
from kalshi_toolbox.strategies.portfolio.directional_quote import directional_quote

book = {"market": {
    "ticker": "DEMO", "status": "active",
    "yes_bid_dollars": "0.4000", "no_bid_dollars": "0.5000",
    "yes_ask_dollars": "0.5000", "no_ask_dollars": "0.6000",
    "yes_ask_size_fp": "60.00",
}}
quote = directional_quote(book, ticker="DEMO", side="YES",
                          yes_forecast=0.60, budget_dollars=30)
assert (quote.quantity, quote.limit_cents, quote.estimated_debit_cents) == (57, 50, 2950)
```

At 50¢ the $30 ceiling buys 57 contracts for $28.50 plus an estimated $1.00. The next contract would take the estimate to $30.02. A NO ask at 59¢ against a YES forecast of 41% leaves exactly zero gross margin. Change the side to NO and set the YES forecast to 30% to try the 60¢ NO ask.

The helper raises `ValueError` on a rejected quote. It uses the [general taker formula](https://kalshi.com/docs/kalshi-fee-schedule.pdf) with multiplier 1 and budgets the total up to whole cents. Series exceptions, rounding across partial fills and model costs need separate analysis. It checks the [market response](https://docs.kalshi.com/api-reference/market/get-market) for a matching ticker, open status, consistent whole-cent asks and any reported size or closing time. An omitted size gives no assurance of liquidity. Missing closing times, stale quotes and simultaneous changes still need independent checks. Discovery skips known expired markets before paying for a forecast and checks the deadline again when the forecast returns.

**Historical replay.** The in-memory exchange derives the market status at the snapshot time. Read the original `close` from the strategy input. The simulated `get_market` response no longer repeats it as a wall-clock deadline. A missing or empty close in a legacy snapshot still means unknown. A malformed nonempty value blocks that row.

Immediate and planned entries share one in-memory budget per cycle. The bot reserves the proposed size at its limit plus the general taker fee estimate before submission. A failed paper save releases that estimate. A live attempt keeps it for the rest of the cycle, including a partial fill or an unclear reply. A plan that no longer fits is skipped.

This is a per-cycle check. It cannot distinguish manual cash, enforce a dedicated allocation across restarts, cover simultaneous workers or guarantee the applicable fee schedule. A separately enforced account boundary and reconciliation are still required for shared-account operation.

## Reading a cycle summary

A cycle reports **new activity**. To learn what you still own, reconcile your account separately.

| Field | Meaning |
| --- | --- |
| `directional_allocations`, `directional_planned_cost` | Number and estimated cost of optimizer suggestions |
| `directional_previews` | Newly saved paper entries, including immediate decisions |
| `directional_positions`, `total_positions` | Number of recorded directional entries from both paths. One partial fill counts as one entry. |
| `directional_exposure`, `total_capital_used` | Gross cost of those entries at actual quantity and average price, before fees |
| `market_making_previews`, `market_making_preview_notional` | Hypothetical bids and their cost if fully filled |
| `market_making_orders`, `market_making_exposure` | Acknowledged resting quotes and initial bid notional |
| `market_making_reviews` | Maker attempts requiring independent reconciliation |

Risk estimates describe the optimizer plan. A forecast in dollars and a forecast in percent cannot be combined directly. `portfolio_expected_return` and `expected_annual_return` are now `None`. Consumers should display “unavailable”. A zero entry count can coexist with a request awaiting review. Check the receipt ledger before resuming.

## Combining manual and automated activity

Before a directional buy, the bot asks for [positions](https://docs.kalshi.com/api-reference/portfolio/get-positions) and [resting orders](https://docs.kalshi.com/api-reference/orders/get-orders) on that ticker. Both reads must be complete and empty. Even a zero-quantity row is evidence of prior activity. The bot checks again after reading the quote and balance. Activity can still arrive after the last read.

The sync script labels imported holdings `manual_sync`. These rows remain visible to portfolio checks. The automatic exit scans skip them, including rows with an outstanding exit identifier. The script refuses to replace pending rows, unresolved receipts, tracked exits and open positions linked to an entry receipt. It still replaces other local rows and uses a midpoint for imported holdings. Never use that midpoint as proof of cost basis.

An old row without a label can have ambiguous provenance. Keep automatic trading off in a shared account unless independent controls can prove ownership and enforce the allocation. Direct commands such as bulk liquidation are outside these safeguards.

The local reservation must still match its original strategy and rationale when the bot claims it and when it records a reply. If ownership changes before submission, the buy stops. If it changes while a reply is in flight, the pending receipt remains for review. Stale cleanup skips owner-managed rows and checks the original terms and absence of a receipt in one database transaction. A local match cannot detect a trade on another device between exchange reads.

### How much can be priced?

Run the [read-only position report](../kalshi_toolbox/risk/position_report.py) with four invented holdings. It requires no account, network or packages in demo mode.

```sh
python3 -SB -m kalshi_toolbox.risk.position_report --demo
python3 -SB -m kalshi_toolbox.risk.position_report --demo --json
```

Half a YES contract at a bid of $0.4001 and one quarter of a NO contract at $0.61 have a combined bid value of **$0.35255**. Rounding each row to cents would hide detail. A third holding has a zero bid and the fourth quote failed. Both stay unpriced. Their reported exposure is **$1.36**. The subtotal covers only two holdings. A zero-bid market and a failed request count separately. Neither is proof of a loss.

With a configured client, `--equity` **replaces** `--demo` and requests authenticated [position data](https://docs.kalshi.com/api-reference/portfolio/get-positions) plus [market quotes](https://docs.kalshi.com/api-reference/market/get-market). Pass current equity in dollars for that same scope. Do not put private figures in shared shell history. The tool makes no order calls. It checks [fractional quantities](https://docs.kalshi.com/getting_started/fixed_point_migration), keeps all nonzero positions and rejects ambiguous inventory. A missing or unusable quote withholds that group's value and the overall bid total. `complete` describes quote coverage only.

**Changes for script users.** The [original script](../scripts/portfolio_risk.py) still works. Series names are masked unless you request `--show-families`. Treat even masked totals as private. Check `complete` before using `total_value_bid_marked`, which can now be null. `marked_subtotal` and `unmarked_exposure` explain why. The legacy cost and maximum-loss fields mirror reported exposure. Use `exposure_pct_equity` for concentration. A prefix can group unrelated dates and miss correlations across series.

A displayed bid provides an indication only. The tool does not check available depth, include resting orders or fees, verify ownership, reconcile external cash flows, or calculate realizable liquidation value. Quotes arrive at different times. Never use these totals as a statement of performance or authorization to trade.

## When a position or order list is incomplete

An exit needs both a confirmed holding and the resting orders against it. The single-ticker guards stop on a missing, malformed or nonempty [pagination cursor](https://docs.kalshi.com/getting_started/pagination), even when a page is short. They also stop on an error, an unrelated ticker, duplicate position rows or contradictory order directions. No partial page can establish that a reservation is safe to clear.

Inventory and remaining counts use integer hundredths of a contract, following the [fixed-point format](https://docs.kalshi.com/getting_started/fixed_point_migration). For example, a holding of 0.31 with resting sales of 0.10 and 0.20 leaves 0.01. If the exchange reports an amount with unsupported precision, the check fails. A second representation cannot override a malformed first one.

The exchange can change between reads. Even a complete page cannot establish which system owns a holding. Keep manual activity separate and reconcile independently before enabling any automation.

### Spot the missing order

Run `python3 -SB -m examples.02_account_brief --demo` from the checkout. The fictional account holds 0.01 NO. On the first pass, the second page of resting orders is missing. On the second pass, the reader finds an order on that same ticker. The loss check is clear in both cases. The demo reads no credentials and saves nothing. Omitting `--demo` requests a private authenticated read and can update the local governor.

CLI, Python and MCP `brief` expose the same result. Treat any `read_errors` as a stop. Earlier valid rows can still appear in a partial report. Preserve those for review. Keep all output private. A clean read still cannot establish whether a manual trader or another program placed the order.

- `cash`, `portfolio` and `equity` become null together when the balance cannot be verified. A genuine zero can appear alongside a governor halt.
- `positions[].count` retains hundredths. Missing supplemental amounts are null. Duplicate market rows are omitted and flagged.
- The reader follows both position and resting order pages. Each resting order needs a unique ID, an unambiguous direction, price and positive remaining amount. A repeated ID removes both copies. Distinct orders on the same ticker are valid.

### Read several account pages

Use the shared [account reader](../kalshi_toolbox/utils/account_pages.py) to check a complete list. It calls the supplied async reader with the same filters on every page. The first cursor is `None` in Python. The client omits it from the request. Subsequent tokens must be passed back unchanged. An empty **string** ends the list. A short or empty page can still point to another page.

```python
from kalshi_toolbox.utils.account_pages import fetch_all_pages, inventory_units

async def read_inventory(client):
    rows = await fetch_all_pages(client.get_positions, "market_positions")
    return inventory_units(rows)  # signed hundredths of one contract
```

The reader requests 200 entries per page and accepts a maximum of 50 pages. [Positions](https://docs.kalshi.com/api-reference/portfolio/get-positions) count events, so one page can contain more than 200 market rows. A missing or malformed cursor, repeated token, null list, explicit error or page beyond the cap invalidates the read. Test clients must include `"cursor": ""` on the last page. Consumers still need to check the fields they use. Inventory validation rejects missing or inconsistent fixed-point quantities and duplicate tickers.

The CLI, MCP status tool, portfolio scripts and legacy compounder use this reader. The compounder now stops if it cannot verify existing exposure. The separate emergency close command can still act on readable positions from earlier valid pages, reports failure for incomplete coverage and never uses a row from an error response. Its scope includes manual positions and positions held by other systems in a shared account. Do not use it to isolate a bot.

Check account scope before comparing [orders](https://docs.kalshi.com/api-reference/orders/get-orders) with positions. An unrestricted key can see all subaccounts by default on the orders endpoint while the positions request defaults to the primary account. Pagination does not reconcile these scopes, time differences between reads or ownership.

## Check order terms without sending anything

Use `build_order_v2_payload` for an offline translation. It creates a dictionary and never opens a connection. From an installed checkout, inspect a fictional NO request.

```python
from kalshi_toolbox.clients.kalshi_client import build_order_v2_payload

body = build_order_v2_payload("DEMO", "example-only", "no", "buy", 1.25,
                              type_="market", no_price=40)
assert body["count"] == "1.25"
assert (body["side"], body["price"]) == ("ask", "0.6000")
assert body["time_in_force"] == "immediate_or_cancel"
```

The principal at the limit is 1.25 × 40¢ = 50¢. The [V2 order book](https://docs.kalshi.com/api-reference/orders/create-order-v2) quotes the YES leg on both sides. The client uses the requested NO cost when checking the cap. The comparison uses the serialized quantity and exact percentage, including equality. It excludes fees, existing holdings and other commitments. Reserve those separately and verify the market supports the quantity and tick size.

**Compatibility.** This legacy interface accepts a single integer price from 1 to 99 cents for the selected side. For 40¢, supply `40`. Passing `0.40`, `40.0` or both prices raises an error. Sub-cent prices are unsupported here. Counts accept positive Python integers or floats with at most two decimal places. An extra decimal now fails even when rounding down would have fit. Never round up to clear a refusal.

Use `market` for a priced immediate-or-cancel request or `limit` for a resting request. An optional expiration takes positive whole Unix seconds on a limit order. A reduce-only exception forces immediate-or-cancel and omits expiration. An unknown order type cannot default to a resting request. Each submission needs its own valid client order ID. Invalid local terms raise `KalshiInvalidOrder`, both a `KalshiOrderNotSent` and a `ValueError`.

Run `python -m pytest -q tests/test_order_terms.py tests/test_reduce_only_exit.py` to check the boundaries with fake exchange calls.

## Resolving uncertainty

### Recovering a request after a timeout

Keep a fresh `client_order_id` with the intended order **before** calling `KalshiClient.place_order`. Use a new UUID for each intent. Never reuse the ID. Although [Create Order V2](https://docs.kalshi.com/api-reference/orders/create-order-v2) permits omission, this client now requires a valid ID for every submission, including direct calls. The legacy payload formatter alone still permits an empty ID. A missing or invalid ID at submission raises `KalshiOrderNotSent` before a request goes out.

After a timeout with uncertain delivery, a duplicate response, a server error or an unreadable success response, the client looks through [current orders](https://docs.kalshi.com/api-reference/orders/get-orders) for that market. It needs a complete search within ten pages and one match on request, ticker, book direction, original quantity and limit. Repeated order IDs, contradictory account or exchange scope, partial history or an unreadable match leave the outcome unknown. Omitted scope on the request cannot verify a returned nonzero subaccount or exchange index. Reconcile such accounts separately.

The `recovered_by_client_order_id` marker identifies a lookup result. Check the order, all fills, remaining quantity, fees and ownership independently. The legacy compounder stops the batch on this result. A missing match is never permission to resend. A direct HTTP success also needs a separate fill check. A connection failure before delivery or a rate limit can still retry the same request.

### Keeping holds across runs

The scheduled job initializes its database and checks its original mode before opening clients. It runs the selected strategy once. A job exception ends that attempt and releases the clients. The compatibility entry point uses the same job. There is no second strategy run on failure. A scheduler can still start a later cycle, so stop workers when evidence is missing.

A pending or review receipt prevents another directional buy against that database. A fresh scan, an empty inventory snapshot or a restarted process cannot establish whether an earlier request was filled. An order ID alone also leaves the request unresolved.

1. Stop workers using the directory. Keep all evidence local. Do not submit another order to test the connection.
2. Reconcile the saved request ID against the original order, all fills and any settlements. Check terminal state, counts, price, fees and ownership, including activity from other systems. Include [archived orders](https://docs.kalshi.com/api-reference/historical/get-historical-orders) when appropriate.
3. Treat unresolved requests as potential exposure. A human operator must reconcile ambiguous claims before resuming. No automatic reset is provided.

A private read-only diagnostic can count states without exporting order identifiers.

```sql
SELECT state, COUNT(*) AS requests FROM entry_receipts GROUP BY state;
```

These checks cover the directional entry helper. Market making, manual orders, exits, direct client calls and older databases require separate verification. A recorded fill does not prove that all inventory in a market belongs to this bot. Do not use shared inventory for automated exits without independent ownership evidence.

## When an exit times out

Automatic exit jobs that share a SQLite database now reserve a sale before contacting the exchange. Each worker checks the original position, ownership fields and prior fill count under a write lock. Only the winning worker can write its `coid:` request identifier and proceed. A process interruption, even between saving the request and sending it, leaves the position on hold. A hold can mean nothing was sent.

The direct response needs the matching request ID, an exchange order ID, the quantity filled and the quantity remaining. A resting remainder stays tracked. A partial immediate-or-cancel fill leaves only the unsold contracts open. A verified zero-fill cancellation releases the reservation. A fill log and the position change commit together. Replaying the same callback or reading the same cumulative fill from two workers should produce one log entry. A reported average uses the YES book, so a NO sale uses the complementary price. Without an average the direct log uses the submitted limit as an estimate. These logs are before fees.

This check covers the automatic exit jobs in [execute.py](../kalshi_toolbox/jobs/execute.py). Independent databases, maker orders, bulk sales, manual orders and external tools can still conflict. A local reservation cannot establish who owns the contracts, enforce an allocation or control exchange inventory. Use isolated paper data when testing changes. Run `python -m pytest -q tests/test_exit_claim.py` for the crash and competing-worker cases.

An uncertain exit can leave a pending request identifier on the local position. The reconciler searches [current orders](https://docs.kalshi.com/api-reference/orders/get-orders) and [archived orders](https://docs.kalshi.com/api-reference/historical/get-historical-orders). A missing result, duplicate match, incomplete response, conflicting direction or repeated cursor keeps the hold in place. Keep workers stopped during independent reconciliation. An empty search alone cannot justify a second sell.

A match leads to a [single order check](https://docs.kalshi.com/api-reference/orders/get-order). A definitive 404 permits an archive lookup. The bot checks the stored order identity, market, readable price and cumulative quantity before updating the local position. It refuses a replacement on contradictory evidence. The order price is a limit. A fill-level record with actual prices and fees is still needed to measure returns.

The AI journal uses the same read-only lookup for uncertain orders. A missing order stays pending. A single terminal match with a valid zero-fill cancellation or expiry can be voided. Duplicate request or exchange order identities prevent assignment. For newly recovered fills, `price_source` distinguishes an average inferred from costs (`fill_cost`) from an order limit (`order_limit`) or a local fallback (`journal_limit`). Limit prices are estimates. Leave these out of execution-quality claims until checked against fills.

## When a market stops trading

The tracker and signal ledger wait for `finalized` in a [single-market response](https://docs.kalshi.com/api-reference/market/get-market) with the requested ticker. A market can stop trading or announce a result before the [dispute window closes](https://docs.kalshi.com/getting_started/market_lifecycle). The tracker leaves provisional results open. It also skips stop-loss and profit-taking orders when tickers conflict, bid fields disagree or the two bids cross.

A finalized YES or NO result gives the binary payout. A contradictory settlement value blocks it. A scalar result also needs a valid YES settlement value in dollars. For example, a YES value of 0.3000 pays 0.7000 per NO contract. Unrecognized outcomes stay open. The legacy signal ledger treats an explicit final `void` without a payout as a simulated refund. A position with an unverified exit stays open until reconciliation.

The tracker records the trade log and closes the local position in one transaction after checking its original ownership and remaining quantity. A later worker cannot book that position again. A local payout is an estimate until independently matched to the account statement. The [standalone paper study](PAPER_STUDY.md) still uses only finalized binary outcomes with timestamps and confirmed values.

## Maker quotes

Treat the maker as experimental. Its analysis expects a flat market fixture. The live market envelope, maker inventory reconciliation and shared-account ownership are unresolved. Keep it off on shared accounts.

Paper bids report `quotes_previewed`, `preview_markets` and `preview_notional`. They have no exchange ID or placement time and never enter the order monitor. The notional uses the same whole-cent bid rounding as the order builder.

The maker counts a quote in `orders_placed` only on a matching direct acknowledgement with zero filled and the entire quantity remaining. `total_exposure` is the original notional of those bids. `active_orders` counts the last locally tracked quotes and can be stale. Neither counter establishes current inventory. The advisory monitor cannot cancel or replace orders.

A filled, partial, recovered or ambiguous reply requires reconciliation. `orders_for_review` stops the rest of that batch. This veto is in memory. A restart or a subsequent cycle cannot resolve the earlier attempt. Check orders and fills independently before doing anything else.

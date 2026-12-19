# Reviewing an interrupted SQLite exit

This page covers the legacy position tracker in [jobs/execute.py](../kalshi_toolbox/jobs/execute.py). It uses its own local database. The guarded journal, bulk commands, outside orders and other programs have separate records. Reconcile the whole account independently. Never use this job as an ownership check for a shared account. Even a matching position size and a successful entry cannot exclude later manual trades.

## Before an upgrade

Stop every writer and preserve a private, consistent database backup. Test the migration on an isolated copy first. Do not downgrade a working database or mix old and new writers. The schema adds a nullable `positions.exit_request_id`, separate `exit_receipts` and `exit_fills` tables and a `fill_evidence` field on each exit receipt. It cannot reconstruct orders sent by older versions. The legacy `positions.live` flag was also used by simulation.

**SQLite entries also changed.** Directional candidates now reserve the market across both sides. An unresolved request can block a new entry even after its position row disappears. If you call `DatabaseManager.finish_entry` directly, partial and full fills require the original proposal as `expected=` and the submitted whole-cent `limit_cents=`. A different proposal or conflicting receipt leaves the original claim for review. An order can fill while the local commit fails. Never send it again on the strength of a false return value.

**Existing exits can remain open.** Previous versions could cancel an older resting order and try to replace it when a lower exit price was requested. The sale helper now stops at any stored exit ID, including a pending marker. It cannot determine who owns that order. A stop or profit threshold can therefore pass without a new sale. Keep the position under owner review. Verify outstanding orders, history, fills and remaining inventory independently. A missing reply or an unrelated price change cannot establish that the old order is gone.

## When another market stops

One unresolved order now holds **all new SQLite entries and exits sharing that file**. A second market can draw on the same cash. A new sale can also conflict with an older request. The hold covers pending or review entries, pending or resting exits, and outstanding or inconsistent position references. It includes legacy orders that have only a stored ID. A protective sale may therefore be skipped. Review open exposure promptly.

The bot checks the whole ledger inside the same SQLite write transaction as each new claim. A competing writer cannot pass the check while the first claim is unresolved. A confirmed refusal, nonfill or terminal fill can release that request. Partial fills still require checking the remaining position. A restart, elapsed time or a flat snapshot cannot settle a missing response.

Keep the file and its evidence intact. Review a consistent copy with `kalshi-bot checkup --database COPY` and reconcile original requests, order status, fills, fees and the entire account privately. Existing reconciliation and read operations remain available. An uncertain entry can require manual investigation. There is no automatic unlock. Never delete a row or switch databases to clear a warning.

The check only coordinates callers using this SQLite path and these claim methods. Separate journals, direct clients, other programs and manual activity remain outside it. It provides no account-wide allocation, ownership proof or authorization to trade.

## When the running bot stops sending

If an exchange write has an uncertain response, the example bot revokes writes in that run, including work already queued by sibling tasks. It does this before the first order-history lookup. The bot can still read. A matching order ID alone cannot establish the remaining budget or remove this stop. A request already sent could still fill.

A definite refusal is different from a timeout, conflicting ID, interrupted request or unreadable acknowledgment. Never resend a request just because the connection ended. Verify the exchange record before considering a new run. The in-memory stop ends with that run. SQLite holds survive it. Independent clients outside the run need their own controls.

An interrupted or unconfirmed local write also stops the run. The bot skips remaining allocations and future trading cycles. If you use a custom database adapter, `begin_entry`, `finish_entry`, `begin_exit` and `finish_exit` must return the boolean `True` only after committing. Previously `finish_entry` returned nothing. A successful commit confirms the local record. The receipt itself can still say `review`, which keeps the hold in place.

## Gross price thresholds

The profit and stop helpers compare a held-side bid to the entry price times one plus the signed threshold. They use the same exact comparison in preview and live modes. At a 40-cent entry and a 20% profit target, a 48-cent bid qualifies. A sell limit below 48 cents could give back part of that gain. The old profit path discounted its floor by 2%. The new limit preserves the triggering bid. Fees can still turn a gross gain into a net loss.

Both helpers check the price and displayed quantity against fresh depth before recording a request. A missing or stale quote, conflicting sizes or a price between whole cents can leave a position open. The live request cannot exceed the matching displayed quantity or the available holding. A stop is a condition for an attempt. It cannot guarantee a maximum loss. The `orders_placed` counter records accepted receipts and can include a zero fill. Check the remaining position and fees separately.

Position-specific and time-based exits use the same depth check. The tracker interprets older naive timestamps as local wall time and compares elapsed time in UTC. Derived defaults preserve an explicit holding period. The SQLite claim compares the original position, confidence and stored targets under the writer lock. An intervening edit can therefore stop the request.

Final settlement follows a separate path. An eligible payout can be zero even when there is no book. The tracker checks the market identity, final outcome and settlement timestamp, leaves unresolved exits open and calculates gross proceeds before recording the result. It assumes a one-dollar contract if the notional is absent. A conflicting ticker, notional or legacy cent payout leaves the position open for review. Reconcile actual settlement fees and receipts independently.

## Account-wide command

`close-all` reads the account even in preview mode. Its scope includes **every holding**, including manual trades and other systems. Keep it out of unattended workflows and shared accounts. A request can realize a loss. The command has no persistent execution journal and cannot establish who owns inventory.

The initial [positions listing](https://docs.kalshi.com/api-reference/portfolio/get-positions) must be complete. A missing final cursor, unreadable row, repeated ticker, incompatible account scope or conflicting count blocks the whole attempt. The command previously continued with partial inventory. Even a complete listing can change during review.

Both preview and live modes compare the active binary [market quote](https://docs.kalshi.com/api-reference/market/get-market) with the best held-side bid in a [fixed-point book](https://docs.kalshi.com/api-reference/market/get-market-orderbook). Price and displayed size must agree. A sub-cent bid, mixed legacy book, expired quote or missing size skips that market. If the displayed size covers only part of a holding, the request is capped and the command reports an incomplete result. Displayed size can disappear.

The live option now requires each request to be a price-limited [reduce-only immediate-or-cancel order](https://docs.kalshi.com/api-reference/orders/create-order-v2). Unfilled quantity cannot become a new resting order. Existing orders remain untouched and may change exposure later.

The old `Placed` count could include an acknowledgement without a fill. `Full receipts` counts only complete matching responses covering the listed quantity. A partial execution, zero fill, smaller available holding or unverifiable response gives exit code 1. A local veto or ambiguous submission stops further attempts. Check the exchange for fills, fees, positions and open orders before taking any further action. Never rerun the command to resolve an unknown outcome. A successful response cannot establish that the account is flat.

## Check a database copy offline

Use an inactive, consistent SQLite backup made after stopping every writer. Preserve all original files, including sidecars. Never delete a write-ahead log to make a check pass.

Some SQLite builds [keep a shared-memory file and write-ahead log after close](https://sqlite.org/walformat.html). The checker still holds a copy with an empty `-wal` or a remaining `-shm`. A hold alone cannot tell you whether a writer is active. After confirming all writers have stopped, use a trusted backup utility based on [SQLite's backup API](https://sqlite.org/backup.html) for a separate, consistent file. Copying only the main database can omit committed records. If the backup still has sidecars, keep it under review.

```bash
kalshi-bot checkup --database /path/to/copy.db
kalshi-bot checkup --database /path/to/copy.db --explain
kalshi-bot checkup --database /path/to/copy.db --explain --json
```

With `--database`, the command reads **only this copy** and skips the account, settings, runtime and network. It performs no migration, repair or order operation. It prints fixed review codes. Exit code 1 means review is required.

| Code | Checks |
| --- | --- |
| `database` | The named copy must exist, have the expected tables and remain stable. Links, journals and WAL sidecars require separate review. |
| `entries` | Review request identity, order status, quantity, limit, execution price and fees. Account mode also uses this code for an unreadable default database. |
| `exits` | Review pending and resting exits, position references, reused IDs, quantities, gross proceeds, fees and any saved fill details. |

### Find the first failed check

`--explain` gives one reason for each flagged section. It requires `--database COPY`. Omitting the copy stops the command with exit code 2 before any account read. With `--json` it adds a `reasons` object keyed by the existing issue codes. For example, a fictional copy has a missing purchase fee and inconsistent sale quantities.

```json
{
  "scope": "local_receipts",
  "coverage_verified": false,
  "review_required": true,
  "issues": ["entries", "exits"],
  "reasons": {"entries": "entry_fee", "exits": "exit_inventory"}
}
```

| Reason | Evidence to check privately |
| --- | --- |
| `copy_unavailable`, `schema_incomplete` | Check that the copy is stable, readable and contains all required tables. An unstable copy invalidates all findings. |
| `entry_pending`, `entry_review`, `exit_pending` | Trace the original order and its fills. An unknown outcome can still include an execution. Never resend it as a test. |
| `exit_resting`, `exit_reference` | Match open orders, earlier exit references, partial executions and remaining inventory. |
| `entry_identity`, `exit_identity` | Check position links and whether orders or request IDs were reused. |
| `entry_fee`, `exit_fee` | Obtain the original fee. Never assume a missing fee is zero. |
| `entry_record`, `exit_record` | Compare order terms, state, fill amounts and fees with the original evidence. Check column compatibility too. |
| `entry_position`, `exit_inventory` | Compare side and cost basis, then trace the remaining quantity after each sale. |
| `exit_fills` | Check the individual fill records and their links, totals and fees. |

These codes describe the first failed check in each section of **one snapshot**. More problems can coexist. Keep backups and evidence private. Even an empty `reasons` object cannot prove coverage, ownership or permission to resume.

### Follow the remaining contracts

Consider a fictional purchase of 10 contracts and sales of 2.25 and 1.50. The second sale must start from 7.75 contracts and the open position must contain 6.25. Two different order IDs cannot both sell from an unchanged ten-contract position.

The checker groups receipts by local position ID and checks the market, held side, entry basis and original position time. It starts with the recorded entry fill if present. Otherwise it can only check continuity from the first recorded exit. Within one recorded second it tests the largest starting quantity first and includes zero fills before reductions at the same quantity. This checks whether the amounts can fit together. It cannot recover the exchange's exact sequence within that second.

The position cache can replace closed rows. A later position on the same market has its own ID. A closed row can retain a historical quantity after a sale or settlement, so only an open row supplies a current balance. Missing older activity, manual adjustments and settlements still require independent evidence. Keep any discrepancy under review.

### Check individual fills

When the tracker saves individual fills, it stores their row count and a SHA-256 checksum with the receipt in the same transaction. A later reconciliation verifies the saved set before adding more fills. Reordered pages are fine. A changed fill identifier or the loss of **all** saved rows requires review, even when the totals still agree.

| `fill_evidence` | What the checker can verify |
| --- | --- |
| `v1:…` | Compare the saved rows with the recorded count and checksum, then check the amounts against the sale. |
| `aggregate` | This path has no saved individual fills. Check the receipt totals and obtain the original fills separately. |
| `legacy` or an older schema | Check any rows still present. An empty set cannot establish whether details were previously saved. |

The checker reads old copies without upgrading them. Initialization labels pre-existing receipts `legacy`. It cannot create missing evidence. The checksum catches local changes while the receipt survives. It cannot authenticate the database, detect someone rewriting both sides of the check or prove exchange coverage.

An exact duplicate can still represent an invalid second claim. Only one request can claim an exchange order. A final receipt with a fill requires fees, including an explicit zero when appropriate. Confirm missing evidence from original records. A direct acknowledgment may contain only aggregate amounts. A clean check cannot prove that every individual fill was saved or that any activity belonged to a particular operator.

Without `--database`, `checkup` reads the configured account and reviews an optional `trading_system.db` in the launch directory. This file may differ across working directories. Use `history --check --database /path/to/copy.db` separately to inspect recorded trade rows.

## How to read an exit

New tracker sales use a whole-cent price floor and request [reduce-only immediate-or-cancel execution](https://docs.kalshi.com/api-reference/orders/create-order-v2). The tracker saves `ioc=1` **before dispatch**, even if the exchange never sees the request. This records the instruction. An order ID alone cannot establish execution. An old pending row with no saved restriction remains subject to the older reconciliation rules.

For example, an attempted sale of 10 contracts can fill 2.25 and leave a 7.75 holding. An immediate-or-cancel sale leaves no new resting order for that 7.75. Each tracking pass skips a second sale for a market it has already reviewed for an outstanding exit or attempted to sell. A later pass or another process can still act. Never rely on this local rule for account-wide coordination.

| State | What the tracker knows |
| --- | --- |
| `pending` | A request was saved before the order call. It may never have left the process, or it may already have traded. Reserve its full possible exposure. |
| `rejected` | A typed local refusal or definitive exchange rejection. A timeout, duplicate ID or generic exception cannot establish this. |
| `resting` | An older exit has a verified order ID and positive remaining count. A new IOC reported as resting stays pending for review. |
| `terminal` | No outstanding quantity on this order. The position can still have contracts if the order was smaller than the position, partially filled or unfilled. |

`positions.exit_order_id` holds `coid:` plus the request ID while dispatch is unresolved, then the exchange ID while an order rests. The latest request ID stays on the position even after resolution. That prevents a stale worker from submitting again after another worker clears the hold. Each new attempt also competes for a single active ledger row per market.

A [direct reply](https://docs.kalshi.com/api-reference/orders/create-order-v2) must match the request ID, order identity, terms and fill quantities. A sale needs an execution price on the unified YES book. A NO sale uses its complement. The tracker records the actual filled quantity and the corresponding **gross** proceeds. `fees` stores the per-contract fee multiplied by the filled count when reported. Empty fees are unknown. The trade log records gross P&L and observation time. It cannot establish the net result, exact fill times, order ownership or attribution. Reconcile exchange fills, entry fees, exit fees, corrections, cash flows and open positions before reporting performance.

The receipt and fill tables preserve decimal text. The older trade log stores approximate floating-point prices and gross P&L. For a sale at several prices, the tracker divides the total proceeds by the filled quantity only when constructing that display entry. Inspect the exact receipt totals when reconciling a statement. The [rounding tests](../tests/test_receipt_precision.py) exercise both sides under a host application with just one digit of decimal precision.

## What a restart can verify

**Earlier exits with a stored ID only.** Before shrinking a position or clearing the last hold, the tracker checks order details on both sides of its [recent](https://docs.kalshi.com/api-reference/portfolio/get-fills) and [archived](https://docs.kalshi.com/api-reference/historical/get-historical-fills) fill reads. It groups fills by timestamp and skips the previously recorded quantity only when it ends at a whole group boundary. It derives the new gross proceeds from the remaining executions. A price limit cannot establish proceeds. Missing history, changing details or an ambiguous split keep the order on hold. These older rows lack the original saved terms and per-fill ledger. Review previously booked amounts separately.

An adapter must return `reduce_only_ioc=true` on a direct acknowledgement of a new exit. [Order history](https://docs.kalshi.com/api-reference/orders/get-order) may omit the original create flags. The tracker checks any flags it receives, preserves the saved instruction and still requires terminal quantities with no remaining contract on a new exit. It cannot independently reconstruct omitted conditions.

On a tracking pass, requests with a durable ID use a [GET-only review](../kalshi_toolbox/jobs/exit_review.py). It cannot place, replace or cancel an order. The surrounding legacy tracking job can submit orders in live mode. Never launch that job to inspect a private database.

The reviewer explicitly requests the primary subaccount. It checks both current and archived order lists for the same client ID and a single exchange ID. It reads the order before and after paging the fills. Only a definitive 404 permits an archived detail lookup. Current fills use the order ID filter. The historical endpoint uses a market filter, so unrelated orders are excluded locally. A missing cursor, failed request, material change, conflicting copy, bad timestamp, excessive page count or missing economic evidence keeps the order on hold.

Individual fills must match the request window, market, order, direction and limit. The previous partial sale must match the beginning of the fill history, including the amount and any known fees. Fills with an identical timestamp are considered together. The tracker cannot choose a favorable ordering within a tie. Matching copies across datasets count once. Previously saved fills cannot disappear or be replaced with a different ID of the same value. Only the increase in confirmed proceeds and contracts reaches the gross trade log.

This is a conservative consistency check. The exchange can change between reads. A local clock discrepancy or precision difference can withhold a genuine sale. The lookup is bounded to ten current order pages, five archived order pages and five pages per fill source. It cannot prove completeness beyond the provided pages or exclusive ownership. Earlier records with no durable request ID require separate review.

## When a request needs review

1. Stop further submissions. Keep the original working directory and all ledger rows. Never delete a hold or resend to test whether the first order succeeded.
2. Compare the original request ID with [current orders](https://docs.kalshi.com/api-reference/orders/get-orders) and [archived orders](https://docs.kalshi.com/api-reference/historical/get-historical-orders). An empty search cannot prove rejection.
3. Compare the exact exchange order ID with [current fills](https://docs.kalshi.com/api-reference/portfolio/get-fills) and [archived fills](https://docs.kalshi.com/api-reference/historical/get-historical-fills). Verify every page, market, partition, direction, execution quantity, price and fee. Leave unrelated activity unassigned.
4. If evidence conflicts, leave the hold in place. A price on a limit order cannot prove the amount received. The old `reconcile_exit_fill` helper is read-only. Calling it again cannot credit another sale.

## Offline check

```sh
python -m pytest -m "not live" tests/test_exit_intents.py tests/test_exit_recovery.py tests/test_exit_read_transport.py tests/test_direct_receipts.py
python -m pytest -m "not live" tests/test_receipt_check.py tests/test_receipt_reasons.py
```

These tests use fictional responses and temporary SQLite databases. They exercise concurrent writers, lost responses, contradictory evidence, restarts and injected write failures. They neither connect to a broker nor establish that an account is safe to trade.

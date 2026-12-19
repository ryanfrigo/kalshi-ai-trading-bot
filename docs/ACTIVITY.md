# Did the account actually make money?

A fictional account starts with $20. After four fills and two settlements it ends with $24.915 in cash and no open positions. It also received $10 and paid out $5 in transfers. **The account lost 8.5 cents.**

```bash
kalshi-bot equity --demo-ledger
kalshi-bot equity --demo-ledger --html
```

Both commands work offline without credentials. From a checkout, use `python cli.py` in place of `kalshi-bot`. Open `data/reports/account-replay.html` in a browser. An optional path after `--html` selects another destination. Only the built-in example can become a page.

![Fictional account growing by $4.915 in cash while losing $0.085 after transfers](assets/account-replay.png)

1. Choose **Without transfers**. The scale changes to show small movements. Each point subtracts the transfers before that checkpoint. Time-weighted return is a separate percentage.
2. Select a dot or focus one and use the arrow keys. At noon on January 1, two YES contracts and one NO are worth $1.40 together. The $10 deposit follows the checkpoint.
3. Try **Wrong market** and **Extra cent**. Each withholds the result until you restore the matching records. Read the evidence before applying the repair.
4. Download the original 13-line [fictional input](../kalshi_toolbox/agent/activity_example.py) from the matched view or print it to the terminal with `kalshi-bot equity --example-ledger`. Use the exercise below to reproduce both errors.

## Find the mismatch

Save the example to a new file in a scratch directory. On macOS or Linux, create a fresh private directory with the following commands.

```bash
scratch="$(mktemp -d)"
kalshi-bot equity --example-ledger > "$scratch/example.jsonl"
kalshi-bot equity --ledger "$scratch/example.jsonl" --json
```

1. On line 5 only, rename the holding `BLUE` to `GREEN`. Leave its quantity and mark alone.
2. Run the last command again. Expect exit code 1, issue `inventory` at row 5 and no totals. Cash and total marked value still match. The fill history supports a different contract.
3. Restore `BLUE` and change the fee on line 2 from `0.01` to `0.02`. Expect `cash` at row 5. The reported row is where the discrepancy becomes observable. The cause can be earlier.
4. Restore the original fee. Add `--local-totals` to inspect the arithmetic in a private terminal.

| Fictional account change | USD |
| --- | ---: |
| Gross change from contracts | −0.025 |
| Fees | −0.045 |
| Rebate | +0.005 |
| Other documented adjustment | −0.020 |
| **Net change after removing transfers** | **−0.085** |

## Review private activity

Use a separate, inactive copy outside Git. This is a normalized format. Raw broker downloads have different fields. Keep the original statements and the mapping to the source privately. The command makes no network requests and writes no report.

```bash
kalshi-bot equity --ledger /private/path/current.jsonl
kalshi-bot equity --ledger /private/path/current.jsonl --month 2026-02 --previous-file /private/path/prior.jsonl --json
```

A successful check returns `activity_checked` and `coverage_verified=false`. The program can check the supplied records against each other. It cannot establish that an export is complete, a mark was executable, an order belonged to a bot or a strategy earned a return. Only `--local-totals` releases private aggregate figures. Keep them out of issue reports and model prompts.

Use one account scope and valuation policy per file. Include manual activity. Follow the account's [cash and position definitions](https://help.kalshi.com/en/articles/13823844-portfolio-balances-and-positions). Open orders are separate commitments. Do not count them as fills or withdraw their reserved cash a second time.

### Input contract

Use UTF-8 JSON Lines up to 8 MiB, one complete object per physical line. Match the exact field names in the example. Duplicate fields, extra fields, blank records and linked files fail the check.

- Every row has `type`, `at` and `scope`. Use an opaque local alias for the account. Keep the original event and order identifiers or map them one-to-one consistently across months. Never infer an ID from a price or timestamp.
- Supply UTC timestamps in source order, such as `2026-01-01T00:00:00Z`. Events can include up to six fractional digits. Only fills can share a timestamp. Keep their original order. Checkpoints use whole seconds.
- Quantities and money are strings. Supply up to two decimals for counts, four for prices and six for other USD amounts. Use explicit zeros. Each non-checkpoint event and each transfer has a unique `id`.
- Start and finish with a checkpoint. Include checkpoints at least every 24 hours and immediately before each external transfer. Leave transfers off the opening and final rows.

| Type | Additional fields and checks |
| --- | --- |
| `checkpoint` | Supply `cash` before the transfer, `positions`, a stable `mark_policy` identifier, `flow_after`, `verified` and the integer `events` count from independent records since the last checkpoint. Count every non-checkpoint row. Exclude transfers. Set `verified` to true only after checking the evidence. |
| `fill` | Supply `id`, `order_id`, `ticker`, `book_side`, positive `count_fp`, actual `yes_price_dollars` and total `fee_cost`. Partial fills have distinct IDs. One order stays on one market and book side. |
| `settlement` | Supply `id`, `ticker`, signed `position_fp`, `result` of `yes` or `no`, gross `revenue` in dollars and `fee_cost`. The whole remaining quantity settles once. Normalize any cent fields to dollars first. |
| `fee`, `rebate` | Supply `id` and a positive `amount` for a separate charge or credit. Never repeat a fee already included in a fill or settlement. |
| `adjustment` | Supply `id` and signed `amount` for independently documented internal activity. Never insert a balancing entry to clear a discrepancy. |

`positions` maps every open ticker to its signed `position_fp` and the per-contract `mark_dollars` **of the held side**. Positive is YES and negative is NO. Omit zero positions. A flat account uses `{}`. `flow_after` is null or an object like `{"id":"deposit-1","amount":"10.00"}`. Deposits are positive and withdrawals negative.

For a standard fully funded $1 binary contract, a bid increases the signed position and an ask decreases it. The replay first closes opposing inventory and opens only the remainder. For example, a three-contract ask at $0.60 against two YES sells both for $1.20 and buys one NO for $0.40. Cash rises $0.80 before fees. See [order direction](https://docs.kalshi.com/getting_started/order_direction) and [the relationship between YES and NO](https://help.kalshi.com/en/articles/13823806-buying-yes-vs-selling-no). Keep nonstandard payouts, cross-market collateral, credit arrangements and unsupported instruments outside this model.

### Month boundaries and corrections

Use `--month YYYY-MM` to enforce exact UTC month boundaries. Supply the prior month's ledger via `--previous-file` to compare cash, each signed holding, each mark, scope, valuation policy, settled markets and repeated IDs. A resting order can span both months with distinct fills on the same side. Preserve the old ledger after a correction, change a copy using the original evidence and recheck every later affected month.

The [equity calculation](STRATEGY_REVIEW.md#reconcile-a-portfolio-offline) computes the time-weighted return and maximum drawdown observed **at checkpoints**. Use the [shared-account review](STRATEGY_REVIEW.md#review-a-shared-account) separately for ownership evidence. Neither check grants permission to trade.

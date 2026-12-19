# How much is really available?

A displayed price applies to the contracts at that level. Simulate a limited buy on a small, fictional [order book](https://docs.kalshi.com/api-reference/market/get-market-orderbook). There is no connection, account, key or order dispatch.

```bash
kalshi-bot depth --demo
kalshi-bot depth --demo --html
kalshi-bot depth --demo --limit 0.4015
kalshi-bot depth --demo --limit 0.4500 --json
kalshi-bot depth --demo --side no --contracts 3.50 --limit 0.6400
```

Use `python cli.py` in place of `kalshi-bot` from a checkout. The limit is a dollar amount, with up to four decimals. Size is in contracts, with up to two decimals. All scenarios assume a binary dollar payout, a new buy and zero initial rounding carry.

Open `data/reports/book-lab.html` to move the price limit, try different sizes or switch sides. The slider works with arrow keys. Each row also sets the limit to that price. Both balance grids use the same precomputed Python results as the command. HTML export accepts the fixed demo only. Omit `--html` for custom inputs or local files.

## Why a 40.15¢ quote can need 43.73% to break even

Start with a request for ten YES contracts and a $0.4300 limit. The resting NO bids imply the YES asks. The available quantity stays with its level.

| YES ask | Visible contracts | Simulated fill | Principal |
| ---: | ---: | ---: | ---: |
| $0.4015 | 1.25 | 1.25 | $0.501875 |
| $0.4175 | 2.00 | 2.00 | $0.835000 |
| $0.4290 | 3.25 | 3.25 | $1.394250 |
| $0.4500 | 5.00 | 0.00 | $0 |
| $0.4875 | 9.50 | 0.00 | $0 |

Only 6.50 contracts fit, leaving 3.50 unfilled. The $2.731125 principal already includes $0.121375 more than pricing those 6.50 contracts at the first ask. Adding that difference again would double count the price impact.

| Fee assumption | Trade fee | Rounding | Rebate | Net fee | Total cost | Break-even |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct member | $0.110804 | $0.000171 | $0.000100 | $0.110875 | $2.842000 | 43.73% |
| Non-direct member | $0.110804 | $0.008071 | $0 | $0.118875 | $2.850000 | 43.85% |

For each row, divide total cost by the $6.50 winning payout. The displayed threshold rounds up to a hundredth of a percentage point. If the order cannot fill, there is no average price or break-even rate. Try the tighter limit and the wider limit above. Check both the quantity acquired and the cash at risk.

## Assumptions that matter

- Each price level behaves as one taker fill in one order. A level can contain several orders and actual fills can split. No queue model, delay, cancellation, further entry, exit or time cost is simulated. A snapshot does not promise execution.
- The [fee schedule](https://kalshi.com/docs/kalshi-fee-schedule.pdf) gives the general rate. The illustration multiplies 0.07 by price, its complement, size and the chosen multiplier. The default multiplier is 1. Check the applicable series and date. Use `--multiplier 0.5` to model a different rate. Special fee models can differ.
- For each precision, the [fee rounding rules](https://docs.kalshi.com/getting_started/fee_rounding) apply independently. Round the trade fee up to a microdollar and round the debit up to the applicable balance increment. Carry the rounding difference across the order. Rebate available whole increments up to the current fill's combined fee. Direct accounts use $0.0001 increments and non-direct accounts use $0.01. The remaining carry is included in net cost. Never subtract it as a future rebate.
- The simpler `quote` command estimates one general taker fee at a single whole-cent price. `depth` keeps sub-cent prices, partial quantities and the per-order rounding accumulator. Actual settlement and execution receipts remain authoritative. This tool cannot assess the probability of winning.

## Check an existing local snapshot

```bash
kalshi-bot depth --file book.json --contracts 10 --side yes --limit 0.4300 --json
```

Supply a regular, unlinked JSON file up to 4 MiB containing one fixed-point REST response. Both ascending bid arrays are required. Prices and sizes are [fixed-point strings](https://docs.kalshi.com/getting_started/fixed_point_migration). Here is a minimal fictional file.

```json
{"orderbook_fp":{"yes_dollars":[["0.3850","3.25"]],"no_dollars":[["0.5825","2.00"],["0.5985","1.25"]]}}
```

The command never writes to the input. Saved books are labeled `local_unverified`. Output omits filenames, labels and market identifiers, but it contains price levels and quantities. Keep it private. For offline Python use, pass the parsed response to [review_depth](../kalshi_toolbox/utils/depth.py). The JSON contains decimal strings and each balance assumption's estimated cash, fee components, unfilled quantity and binary payoffs.

Run `python -m pytest -q tests/test_depth.py tests/test_depth_cli.py tests/test_book_prices.py` to compare the implementation to integer arithmetic on 500 seeded books and check malformed inputs.

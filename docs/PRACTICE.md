# What if the whole order cannot fill?

Try a strategy without collecting data or setting up exchange or model keys. The exercise generates 30 days of fictional prices, sizes and settlements. It tests the mechanics of a strategy. It provides no evidence of real performance.

## Run it once

Use a new filename in a private working folder. From an [installed checkout](../README.md#from-a-git-checkout), run the following command.

```bash
kalshi-bot practice --starter my_strategy.py --html
```

Open `data/reports/practice.html` in a browser. Compare **Ample size** with **Displayed size**. Switch the curve to drawdown, then increase the extra cost per contract. The report works offline. To try it without creating a Python file, omit `--starter my_strategy.py`.

![Fictional fill comparison with a loss under both assumptions](assets/practice.png)

The built-in example buys ten YES contracts and predicts the ask. With the default seed and settings the results are as follows.

| Fill assumption | Settled contracts | Estimated fees | Closed P&L after estimated fees |
| --- | ---: | ---: | ---: |
| Ample size | 800 | $11.02 | −$44.32 |
| Displayed size | 503 | $7.13 | −$4.68 |

Both paths lost money. The **+$39.64 change** measures the difference between two losses. Exposure and total fees fell. The forecast did exactly as well as the entry price under both assumptions. Other samples can favor larger fills.

## Change one thing

1. Open `my_strategy.py` and change `COUNT = 10` to `COUNT = 1`. Leave the seed unchanged.
2. Run the next command. It reads your edited strategy and saves a separate report.
3. Compare contracts, fees and net results. A smaller order can change the fee per contract even at the same price.

```bash
kalshi-bot practice --strategy my_strategy.py --html data/reports/one-contract.html
```

The starter refuses to overwrite existing files. Use `--strategy` to rerun a file. **Python files execute with your permissions.** Only run trusted code. Custom imports and functions can access the network, environment and disk. This command cannot isolate them. Keep any private work and reports out of Git.

## How it works

- The simulator passes a fresh copy of each market to `decide(market)` once per snapshot in chronological order. The callback gets prices and sizes. It receives neither the outcome nor the synthetic signal used by the separate `demo` command. Return `None` to pass or a dictionary with `side` (`yes` or `no`), `est_prob` (a fraction from 0 to 1 for the chosen side) and an optional positive whole `count`. An optional `price` is a limit in dollars.
- Two isolated exchanges replay the frozen decisions. Both start with $1,000 of fictional cash and use the same risk limits and estimated fees. The ample-size run assumes the entire order can fill at the ask. The displayed-size run uses the whole contracts shown there. A partial or missed fill changes cash, holdings and later eligibility.
- Sizes come from a separate deterministic random stream. They are invented for testing. They cannot model real liquidity, queues, latency or competition. A lower loss here does not predict how much a live order could fill.
- Change `--seed` to try another sample. Use `--json` for aggregate fields. The signed `pnl_change` subtracts the ample-size result from the displayed-size result. Two zeros and no fills indicate a strategy that never traded.

For the next step, [check a private snapshot history](CORPUS.md) and review [scoring and coverage limitations](STRATEGY_REVIEW.md). Keep practice results separate from backtests, forward paper records and account results.

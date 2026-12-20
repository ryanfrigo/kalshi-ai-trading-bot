# Run a strategy without an account

From the repository root, run Python 3.12 or later. The [standalone file](../kalshi_toolbox/workbench.py) uses only the standard library. It never opens a connection or submits an order.

```sh
python3 kalshi_toolbox/workbench.py
python3 kalshi_toolbox/workbench.py --sample 2 --csv
```

The first run buys up to five YES contracts at 60¢ or less. On sample 1 it trades 29 of 48 fictional markets. Gross profit of 84¢ becomes a loss of $1.11 after $1.95 in fees. The CSV records every decision in cents, including the 19 skips. A positive drawdown is the distance below the best cumulative result so far, starting at zero.

[Compare two rules on local order books](PAPER_STUDY.md) to test cash limits, forecast timing and unresolved positions.

## Try your own inputs

Use `decide` on one quote before you have an outcome. Use `replay` on a sequence of independent contracts after they settle. A forecast can come from a formula, a human or a model. Only an integer YES percentage from 0 to 100 can enter the forecast rule.

```python
from kalshi_toolbox.workbench import Quote, Rule, decide, replay

book = Quote(yes_ask=41, no_ask=63, yes_depth=3, no_depth=8)
print(decide(book, Rule("yes", limit=41, size=5)))  # 3 available

rule = Rule("forecast", limit=75, size=2, min_edge=4, cost=1)
print(decide(book, rule, forecast=30))  # two NO at 63¢
print(list(replay([(book, 30, False), (book, None, True)], rule)))
```

The 30% forecast gives NO a 70% chance. Two contracts at 63¢ have 14¢ of expected gain before the 4¢ fee. That clears a 4¢ per contract minimum. When NO wins, the net is 200 − 126 − 4 − 1 = 69¢. The second request has no forecast. It buys nothing and still costs 1¢.

## Read the assumptions before comparing runs

- Each sample has 48 sequential binary markets. Midpoints determine simulated outcomes. The example forecasts add noise to those midpoints. They come from a generator and provide no extra information. There are no historical quotes or real AI calls here.
- A rule can buy once per market. It takes at most the visible whole contracts and holds until settlement before the next quote. There is no queue, resting order, portfolio limit or overlapping exposure. The sample assumes sufficient cash.
- `move` adds a fixed adverse price change in cents before checking the limit and expected gain. The test holds depth fixed. A rejected price may exceed 99¢ and cannot fill.
- The example fee is 7% × quantity × price × (1 − price) in dollars, rounded up once per fill to the next cent. Check the actual market's fee schedule separately.
- Forecast mode chooses the side with the larger difference between win probability and ask. It charges `cost` cents for every request, including passes. The fee affects the entry test. Forecast cost is already incurred at that point and comes out of net results. Price-only runs ignore both forecasts and their costs.
- To change the preset, edit `RULE` and `SAMPLE`. Compare the same inputs across all six samples. Tuning on a sample makes it unsuitable for independent evaluation.

Use synthetic examples when sharing a bug. Keep real quotes, model responses, private rules, access tokens and trading records out of commits, public issues and screenshots.

# Test a strategy against a baseline

Pick a question and a baseline before you open a test window. For example, does a proposed rule beat sitting out, after trading fees and the cost of estimates?

| Starting point | Run from a checkout | What it tests |
| --- | --- | --- |
| One probability | `python3 -SB -m examples.05_paper_strategy --demo` | [What can fill](PAPER_STUDY.md#will-this-quote-clear-the-hurdle), both possible payoffs and when to pass |
| Two price or forecast rules | [Browser builder](https://kalshi-community.vercel.app/) | Side, size, price, fees and visible depth across fictional samples |
| Timestamps and public books | [Paper runner](PAPER_STUDY.md) | Partial fills, correlated contracts, forecast age, costs and unresolved exposure |
| Limited cash | `python3 -SB -m examples.10_settlement_delay` | [Can you fund the next entry](PAPER_STUDY.md#how-long-is-cash-tied-up) if payouts arrive a day later? |
| Two rules chosen using past results | `python3 -SB -m kalshi_toolbox.paper --demo --walk-forward 3 --compare examples/forecast.json` | [Would switching have helped](PAPER_STUDY.md#would-switching-rules-have-helped) after paying to monitor both rules? |
| One group of markets still open | `python3 -SB -m examples.09_forward_check` | [Record the decisions first](PAPER_STUDY.md#record-decisions-before-settlement) and score every market later without rerunning the strategy |
| A Python function | `python cli.py backtest --demo --strategy examples/07_backtest_strategy.py` | Daily entry logic and the simulator's order and risk checks |

The browser and paper study work without installing the trading client. The daily backtest uses the [project dependencies](../README.md#from-a-git-checkout).

## Use one function in two replays

From the checkout, try [the two example strategies](../examples/08_compare_strategies.py) with Python 3.12 or 3.13. Only the second command needs installed dependencies.

```sh
python3 -SB -m examples.08_compare_strategies
python cli.py backtest --demo --seed 4 --strategy examples/08_compare_strategies.py --compare examples/07_backtest_strategy.py
```

The first command compares a price-only YES rule with a forecast rule. Both try up to five contracts at a 60¢ ceiling. Each forecast costs a cent. The second runs the same forecast function in the daily simulator against a price-only favorite rule. The simulators use different samples and fill assumptions. Neither command needs an external model or an account.

In the book study, set aside the last quarter of events. Require positive net P&L, a positive gap after removing the strongest relative event, and positive net P&L at two cents worse prices. Only two of the six fictional holdouts pass all three checks. The target was four. In sample 5, net increases from $1.86 to $3.46 at worse prices as fills drop from 19 contracts to 15. Look at changes in quantity before drawing conclusions from a stress test.

### Write a decision function

Start in a trusted local Python file. This function skips wide spreads and offers to buy a single YES contract at up to 50¢. It needs no forecast.

```python
from kalshi_toolbox.paper.holdout import check_holdout
from kalshi_toolbox.paper.strategy import Strategy
from kalshi_toolbox.paper.study import synthetic
from kalshi_toolbox.workbench import Rule

def decide(market):
    bid, ask = market.get("yes_bid"), market.get("yes_ask")
    if bid is None or ask is None or round((ask - bid) * 100) > 3:
        return None
    return {"side": "yes", "count": 1, "price": 0.50, "est_prob": ask}

if __name__ == "__main__":
    result = check_holdout(
        *synthetic(1), rule=Strategy(decide, size=1, limit=50),
        other=Rule("yes", size=1, limit=50), percent=25,
    )
    print(result["holdout"])
```

Use the [book and forecast readers](PAPER_STUDY.md) for your own records. `evaluate(*inputs, rule=Strategy(decide))` returns a summary and private decision rows. Keep the rows and any research files outside the repository.

- **What the function sees.** A fresh dictionary with ticker, event ticker, timestamps, whole-cent quotes expressed as dollars, and whole-contract ask depth. Keys include `event_ticker`, `ts`, `close`, `yes_ask`, `yes_bid`, `yes_depth` and their NO equivalents. The study rounds asks up and depth down. Daily rows can have different fields. Skip missing inputs or explicitly state the fallback.
- **Adding a model.** Set `Strategy(decide, forecasts=True, cost=1)` for a 1¢ estimate per evaluated forecast quote. Only timely answers reach the function as `model_prob`, the probability of YES from 0 to 1. A [request log](PAPER_STUDY.md#pay-once-per-forecast-request) replaces estimated charges and includes paid failures. The study scores the original forecast. Your function chooses the side and any required margin. For a NO entry the returned `est_prob` describes NO.
- **What can fill.** The paper study caps requested size and price independently of the function. An omitted count uses the configured size. An omitted price limits the order to the observed ask. Price stress can turn an entry into a pass. The simulator checks visible depth, fees, cash and event exposure. A trusted callback cannot override those checks by returning extra fields.
- **What stays fixed.** The study records proposals in time order before applying holdings or budget rules. It evaluates each eligible quote once, including later quotes a holding might block. Stress runs reuse proposals. Use independent functions with no shared mutable state. Never perform model calls, account reads or order submission inside the function. A Python function runs with your process permissions. The data-only `python3 -SB -m kalshi_toolbox.paper` command never loads a strategy file.

## Check the comparison

Save this control in a trusted local file called `sit_out.py`, outside the repository.

```python
def decide(market):
    return None
```

Run the existing example against this control. Replace the path with the path to your file.

```sh
python cli.py backtest --demo --seed 4 \
  --strategy examples/07_backtest_strategy.py --compare /path/to/sit_out.py
```

A and B start with separate simulated cash and governor state. Each gets the same observations and outcomes. B should have zero fills. A minus B should equal A's closed profit or loss. Swap the paths and check that the sign reverses. Change the seed and try again. A favorable run is easy to find by varying a seed.

The synthetic generator includes an artificial `model_prob` that has information about the fictional outcome distribution. Treat it as a software fixture. Real forecasts must earn their predictive value on subsequent observations.

## Separate forecast quality from response time

Try the [two-quote timing exercise](PAPER_STUDY.md#pay-once-per-forecast-request). Both sources predict the same probability. Only one arrives in time to buy five contracts at the first quote. Compare filled contracts, fees and the amount actually spent on attempts. A free local model can use a zero cost.

## Write a rule

Only run trusted strategy files. Python code in those files can read your files, call remote services and spend money independently of the simulator. Use an isolated environment without credentials for research. The JSON rule loader in the paper runner accepts data only.

- The function `decide(market)` receives a copy of a daily observation. Prices are dollars between 0 and 1. Columns include `ticker`, `ts`, `close`, `cat`, `yes_bid`, `yes_ask`, `no_bid`, `no_ask`, `vol24` and `oi`. Check for missing quotes.
- Return `None` to pass or a dictionary such as `{"side":"no", "est_prob":0.65, "count":2, "price":0.43}`. The estimate is the probability of the **selected side**, so a 35% YES estimate means 0.65 for NO. The optional limit is a whole-cent price in dollars. Quantity must be a positive integer.
- Each strategy sees each ticker once per snapshot before the portfolio applies guards. When a ticker is repeated, the last row supplies both the entry signal and the available price. Rows with a known past close are skipped. Validate close times in your strategy when they are missing.
- Snapshots must be chronological. Keep any history inside the strategy initialized at the beginning of the run. The engine strips common outcome fields and reuses recorded signals during settlement refreshes. It cannot detect information from the future in your own features or external services.
- The live example uses a different input format. Separate market selection from account access, trade sizing and order submission. A simulation never grants approval for an order.

## Interpret a result

With `--json`, A is the top-level report and B is under `comparison`. The source is `fictional` or `corpus`. Keep the results private. The trade detail can identify which markets a strategy selects.

| Output | Interpretation |
| --- | --- |
| `strategy_calls`, `proposals`, `fills` | Observations evaluated, entries proposed, entries filled. A proposal can be skipped because the ticker is already held. |
| `closed_pnl`, `fees` | Closed P&L includes simulated trading fees. Do not deduct them twice. Open positions are excluded from that P&L. |
| `open`, `open_cost` | Count and recorded cost of unresolved positions. A mark is an estimate. |
| `difference` | A minus B in dollars. Withheld if either side remains open or a snapshot file was unreadable. |
| `brier_model`, `brier_book` | Squared error on settled entries versus their entry price. Lower is better. Strategies selecting different trades have different scoring populations. |
| `unreadable_snapshots` | Number of files the reader skipped. Check the expected dates separately. Entirely missing files cannot be counted. |

For a paid model, account for skipped trades, retries, failed calls and caching. The daily backtest has no model bill. If you paid one cent for every observation, 600 evaluations would cost $6 even with no fills. Use [reported model charges](AI_USAGE.md) and reconcile them with actual bills where available. The paper runner can model a per-evaluation cost.

## Before using recorded data

1. Save the code revision, input window, primary metric, decision thresholds, cost assumptions and criteria for rejecting the idea. Keep these records private.
2. Use strictly later observations for evaluation. Group related contracts by underlying event. Keep a whole event on one side of a split.
3. Run both strategies with the same input files and outcome cache. Use `--no-fetch` to prevent settlement requests by the engine. The default daily corpus mode can request unresolved tickers from Kalshi.
4. Inspect losses, drawdown, skipped orders, missing days, stale quotes and unpriced positions. Test the result without the best event and under worse execution costs. The daily simulator assumes full fills at the observed ask with no queue, depth or latency model.
5. Move a surviving rule into forward paper observation with timestamped forecasts and a fresh executable quote after each forecast. Never treat generated, historical, paper or account-linked results as interchangeable.
